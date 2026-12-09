#!/usr/bin/env python3
"""
Run a trained MSRCog model on N MRI volumes from ADNICogDataset and save the
original input volumes plus the hard masks from the mask generator.
 
Example:
    python infer_masks.py \
        -i ./data/images/train \
        -w out/best.pth \
        -o masks/v1/q1
 
Outputs (the output directory is created if missing):
    <output>/<image_id>/image.nii.gz   original input volume (exact copy)
    <output>/<image_id>/mask.nii.gz    hard mask, uint8 (1 = kept, 0 = masked out),
                                       saved with the input's affine/header
    <output>/predictions.csv           image_id, subject_id, kept-voxel fraction,
                                       predicted and true cogscore(s)
"""
 
import argparse
import csv
import os
import shutil
 
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
 
from models.msr_cog import MSRCog
from utils.dataset import ADNICogDataset
 
 
def parse_arguments():
    p = argparse.ArgumentParser(description="Save MSRCog input volumes and hard masks.")
    p.add_argument("-i", "--input", default="./data/images/train",
                   help="Preprocessed images path (same root used for training).")
    p.add_argument("-w", "--weights", required=True,
                   help="Trained MSRCog checkpoint (e.g. out/best.pth).")
    p.add_argument("-o", "--output", default="masks/v1/q1",
                   help="Output directory (created if missing). Default: masks/v1/q1")
    p.add_argument("--matches", default="./data/tables/matches.csv",
                   help="MRI/ADAS-Cog matches CSV.")
    p.add_argument("--demographics", default="./data/tables/DEMOG.csv",
                   help="ADNI demographics CSV.")
    p.add_argument("--split", choices=["test", "train", "all"], default="test",
                   help="Dataset split to draw images from. 'test' uses the same "
                        "held-out participants as training (seed 42, ratio 0.1).")
    p.add_argument("-n", "--num-images", type=int, default=10)
    p.add_argument("--start-idx", type=int, default=0,
                   help="Index in the split of the first image to use.")
    p.add_argument("-c", "--cogscore-range", default="0:1",
                   help="Cogscore slice start:end, only used for the true-score column "
                        "in predictions.csv. Default 0:1 (q1).")
    p.add_argument("--cpu", action="store_true", help="Run on the CPU.")
    return p.parse_args()
 
 
def main():
    args = parse_arguments()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    os.makedirs(args.output, exist_ok=True)
 
    lo, hi = (int(x) for x in args.cogscore_range.split(":"))
    dataset = ADNICogDataset(
        images_path=args.input,
        matches_path=args.matches,
        demographics_path=args.demographics,
        split=None if args.split == "all" else args.split,
        test_ratio=0.1,
        cogscore_range=(lo, hi),
        domain_augment=False,  # never augment at inference
    )
    end = min(args.start_idx + args.num_images, len(dataset))
    indices = list(range(args.start_idx, end))
    print(f"Split '{args.split}': {len(dataset)} images, using indices {indices[0]}..{indices[-1]}")
 
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False)
 
    model = MSRCog.load(args.weights, device=device).to(device).eval()
 
    rows = []
    with torch.no_grad():
        loop = tqdm(zip(indices, loader), total=len(indices), desc="Masks")
        for idx, batch in loop:
            images = batch["mri"].to(device)          # [1, 1, D, H, W]
            dem = batch["dem"].to(device)
            image_id = batch["image_id"][0]
            subject_id = batch["subject_id"][0]
            src_path = dataset.image_paths[idx]["mri_path"]
 
            mask, preds = model(images, dem)
            # Forward returns hard + soft - soft.detach(), which is numerically ~hard
            hard = (mask > 0.5).float()
 
            # Match the input grid if the mask generator output a different size
            if hard.shape[-3:] != images.shape[-3:]:
                hard = F.interpolate(hard, size=images.shape[-3:], mode="nearest")
            hard = hard[0, 0].cpu().numpy().astype(np.uint8)
 
            img_dir = os.path.join(args.output, str(image_id))
            os.makedirs(img_dir, exist_ok=True)
 
            # Original input: exact copy of the source file
            ext = ".nii.gz" if src_path.endswith(".nii.gz") else os.path.splitext(src_path)[1]
            shutil.copy(src_path, os.path.join(img_dir, f"image{ext}"))
 
            # Hard mask: same affine/header as the input so they overlay in a viewer
            src = nib.load(src_path)
            header = src.header.copy()
            header.set_data_dtype(np.uint8)
            nib.save(
                nib.Nifti1Image(hard, src.affine, header),
                os.path.join(img_dir, "mask.nii.gz"),
            )
 
            kept = float(hard.mean())
            pred = preds[0].cpu().tolist()
            true = batch["cog"][0].tolist()
            rows.append([image_id, subject_id, f"{kept:.4f}",
                         " ".join(f"{p:.3f}" for p in pred),
                         " ".join(f"{t:.3f}" for t in true)])
            loop.set_postfix(id=image_id, kept=f"{kept:.1%}",
                             pred=f"{pred[0]:.2f}", true=f"{true[0]:.2f}")
 
    with open(os.path.join(args.output, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "subject_id", "kept_fraction", "pred", "true"])
        w.writerows(rows)
 
    print(f"Done. Saved {len(rows)} image/mask pairs to {os.path.abspath(args.output)}")
 
 
if __name__ == "__main__":
    main()
 