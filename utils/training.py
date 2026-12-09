import os
import argparse
from typing import Literal
import torch
from models.sr_cog import SRCog
from utils.dataset import ADNICogDataset
from torch.nn.modules import MSELoss
from torch.utils.data import DataLoader, Subset, random_split
import torch.optim as optim
from tqdm import tqdm



def parse_arguments(parser=None):
    parser = parser or argparse.ArgumentParser()
 
    parser.add_argument(
        "-i", "--input", help="Preprocessed images path.", default="./data/images/train"
    )
 
    parser.add_argument(
        "-w",
        "--seg-weights",
        help="Trained segmentation backbone weights.",
        required=True,
    )
 
    parser.add_argument(
        "-s",
        "--input-size",
        help="Input image dimensions (4-elements: C D H W).",
        nargs=4,
        type=int,
        default=[1, 192, 192, 192],
    )
 
    parser.add_argument(
        "-o",
        "--output",
        help="Where to output the best and last weights.",
        default="out",
    )
    
    parser.add_argument(
        "-v",
        "--variant",
        help="Model variant: 1, 2, or 3. Default: 1.",
        type=int,
        default=1
    )
 
    parser.add_argument(
        "-e",
        "--epochs",
        help="Number of epochs for training/eval.",
        type=int,
        default=40,
    )
    parser.add_argument("-b", "--batch-size", help="Batch size.", type=int, default=1)
 
    parser.add_argument(
        "--lr-range",
        help="Learning rate range in the format max:min. Must follow Python's float format.",
        type=str,
        default="5e-4:1e-8",
    )
 
    parser.add_argument(
        "-r",
        "--range",
        help="Range of datapoints to train on in the format start_idx:end_idx.",
        type=str,
        default=None,
    )
 
    parser.add_argument(
        "-c",
        "--subscores",
        help="ADAS-Cog-11 subscores to predict with a single model as a comma separated list.",
        type=str,
        default=None
    )
 
    parser.add_argument(
        "--no-demog", help="Ignore demographic data", action="store_true"
    )
 
    parser.add_argument(
        "-a",
        "--domain-augment",
        help="Enable domain augmentation.",
        action="store_true",
    )
    parser.add_argument(
        "--num-workers",
        help="Number of workers for the dataloader.",
        type=int,
        default=4
    )
    parser.add_argument(
        "-p",
        "--resume",
        help="Resume training from the last epoch.",
        action="store_true",
    )
    parser.add_argument("--cpu", help="Run on the cpu.", action="store_true")
 
    args = parser.parse_args()
 
    parsed = {}
 
    parsed["images_path"] = args.input
    parsed["input_size"] = args.input_size
    parsed["output_dir"] = args.output
    parsed["seg_weights"] = args.seg_weights
    parsed["variant"] = args.variant
 
    split = args.lr_range.split(":")
    parsed["lr_range"] = (float(split[0]), float(split[1]))
    parsed["epochs"] = args.epochs
    parsed["batch_size"] = args.batch_size
    parsed["domain_augment"] = args.domain_augment
    parsed["num_workers"] = args.num_workers
    parsed["resume"] = args.resume
    rng = args.range
    parsed["data_range"] = None if rng == None else [int(idx) for idx in rng.split(":")]
    subscores_str = args.subscores
    parsed["subscores"] = (
        None if subscores_str == None else [int(q) for q in subscores_str.split(",")]
    )
    parsed["no_demog"] = args.no_demog
    parsed["cpu"] = args.cpu
    parsed["k_folds"] = getattr(args, "folds", None)
 
    return parsed

def train_model(
    model: SRCog,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs=100,
    # learning rate range initial (max) to final (min)
    lr=(2e-4, 1e-9),
    device="cuda",
    last_epoch=-1,
    best_val_loss=float("inf"),
    optimizer_state_dict=None,
    save_path_best="lightmedseg_best.pth",
    save_path_last="lightmedseg_last.pth",
):

    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr[0], weight_decay=0)
    if optimizer_state_dict is not None:
        optimizer.load_state_dict(optimizer_state_dict)

    criterion = MSELoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, eta_min=lr[1], T_max=num_epochs, last_epoch=last_epoch
    )

    for epoch in range(last_epoch + 1, num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}\n")

        # ==============
        # Training phase
        # ==============
        model.train()

        train_loss = 0.0

        train_loop = tqdm(train_loader, desc="Train")

        for batch in train_loop:
            images = batch["mri"].to(device)
            demographics = batch["dem"].to(device)
            cogscores = batch["cog"].to(device)

            optimizer.zero_grad(set_to_none=True)

            preds = model(images, demographics)

            loss = criterion(preds, cogscores)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            free_mem, total_mem = torch.cuda.mem_get_info()

            used_mem = (total_mem - free_mem) / 2**20
            total_mem = total_mem / 2**20

            train_loop.set_postfix(
                Loss=f"{loss.item():.3f}",
                Mem=f"{used_mem}MiB/{total_mem}MiB",
            )

        num_train_batches = len(train_loader)
        avg_train_loss = train_loss / num_train_batches
        scheduler.step()

        # ================
        # Validation phase
        # ================

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            val_loop = tqdm(val_loader, desc="Val")

            for batch in val_loop:
                images = batch["mri"].to(device)
                demographics = batch["dem"].to(device)
                cogscores = batch["cog"].to(device)

                preds = model(images, demographics)

                loss = criterion(preds, cogscores)

                val_loss += loss.item()

                val_loop.set_postfix(
                    Loss=f"{loss.item():.3f}",
                    Mem=f"{used_mem}MiB/{total_mem}MiB",
                )

        num_val_batches = len(val_loader)
        avg_val_loss = val_loss / num_val_batches

        print(f"Train | Tot Loss: {avg_train_loss:.4f}\n")
        print(f"Val | Tot Loss: {avg_val_loss:.4f}\n")

        # ==========================
        #       CHECKPOINTING
        # ==========================

        metadata = {
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": avg_val_loss,
        }

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(
                f"--> Validation loss improved to {best_val_loss:.4f}. Saving checkpoint!"
            )
            model.save(save_path_best, metadata)

        model.save(save_path_last, metadata)


def load_metadata(path):
    return torch.load(path, map_location="cpu")["metadata"]


def is_finished(output_dir, epochs):
    path = os.path.join(output_dir, "last.pth")
    return os.path.exists(path) and load_metadata(path)["epoch"] >= epochs - 1


def train_single(args):
    torch.manual_seed(42)

    output_dir = args["output_dir"]
    subscores = args["subscores"]
    batch_size = args["batch_size"]
    num_workers = args["num_workers"]

    dataset = ADNICogDataset(
        split="train",
        images_path=args["images_path"],
        test_ratio=0.1,
        range=args["data_range"],
        domain_augment=args["domain_augment"],
        subscores=subscores,
    )

    print(len(dataset))

    if args.get("fold") is None:
        val_ratio = 0.2
        train_ratio = 1.0 - val_ratio

        # Train/validation split
        train_size = int(train_ratio * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    else:
        # K-fold split: same permutation for every fold (seeded above)
        idx = torch.randperm(len(dataset)).tolist()
        val_idx = set(idx[args["fold"]::args["k_folds"]])
        train_dataset = Subset(dataset, [i for i in idx if i not in val_idx])
        val_dataset = Subset(dataset, sorted(val_idx))

    train_loader = DataLoader(train_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, num_workers=num_workers, batch_size=batch_size, shuffle=True)

    last_weights_path = os.path.join(output_dir, "last.pth")
    best_weights_path = os.path.join(output_dir, "best.pth")

    if args["resume"] and os.path.exists(last_weights_path):
        checkpoint = torch.load(last_weights_path)
        model = SRCog.load(last_weights_path)

        last_epoch = checkpoint["metadata"]["epoch"]
        best_val_loss = torch.load(best_weights_path)["metadata"]["val_loss"]
        optimizer_state_dict = checkpoint["metadata"]["optimizer_state_dict"]
    else:
        last_epoch = -1
        best_val_loss = float("inf")
        optimizer_state_dict = None

        model = SRCog.from_seg(
            path=args["seg_weights"],
            input_size=args["input_size"],
            demo_size=16,
            demo_film=not args["no_demog"],
            out_size=len(subscores),
            variant=args["variant"]
        )

    # Freeze the segmentation backbone
    # model.set_trainable([False, False, False, True])

    if args["cpu"]:
        device = "cpu"
    else:
        device: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(output_dir, exist_ok=True)

    train_model(
        model,
        train_loader,
        val_loader,
        num_epochs=args["epochs"],
        device=device,
        lr=args["lr_range"],
        last_epoch=last_epoch,
        optimizer_state_dict=optimizer_state_dict,
        best_val_loss=best_val_loss,
        save_path_best=best_weights_path,
        save_path_last=last_weights_path,
    )