"""Convert ADNI DICOM series into normalized MRI volumes and optional tissue labels."""

import os
import subprocess
import traceback
from argparse import ArgumentParser
from pathlib import Path

import ants
import pandas as pd
import SimpleITK as sitk
from ants.core.ants_image import ANTsImage
from monai.data import MetaTensor, NibabelWriter
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    Orientationd,
    ResizeWithPadOrCropd,
    Spacingd,
)
from tqdm import tqdm

from utils.preprocessing import dcm_series_to_sitk, ants_to_monai


def crop_foreground_sitk(
    image: sitk.Image, threshold: float = 0.0, margin: int = 0
) -> sitk.Image:
    """
    Crops empty background (e.g. air) from a SimpleITK image by finding the
    bounding box of voxels above `threshold` and cropping to that region.
    Mirrors MONAI's CropForeground default behavior (img > 0).
    """
    mask = sitk.BinaryThreshold(
        image,
        lowerThreshold=threshold,
        upperThreshold=1e9,
        insideValue=1,
        outsideValue=0,
    )

    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(mask)
    if not stats.HasLabel(1):
        return image  # nothing above threshold — return unchanged

    bbox = stats.GetBoundingBox(1)  # (x, y, z, size_x, size_y, size_z) in 3D
    ndim = image.GetDimension()
    start = list(bbox[:ndim])
    size = list(bbox[ndim:])

    img_size = image.GetSize()
    for i in range(ndim):
        start[i] = max(0, start[i] - margin)
        end = min(img_size[i], start[i] + size[i] + 2 * margin)
        size[i] = end - start[i]

    return sitk.RegionOfInterest(image, size=size, index=start)


def skullstrip(
    input_path: str,
    output_path: str,
    gpu: bool = True,
    image: str = "freesurfer/synthstrip:1.8-gpu",
):
    """Run SynthStrip in Docker and write the skull-stripped volume."""
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    input_dir = input_path.parent
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["docker", "run", "--rm"]
    if gpu:
        cmd += ["--gpus", "all"]

    cmd += [
        "-v",
        f"{input_dir}:/input",
        "-v",
        f"{output_dir}:/output",
        image,
        "-i",
        f"/input/{input_path.name}",
        "-o",
        f"/output/{output_path.name}",
    ]

    if gpu:
        cmd += ["-g"]

    subprocess.run(cmd, check=True)


def n4_correct(image: ANTsImage) -> ANTsImage:
    """Correct intensity nonuniformity using the N4 algorithm."""
    return ants.n4_bias_field_correction(image=image, shrink_factor=2)


def ants_atropos(input_img: ANTsImage) -> ANTsImage:
    """Segment the skull-stripped image into three tissue classes."""
    mask = ants.threshold_image(input_img, low_thresh=1e-5, high_thresh=float("inf"))

    try:
        segmentation = ants.atropos(
            a=input_img,
            x=mask,
            i="KMeans[3]",
            m="[0.2,1x1x1]",
            c="[5,0.0001]",
            verbose=0,
        )
    except Exception as exc:
        # ANTsPy raises a plain Exception when its Atropos command fails.
        raise RuntimeError(f"Atropos segmentation failed: {exc}") from exc

    return segmentation["segmentation"]


def delete_extra_files(directory):
    """Remove only temporary files created by this pipeline."""
    for name in (
        "raw_cropped.nii.gz",
        "skullstripped.nii.gz",
        "img.tmp.nii.gz",
        "img_seg.tmp.nii.gz",
    ):
        (Path(directory) / name).unlink(missing_ok=True)


def transform_volumes(corrected: ANTsImage, output_size: int, segment: bool):
    """Resample the MRI and optional labels together, normalizing only the MRI."""
    volumes = {"image": ants_to_monai(corrected)}
    spacing_modes = ["bilinear"]
    if segment:
        volumes["label"] = ants_to_monai(ants_atropos(corrected))
        spacing_modes.append("nearest")

    all_keys = list(volumes)
    transforms = Compose(
        [
            EnsureChannelFirstd(keys=all_keys, channel_dim="no_channel"),
            Spacingd(
                keys=all_keys,
                pixdim=(1.0, 1.0, 1.0),
                mode=spacing_modes,
            ),
            Orientationd(keys=all_keys, axcodes="RAS", labels=None),
            NormalizeIntensityd(keys=["image"]),  # Z-score normalization
            ResizeWithPadOrCropd(
                keys=all_keys,
                spatial_size=(output_size, output_size, output_size),
            ),
        ]
    )

    return transforms(volumes)


def write_atomic(data: MetaTensor, path: Path):
    """Publish a complete NIfTI file only after the writer succeeds."""
    tmp_path = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    writer = NibabelWriter()
    writer.set_data_array(data, channel_dim=0)
    writer.set_metadata({"affine": data.affine})
    writer.write(str(tmp_path))
    os.replace(tmp_path, path)


def preprocess_adni_pipeline(
    dicom_dir: str,
    out_dir: str,
    output_size: int,
    gpu: bool = False,
    segment: bool = False,
):
    """Crop, skull-strip and bias-correct a DICOM series, then save it in RAS space."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = str(output / "raw_cropped.nii.gz")
    stripped_path = str(output / "skullstripped.nii.gz")

    cropped = crop_foreground_sitk(dcm_series_to_sitk(dicom_dir))
    sitk.WriteImage(cropped, raw_path)
    skullstrip(raw_path, stripped_path, gpu=gpu)
    corrected = n4_correct(ants.image_read(stripped_path))
    volumes = transform_volumes(corrected, output_size, segment)

    # Write the image last so --resume can use it as the completion marker.
    if segment:
        write_atomic(volumes["label"], output / "img_seg.nii.gz")
    write_atomic(volumes["image"], output / "img.nii.gz")
    delete_extra_files(output)


def list_usable_dcm_dirs(
    adni_root: str, mriqc_csv: str, min_slices: int = 20
) -> list[dict]:
    """Find T1-weighted 3D series with enough DICOM slices and an approved ID."""
    adni_path = Path(adni_root)

    df_qc = pd.read_csv(mriqc_csv, low_memory=False)

    # Only want images with T1-weighted 3D scans
    passed_df = df_qc[
        (df_qc["SeriesType"] == "T1w") & (df_qc["AcquisitionType"] == "3D")
    ]

    id_col = "image_id"
    approved_ids = set(passed_df[id_col].dropna().astype(str))

    usable = []
    for root, _, files in os.walk(adni_path):

        dcm_count = sum(1 for f in files if f.lower().endswith(".dcm"))
        if dcm_count < min_slices:
            continue

        folder = Path(root)
        numeric_id = folder.name.lstrip("I")

        if numeric_id in approved_ids:
            usable.append(
                {
                    "subject_id": folder.parents[2].name,
                    "sequence": folder.parents[1].name,
                    "image_id": numeric_id,
                    "n_slices": dcm_count,
                    "path": str(folder.resolve()),
                }
            )

    # os.walk order isn't guaranteed to be stable, and the seeded shuffle
    # below is only reproducible if its input order is.
    usable.sort(key=lambda d: d["path"])
    return usable


def parse_arguments():
    """Read and validate the command-line preprocessing options."""
    parser = ArgumentParser()

    parser.add_argument(
        "-i",
        "--input-dir",
        help="Input directory.",
        type=str,
        default="./data/raw/ADNI",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Output directory.",
        type=str,
        default="./data/images",
    )
    parser.add_argument(
        "-q",
        "--qc",
        help="MRI quality control file path.",
        type=str,
        default="./data/tables/MRIQC.csv",
    )
    parser.add_argument(
        "--segment",
        help="If added, enables WM/GM/CSF segmentation using ANTs Atropos.",
        action="store_true"
    )
    parser.add_argument(
        "-t",
        "--threads",
        help="Number of threads for segmentation algorithm.",
        type=int,
        default=16,
    )
    parser.add_argument(
        "-n",
        "--max-images",
        help="Maximum images to process.",
        type=int,
        required=False,
        default=None,
    )
    parser.add_argument(
        "-d",
        "--output-size",
        help="Output image size. Must be a multiple of 16.",
        type=int,
        default=256,
    )
    parser.add_argument("-s", "--seed", help="Random seed.", type=int, default=42)
    parser.add_argument(
        "-r",
        "--resume",
        help="Whether to resume from when the script crashed/terminated. \
                              Assumes that -n and -s parameters stay the same between runs.",
        action="store_true",
    )
    parser.add_argument(
        "-g", "--gpu", help="Run skullstrip on gpu.", action="store_true"
    )

    args = parser.parse_args()

    if args.output_size <= 0 or args.output_size % 16:
        parser.error("Output size must be a positive multiple of 16.")
    return args


def completed_images(out_dir, segment):
    """Return completed image IDs and clear temporary files from earlier runs."""
    required = ["img.nii.gz"]
    if segment:
        required.append("img_seg.nii.gz")

    completed = set()
    for image in Path(out_dir).glob("*/*"):
        if not image.is_dir():
            continue
        if all((image / name).is_file() for name in required):
            completed.add(image.name)
        delete_extra_files(image)
    return completed


def main():
    """Select a reproducible sample and process each remaining series."""
    args = parse_arguments()
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)

    usable_dirs = list_usable_dcm_dirs(args.input_dir, args.qc)
    print(f"\nFound {len(usable_dirs)} usable scan series.")
    if not usable_dirs:
        return

    os.makedirs(args.output_dir, exist_ok=True)
    raw_images = pd.DataFrame(usable_dirs).sample(frac=1, random_state=args.seed)
    if args.max_images is not None:
        raw_images = raw_images.head(args.max_images)

    total_images = len(raw_images)
    if args.resume:
        completed = completed_images(args.output_dir, args.segment)
        raw_images = raw_images[~raw_images["image_id"].isin(completed)]
    n_done = total_images - len(raw_images)
    print(f"{n_done} already processed, {len(raw_images)} remaining.")

    failed = []
    failed_log = os.path.join(args.output_dir, "failed_images.csv")

    for row in tqdm(
        raw_images.itertuples(index=False), initial=n_done, leave=True, total=total_images
    ):
        img_out_dir = os.path.join(args.output_dir, row.subject_id, row.image_id)
        try:
            preprocess_adni_pipeline(
                row.path, img_out_dir, args.output_size, gpu=args.gpu, segment=args.segment
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            tqdm.write(f"FAILED {row.subject_id}/{row.image_id}: {error}")
            traceback.print_exc()
            failed.append(
                {
                    "subject_id": row.subject_id,
                    "image_id": row.image_id,
                    "path": row.path,
                    "error": error,
                }
            )
            # Write after every failure so the log survives a later crash.
            pd.DataFrame(failed).to_csv(failed_log, index=False)
            delete_extra_files(img_out_dir)

    if failed:
        print(f"\n{len(failed)} image(s) failed. See {failed_log}")
    else:
        print("\nAll images processed successfully.")


if __name__ == "__main__":
    main()
