#!/usr/bin/env python3
"""
View hard masks overlaid on their input MRI volumes in napari, one pair at a time.
 
Expects the layout written by infer_masks.py:
    <root>/<image_id>/image.nii.gz
    <root>/<image_id>/mask.nii.gz
 
All volumes are stacked along a leading "image" axis, so napari's own dims
slider steps through them one by one (all volumes must share the same shape).
 
Usage:
    python view_masks.py                       # defaults to masks/v1/q1
    python view_masks.py masks/v1/q1 --3d --opacity 0.5
"""
 
import argparse
from pathlib import Path
 
import napari
import nibabel as nib
import numpy as np
 
 
def parse_args():
    p = argparse.ArgumentParser(description="Overlay masks on images in napari, one by one.")
    p.add_argument("root", nargs="?", default="masks/v1/q1",
                   help="Folder containing <image_id>/image.nii.gz and mask.nii.gz.")
    p.add_argument("--start", type=int, default=0, help="Index of the first image to show.")
    p.add_argument("--opacity", type=float, default=0.4, help="Mask overlay opacity.")
    p.add_argument("--3d", dest="three_d", action="store_true",
                   help="Start in 3D rendering instead of 2D slices.")
    return p.parse_args()
 
 
def main():
    args = parse_args()
    dirs = sorted(d for d in Path(args.root).iterdir() if d.is_dir())
    ids = [d.name for d in dirs]
 
    first = nib.load(str(dirs[0] / "image.nii.gz"))
    scale = (1.0, *(float(z) for z in first.header.get_zooms()[:3]))
 
    images = np.stack([np.squeeze(nib.load(str(d / "image.nii.gz")).get_fdata(dtype=np.float32))
                       for d in dirs])
    masks = np.stack([np.squeeze(np.asarray(nib.load(str(d / "mask.nii.gz")).dataobj))
                      for d in dirs]).astype(np.uint8)
 
    viewer = napari.Viewer(ndisplay=3 if args.three_d else 2)
    viewer.grid.enabled = False  # single view, never a grid
 
    viewer.add_image(images, name="image", colormap="gray", scale=scale,
                     contrast_limits=tuple(np.percentile(images, [1, 99.5])))
    viewer.add_labels(masks, name="mask", opacity=args.opacity, scale=scale)
 
    viewer.dims.axis_labels = ("image", "z", "y", "x")
    viewer.dims.set_current_step(0, args.start)
 
    # Show the current image ID in the window title
    def update_title(*_):
        i = viewer.dims.current_step[0]
        viewer.title = f"{ids[i]} ({i + 1}/{len(ids)})"
 
    viewer.dims.events.current_step.connect(update_title)
    update_title()
 
    napari.run()
 
 
if __name__ == "__main__":
    main()
 