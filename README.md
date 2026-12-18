
<!-- TODO: fix pretraining instructions and directory etc -->
# ad-ucsf-26
Alzheimer's disease UCSF/Berkeley/BU research project 2026.
# Pretraining

## Acquiring the data
Visit the [loni website](https://ida.loni.usc.edu) and apply for access to ADNI from the "Studies you can apply to" panel on the right. 

Once access has been granted, navigate to the ARC Builder by clicking on the menu on the top right.

The ARC builder should open with the tables section. Navigate to the `"Downloads"` tab, go to `"Study Files"`, search for `"MAYO ADIR LAB MRI quality"`. Download the table and save it to `ad-ucsf-26/data/tables/MRIQC.csv`.

This file is used to programatically identify suitable structural MRI scans and generate a list of image IDs that you will later download.
 
To generate the image IDs, run `python misc/gen_image_ids.py`, optionally with the `-n` parameter (I recommend starting with 5000) to generate a list of image IDs. 

Then, go back to the ADNI ARC builder, click on the `+` (new filter) button in the bottom pane and choose `"choose images from image IDs that you provide"`. Then, paste in the content of `images_sample.txt`, click on `"Add Image IDs"` and then `"Done"`.

Afterward, navigate to `"Downloads" > "Images"` and download the files. Once the files have been downloaded, extract them all into the directory `ad-ucsf-26/data/raw/ADNI`. Please make sure that the `data/raw/ADNI` directory contains the subfolders corresponding to the study particpants.

## Preprocessing the data
First, install the dependencies by running `pip install -r requirements.txt`. 

To preprocess the data, run `python preprocess.py -d 192 --segment`. In case the script crashes or is interrupted, you may resume preprocessing with `python preprocess.py -d 192 -r`, though do note this functionality has not been extensively tested so I would use it with caution. In general, you may `python preprocess.py --help` for all available options.

## Segmentation pretraining
To train the (LightMedSeg) backbone on the BM/WM/CSF segmentation pretraining task, run 

```python train_seg.py -o weights/<placeholder> --batch-size <BATCH_SIZE> -e 100 -s medium -a --deep-supervision```.


By default, this will *not* downsample the input `192^3` volumes to avoid destroying fine detail, which might result in out of memory errors and very slow training. If this does occur, simply add the `-d` or `--downsample` parameter to enable downsampling in the model. 

# Training (Main Model)

## Acquiring the data

Open the ADNI ARC Builder and download the following files:\
`Downloads > Tables > Key MRI`: save as `data/tables/KEYMRI.csv` for convenience.\
`Downloads > Study Files > MAYO ADIR LAB MRI Quality`: save as `data/tables/MRIQC.csv`
<!-- `Downloads > Tables > PTDEMOG`: save as `tables/DEMOG.csv` -->

To generate the image IDs and mri-cogscore matches for for cogscore inference, run:
> python data_acquisition/gen_mri_score_matches.py \\ \
> &emsp; -o ./data/tables/matches.csv \\ \
> &emsp; -n 5000 \\ \
> &emsp; --max-gap-days 5 


Then, go back to the ADNI ARC builder, click on the `+` (new filter) button in the bottom pane and choose `"choose images from image IDs that you provide"`. Then, paste in the content of `data_acquisition/cog_inference_images.txt`, click on `"Add Image IDs"` and then `"Done"`.

Go to `"Downloads" > "Images"` and download the files. Once the files have been downloaded, extract them all into the directory `ad-ucsf-26/data/raw/cog_training`. Please make sure that the `data/raw/cog_training` directory contains the subfolders corresponding to the study particpants.

## Preprocessing

To preprocess the data, run:
> python preprocess.py -d 192 \\ \
> &emsp; -i ./data/raw/cog_training/ \\ \
> &emsp; -o ./data/images/train

You may add the `-r` flag to resume training from the last processed image in case the script stops preemptively.

## Preliminary Training
Before training, please ensure that the best segmentation backbone (pretraining) weights are located in their relevant directories:\
 `weights/lightmedseg/downsampled` and `weights/lightmedseg/fullres`.

To train the 11 models (one for each ADAS11 subscore), run:
> python train_ensemble.py \\\
> &emsp; -w weights/lightmedseg/{downsampled/fullres}/best.pth \\\
> &emsp; -o weights/sr_cog_v{variant}_r{run_number} \\\
> &emsp; -v {variant} \\\
> &emsp; -b {batch_size} \\\
> &emsp; -e {epochs} \\\
> &emsp; -s 1 192 192 192 \\\
> &emsp; --lr-range 5e-4:5e-9 \\\
> &emsp; --num-workers {num_dataset_workers} \\\
> &emsp; --no-demog --domain-augment 

Please run this code a total number of 6 times, with all combinations of `downsampled/fullres` and `--variant` (1, 2, or 3) parameters. That is,
for the downampled segmentation backbone version, run the code 3 times with the variants parameter being 1, 2, or 3. Do the same for the full-res version. The goal is to train 6 different model types and evaluate which one performs best. We will then train and test the best performing model on more data, optionally attempting to modify it to improve performance or interpretability. You may start with 50 epochs to save time. In addition, please set `--num-workers` to the number of available cores/threads to speed up data loading.
<!-- ## MRI–ADAS-Cog11 pairing and slice-count filtering
 
Run `MRI_ADAS-Cog11_Matching.py` from the repository root to generate up to 10,000 unique image IDs paired with complete ADAS-Cog11 subscores. The generator reads CSV metadata only. Prepare these inputs:
 
- `data/tables/All_Subjects_Key_MRI_13Nov2026.csv` with `image_id`, `subject_id`, and `image_date`.
- `data/tables/MRIQC.csv`, the MAYO ADIR LAB MRI inventory, with `image_id`, `SeriesType`, `AcquisitionType`, and `SlicesPerVolume`.
- `data/tables/ADAS.csv` with `PTID`, `VISDATE`, and scored ADAS components.
The script filters the Mayo inventory to T1-weighted 3D acquisitions with `SlicesPerVolume >= --min-slices` (default 100). Missing or non-numeric slice counts fail the filter. In-plane dimensions (rows and columns) are not checked.
 
```
python MRI_ADAS-Cog11_Matching.py --min-slices 100 --n-images 10000 --output MRI_ADAS11_pairs.csv
```
 
The output contains `subject_id,image_id,image_date,score_date,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11`. The component columns map in order to `Q1SCORE,Q2SCORE,Q3SCORE,Q5SCORE,Q6SCORE,Q7SCORE,Q8SCORE,Q9SCORE,Q10SCORE,Q11SCORE,Q12SCORE`. Output `q4` is therefore source `Q5SCORE` (naming), not delayed recall. Delayed recall (`Q4SCORE`) and number cancellation (`Q13SCORE`) are excluded from the 11-item score.
 
Matching selects the closest complete assessment for the same participant within 90 days before or after the scan. Ambiguous matches are excluded. Sampling occurs after matching, with seed 42 by default. If fewer than 10,000 images qualify, the script exports all eligible pairs. Use `--n-images 0` for the full eligible list and `--help` for input paths, the date window, and sampling options.
 
Image IDs are written without the leading `I` (for example, `12345` rather than `I12345`). The `image_id` column can be converted to a comma-separated list for ADNI's image-ID filter; add the `I` prefix back if the filter requires it. Multiple images can share an assessment; keep all records from a participant in the same training, validation, or test split. -->
 
## XGBoost cognitive score prediction and diagnosis

`train_xgb.py` extends the feature extraction approach used in `models/msr_cog.py` by utilizing the pretrained LightMedSeg segmentation backbone from `models/lightmedseg.py`. Bottleneck and skip connection features are extracted from unmasked MRI scans, pooled, and optionally concatenated with demographic information.

Inspired by Ma et al., two independent XGBoost models are trained to predict ADAS-Cog11 scores (regression) and clinical diagnosis (classification). Since XGBoost does not support backpropagation through the mask generator, the segmentation backbone remains frozen. This serves as a baseline for comparison against the mask-based model.

First, install XGBoost by running `pip install xgboost`.

To train both models using pretrained segmentation weights, run

```python train_xgb.py -w weights/seg/best.pth -o weights/xgb --matches-path MRI_ADAS11_matches.csv --batch-size 2```

To include demographic information, add `--demographics`. To train only the cognitive score regressor, add `--cog-only`. You may also add `--save-features` to save the extracted MRI features or `--no-skips` to exclude skip connections.

Trained models, evaluation metrics, and predictions are saved to the specified output directory. Run `python train_xgb.py --help` for all available options.