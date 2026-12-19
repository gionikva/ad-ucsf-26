"""
Train XGBoost models for ADAS-Cog11 prediction and diagnosis
using features extracted from a pretrained LightMedSeg backbone.

No mask generator or PyTorch backpropagation is required.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.data import Dataset
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from torch.utils.data import DataLoader
from tqdm import tqdm
from xgboost import XGBRegressor, XGBClassifier

from models.lightmedseg import LightMedSeg
from utils.dataset import COG_COLUMNS
# from utils.dataset import CATEGORIES
from utils.wrappers.adni import get_image_paths


# ---------------------------------------------------------
# Diagnosis labels
# ---------------------------------------------------------

# ADNI DXSUM codes 1/2/3 mean CN/MCI/dementia. A diagnosis of
# dementia alone does not establish Alzheimer's etiology.
KEYS = ["subject_id", "image_id"]


def read_scans(path):
    """Normalize subject and image IDs and require one row per scan."""
    df = pd.read_csv(path, dtype=str).rename(columns={
        "PTID": "subject_id", "mri_id": "image_id", "scan_date": "image_date",
    })
    if df.columns.duplicated().any() or not set(KEYS).issubset(df):
        raise ValueError(f"{path}: expected unique subject and image ID columns.")
    df["subject_id"] = df["subject_id"].str.strip()
    df["image_id"] = df["image_id"].str.strip().str.lstrip("Ii")
    if df[KEYS].fillna("").eq("").any().any() or df.duplicated(KEYS).any():
        raise ValueError(f"{path}: missing or duplicate scan keys.")
    return df


def load_targets(args):
    """Load ADAS-Cog11 totals and optional diagnosis labels for each matched scan."""
    matches = read_scans(args.matches_path)
    if "status" in matches:
        matches = matches.loc[matches.status.eq("matched")].copy()
    if "ADAS11" in matches:
        scores = pd.to_numeric(matches["ADAS11"], errors="raise")
    else:
        items = matches[COG_COLUMNS].apply(pd.to_numeric, errors="raise")
        if (items < 0).any().any():
            raise ValueError("Negative ADAS component detected.")
        scores = items.sum(axis=1, min_count=11)
    if not scores.between(0, 70).all():
        raise ValueError("Expected complete ADAS11 scores in [0, 70].")
    targets = matches[KEYS].copy()
    targets["cog"] = scores.astype("float32")
    # if "image_date" in matches:
    #     targets["image_date"] = matches.image_date

    names = ["CN", "MCI", "Dementia"]
    if args.cog_only:
        targets["diagnosis"] = -1
        return targets, names

    dx = read_scans(args.diagnosis_path) if args.diagnosis_path else matches
    if not {"diagnosis", "diagnosis_at_mri"}.intersection(dx):
        if args.diagnosis_path:
            raise ValueError("Expected diagnosis or diagnosis_at_mri.")
        fallback = Path("data/tables/diagnosis.csv")
        if not fallback.is_file():
            raise ValueError("Supply --diagnosis-path or use --cog-only.")
        dx = read_scans(fallback)
    lookup, names = diagnosis_lookup(dx, names)
    targets = targets.merge(lookup, on=KEYS, how="left", validate="one_to_one")
    targets["diagnosis"] = targets.diagnosis.fillna(-1).astype(int)
    return targets, names


def diagnosis_lookup(dx, names):
    """Encode documented diagnoses and return their scan keys and class names."""
    if "diagnosis_status" in dx:
        dx = dx.loc[dx.diagnosis_status.eq("documented")]
    if "diagnosis_at_mri" in dx:
        labels = dx["diagnosis_at_mri"].str.strip()
        mapping = {"1": 0, "2": 1, "3": 2}
    else:
        labels = dx["diagnosis"].str.strip().str.upper()
        if labels.eq("AD").any():
            names = ["CN", "MCI", "AD"]
        mapping = {name.upper(): i for i, name in enumerate(names)}
    codes = labels.map(mapping)
    if (labels.notna() & codes.isna()).any():
        raise ValueError(f"Unexpected diagnosis labels. Expected {list(mapping)}.")
    lookup = dx[KEYS].copy()
    lookup["diagnosis"] = codes
    return lookup, names


# Demographic inputs are disabled for the MRI-only baseline.
# def demographic_features(scans, path):
    # """Use the branch's demographic encoding, leaving missing numbers for XGB."""
    # raw = pd.read_csv(path, dtype=str)
    # raw["VISDATE"] = pd.to_datetime(raw.VISDATE, format="mixed", errors="coerce")
    # raw["PTDOB"] = pd.to_datetime(raw.PTDOB, format="mixed", errors="coerce")
    # raw.loc[raw.PTRACCAT.str.contains("|", regex=False, na=False), "PTRACCAT"] = "6"
    # cols = ["PTDOBYY", "PTEDUCAT", *CATEGORIES]
    # numeric = raw[cols].apply(pd.to_numeric, errors="coerce")
    # raw[cols] = numeric.mask(numeric < 0)
    # demo = raw.sort_values("VISDATE").groupby("PTID").first()
    # df = scans.join(demo, on="subject_id", how="left")
    # birth = (df.PTDOB + pd.Timedelta(days=14)).fillna(
    #     pd.to_datetime(df.PTDOBYY.astype("Int64").astype(str) + "-07-01", errors="coerce")
    # )
    # age = (pd.to_datetime(df.image_date) - birth).dt.days / 36525
    # features = pd.DataFrame({"AGE": age, "PTEDUCAT": df.PTEDUCAT / 20})
    # for col, categories in CATEGORIES.items():
    #     for code in categories:
    #         features[f"{col}_{code}"] = df[col].eq(code)
    # return features.to_numpy(dtype="float32")


def make_dataset(args):
    """Pair MRI paths with targets and load the images lazily using MONAI."""
    targets, names = load_targets(args)
    files = pd.DataFrame(get_image_paths(args.images_path))
    if files.empty:
        raise ValueError("No preprocessed MRI files found.")
    files["image_id"] = files.image_id.astype(str)
    scans = files.merge(targets, on=KEYS, validate="one_to_one")
    if scans.empty:
        raise ValueError("No MRI files matched both subject and image IDs.")
    # if args.demographics:
    #     scans["dem"] = list(demographic_features(scans, args.demographics_path))
    scans = scans.rename(columns={"mri_path": "mri"})
    columns = KEYS + ["mri", "cog", "diagnosis"]
    # if args.demographics:
    #     columns.append("dem")
    dataset = Dataset(
        scans[columns].to_dict("records"),
        transform=Compose([LoadImaged(keys="mri"), EnsureChannelFirstd(keys="mri")]),
    )
    return dataset, names


# ---------------------------------------------------------
# Load segmentation backbone
# ---------------------------------------------------------

def load_backbone(weights_path, device):
    """
    Load and freeze the pretrained segmentation model.
    """

    print(f"Loading segmentation weights from {weights_path}")

    model = LightMedSeg.load(
        weights_path,
        device="cpu",
    )

    model = model.to(device)

    model.requires_grad_(False)
    model.eval()

    return model


# ---------------------------------------------------------
# MRI feature extraction
# ---------------------------------------------------------

def pool_features(feature_map, pool_size=1):
    """
    Convert a 3D feature map into a fixed-length vector.

    Input:
        (B, C, D, H, W)

    Output:
        (B, C * pool_size ** 3)
    """

    pooled = F.adaptive_avg_pool3d(
        feature_map,
        output_size=(pool_size,) * 3,
    )

    return pooled.flatten(start_dim=1)


def batch_features(model, batch, device, use_skips, pool_size):
    """Pool only MRI representations for both XGBoost models."""
    images = batch["mri"].to(device, dtype=torch.float32)
    bottleneck, skip_2, skip_1 = model.forward_bottleneck(images)
    maps = [bottleneck]
    if use_skips:
        maps.extend([skip_2, skip_1])

    features = torch.cat([pool_features(layer, pool_size) for layer in maps], dim=1).cpu()
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite MRI features.")
    # if "dem" in batch:
    #     features = torch.cat([features, batch["dem"].float().cpu()], dim=1)
    return features.numpy()


@torch.no_grad()
def extract_features(
    model,
    dataloader,
    device,
    *,
    use_skips=True,
    pool_size=1,
):
    """
    Extract fixed MRI features from the frozen backbone.

    Returns:
        X: pooled MRI features
        y_cog: ADAS-Cog11 totals
        y_dx: Diagnosis labels
        subject_ids: Participant IDs
        image_ids: MRI IDs
    """

    model.eval()

    features = []
    cognitive_scores = []
    diagnoses = []

    subject_ids = []
    image_ids = []

    for batch in tqdm(
        dataloader,
        desc="Extracting MRI features",
    ):
        features.append(batch_features(model, batch, device, use_skips, pool_size))
        cognitive_scores.append(batch["cog"].float().cpu().numpy())
        subject_ids.extend(batch["subject_id"])
        image_ids.extend(batch["image_id"])
        diagnoses.extend(batch["diagnosis"].tolist())

    if not features:
        raise ValueError("No MRI features were extracted.")

    feature_matrix = np.concatenate(features, axis=0)

    y_cog = np.concatenate(
        cognitive_scores,
        axis=0,
    )

    y_dx = np.asarray(diagnoses, dtype=np.int64)

    subject_ids = np.asarray(subject_ids)
    image_ids = np.asarray(image_ids)

    if np.isinf(feature_matrix).any():
        raise ValueError(
            "Non-finite values detected in extracted features."
        )

    print(f"Feature matrix shape: {feature_matrix.shape}")
    print(f"Cognitive scores: {y_cog.shape}")
    print(f"Available diagnoses: {(y_dx >= 0).sum()}")
    print(f"Missing diagnoses: {(y_dx < 0).sum()}")

    return {
        "X": feature_matrix,
        "y_cog": y_cog,
        "y_dx": y_dx,
        "subject_ids": subject_ids,
        "image_ids": image_ids,
    }


# ---------------------------------------------------------
# Dataset splitting
# ---------------------------------------------------------

def subset(data, indices):
    """Select the same scan rows from every array in a split."""
    return {
        key: value[indices]
        for key, value in data.items()
    }


def split_validation(data, val_ratio, seed):
    """
    Split the development dataset by participant.
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_ratio,
        random_state=seed,
    )

    train_idx, val_idx = next(
        splitter.split(
            data["X"],
            groups=data["subject_ids"],
        )
    )

    train_data = subset(data, train_idx)
    val_data = subset(data, val_idx)

    return train_data, val_data


def check_splits(train_data, val_data, test_data):
    """
    Prevent participant leakage across splits.
    """

    train_ids = set(train_data["subject_ids"])
    val_ids = set(val_data["subject_ids"])
    test_ids = set(test_data["subject_ids"])

    if train_ids & val_ids:
        raise ValueError("Train/validation subject overlap.")

    if train_ids & test_ids:
        raise ValueError("Train/test subject overlap.")

    if val_ids & test_ids:
        raise ValueError("Validation/test subject overlap.")

    print("\nDataset statistics")

    for name, data in [
        ("Train", train_data),
        ("Validation", val_data),
        ("Test", test_data),
    ]:
        print(
            f"{name}: "
            f"{len(data['X'])} scans, "
            f"{len(set(data['subject_ids']))} subjects"
        )


# ---------------------------------------------------------
# XGBoost cognitive score regression
# ---------------------------------------------------------

def train_cogscore(train_data, val_data, args):
    """
    Train an XGBoost regressor for ADAS-Cog11.
    """

    print("\nTraining cognitive score regressor...")

    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        early_stopping_rounds=args.patience,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )

    model.fit(
        train_data["X"],
        train_data["y_cog"],
        eval_set=[
            (
                val_data["X"],
                val_data["y_cog"],
            )
        ],
        verbose=50,
    )

    print(f"Best iteration: {model.best_iteration}")

    return model


# ---------------------------------------------------------
# XGBoost diagnosis classification
# ---------------------------------------------------------

def train_diagnosis(train_data, val_data, args):
    """
    Train a three-class XGBoost classifier.

    0 = CN
    1 = MCI
    2 = Dementia (or explicitly provided AD)
    """

    print("\nTraining diagnosis classifier...")

    # Ignore scans without a matched diagnosis.
    train_mask = train_data["y_dx"] >= 0
    val_mask = val_data["y_dx"] >= 0

    x_train = train_data["X"][train_mask]
    y_train = train_data["y_dx"][train_mask]

    x_val = val_data["X"][val_mask]
    y_val = val_data["y_dx"][val_mask]

    if set(np.unique(y_train)) != {0, 1, 2}:
        raise ValueError(
            "Training set must contain all three diagnosis classes."
        )

    if len(y_val) == 0:
        raise ValueError(
            "No validation diagnosis labels available."
        )

    print(
        "Training class counts:",
        np.bincount(y_train, minlength=3),
    )

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        early_stopping_rounds=args.patience,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )

    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        verbose=50,
    )

    print(f"Best iteration: {model.best_iteration}")

    return model


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_cogscore(model, data):
    """
    Evaluate cognitive score predictions.
    """

    y_true = data["y_cog"]
    y_pred = model.predict(data["X"])

    metrics = {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "r2": (
            float(r2_score(y_true, y_pred))
            if len(np.unique(y_true)) > 1
            else None
        ),
    }

    print("\nCognitive score results")

    for metric, value in metrics.items():
        if value is not None:
            print(f"{metric.upper()}: {value:.4f}")

    return metrics, y_pred


def evaluate_diagnosis(model, data, dx_names):
    """
    Evaluate diagnosis classification.
    """

    mask = data["y_dx"] >= 0

    features = data["X"][mask]
    y_true = data["y_dx"][mask]

    if len(y_true) == 0:
        return None

    y_pred = model.predict(features)
    y_prob = model.predict_proba(features)

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1, 2],
        ).tolist(),
    }

    if len(np.unique(y_true)) == 3:
        metrics["auc"] = float(
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
            )
        )
    else:
        metrics["auc"] = None

    print("\nDiagnosis results")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=dx_names,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    if metrics["auc"] is not None:
        print(f"Macro AUC: {metrics['auc']:.4f}")

    return metrics


# ---------------------------------------------------------
# Save predictions
# ---------------------------------------------------------

def save_predictions(
    data,
    cog_model,
    dx_model,
    output_path,
    dx_names,
):
    """
    Save per-scan predictions for later comparisons.
    """

    cog_pred = cog_model.predict(data["X"])

    df = pd.DataFrame({
        "subject_id": data["subject_ids"],
        "image_id": data["image_ids"],
        "true_cogscore": data["y_cog"],
        "predicted_cogscore": cog_pred,
    })
    if dx_model is not None:
        probabilities = dx_model.predict_proba(data["X"])
        df["true_diagnosis"] = [dx_names[i] if i >= 0 else None for i in data["y_dx"]]
        df["predicted_diagnosis"] = np.asarray(dx_names)[probabilities.argmax(axis=1)]
        for i, name in enumerate(dx_names):
            df[f"prob_{name}"] = probabilities[:, i]

    df.to_csv(output_path, index=False)


# ---------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------

def parse_arguments():
    """Parse the training and data selection options."""
    parser = argparse.ArgumentParser(
        description=(
            "Train XGBoost for ADAS-Cog11 "
            "prediction and diagnosis."
        )
    )

    parser.add_argument(
        "-w", "--weights",
        type=str,
        required=True,
        help="Pretrained LightMedSeg checkpoint.",
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        required=True,
        help="Output directory.",
    )

    parser.add_argument(
        "--images-path",
        type=str,
        default="./data/images/train",
    )

    parser.add_argument(
        "--matches-path",
        type=str,
        default=("data/tables/matches.csv" if Path("data/tables/matches.csv").is_file()
                 else "MRI_ADAS11_matches.csv"),
    )

    # parser.add_argument(
    #     "--demographics-path",
    #     type=str,
    #     default="./data/tables/DEMOG.csv",
    # )

    parser.add_argument(
        "--diagnosis-path",
        type=str,
        help="Optional visit-matched diagnosis CSV overriding labels in matches.",
    )

    parser.add_argument(
        "--cog-only", action="store_true",
        help="Train only ADAS11 regression without reading diagnosis labels.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--pool-size",
        type=int,
        default=1,
    )

    # parser.add_argument(
    #     "--demographics",
    #     action="store_true",
    #     help="Include demographic features.",
    # )

    parser.add_argument(
        "--no-skips",
        action="store_true",
        help="Use only the deepest encoder output.",
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Save extracted feature matrices.",
    )

    return parser.parse_args()


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def prepare_splits(args, device):
    """Extract features and split scans by participant before fitting either model."""
    dataset, dx_names = make_dataset(args)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    backbone = load_backbone(args.weights, device)
    data = extract_features(
        backbone, loader, device,
        use_skips=not args.no_skips,
        pool_size=args.pool_size,
    )
    development_data, test_data = split_validation(data, args.test_ratio, args.seed)

    # Create participant-level validation split.
    train_data, val_data = split_validation(
        development_data,
        args.val_ratio,
        args.seed,
    )

    check_splits(
        train_data,
        val_data,
        test_data,
    )

    datasets = {
        "train": train_data,
        "validation": val_data,
        "test": test_data,
    }

    if not args.cog_only:
        for name in ("train", "validation"):
            if not (datasets[name]["y_dx"] >= 0).any():
                raise ValueError(f"No documented diagnoses in {name}. Check IDs or use --cog-only.")

    return datasets, dx_names


def save_splits(datasets, output_dir, save_features):
    """Save scan assignments and optionally the extracted features for each split."""
    output_dir.mkdir(parents=True, exist_ok=False)
    split_rows = []

    for split_name, data in datasets.items():

        split_rows.append(
            pd.DataFrame({
                "subject_id": data["subject_ids"],
                "image_id": data["image_ids"],
                "split": split_name,
            })
        )

        if save_features:
            np.savez_compressed(
                output_dir / f"{split_name}_features.npz",
                **data,
            )

    pd.concat(
        split_rows,
        ignore_index=True,
    ).to_csv(
        output_dir / "splits.csv",
        index=False,
    )


def main():
    """Extract MRI features, train the requested models and save their results."""
    args = parse_arguments()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    output_dir = Path(args.output)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")

    datasets, dx_names = prepare_splits(args, device)
    save_splits(datasets, output_dir, args.save_features)
    train_data = datasets["train"]
    val_data = datasets["validation"]

    # Train XGBoost models.
    cog_model = train_cogscore(
        train_data,
        val_data,
        args,
    )

    cog_model.save_model(str(output_dir / "xgb_cogscore.json"))
    dx_model = None
    if not args.cog_only:
        dx_model = train_diagnosis(train_data, val_data, args)
        dx_model.save_model(str(output_dir / "xgb_diagnosis.json"))

    # Evaluate all splits.
    results = {}

    for split_name, data in datasets.items():

        print(f"\n{'=' * 50}")
        print(f"{split_name.upper()} RESULTS")
        print(f"{'=' * 50}")

        cog_metrics, _ = evaluate_cogscore(
            cog_model,
            data,
        )

        results[split_name] = {
            "cogscore": cog_metrics,
            "n_scans": len(data["X"]),
        }
        if dx_model is not None:
            results[split_name]["diagnosis"] = evaluate_diagnosis(dx_model, data, dx_names)
            results[split_name]["n_diagnoses"] = int((data["y_dx"] >= 0).sum())

        save_predictions(
            data,
            cog_model,
            dx_model,
            output_dir / f"{split_name}_predictions.csv",
            dx_names,
        )

    # Save evaluation metrics.
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=4,
            allow_nan=False,
        )

    # Save experiment configuration.
    config = vars(args).copy()

    config["feature_dimension"] = int(
        train_data["X"].shape[1]
    )

    if dx_model is not None:
        config["diagnosis_mapping"] = {name: i for i, name in enumerate(dx_names)}
        config["dx_best_iteration"] = int(dx_model.best_iteration)

    config["cog_best_iteration"] = int(
        cog_model.best_iteration
    )

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
