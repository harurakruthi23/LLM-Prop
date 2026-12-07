import os
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

import joblib


# ==================================================
# SETTINGS
# ==================================================

SEED = 42
EPOCHS = 35
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 6

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(BASE_DIR, "integrated_data")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cpu")


# ==================================================
# LOAD DATA
# ==================================================

print("\nLoading datasets...")

train_df = pd.read_csv(
    os.path.join(DATA_DIR, "combined_train.csv"),
    low_memory=False
)

valid_df = pd.read_csv(
    os.path.join(DATA_DIR, "combined_validation.csv"),
    low_memory=False
)

test_df = pd.read_csv(
    os.path.join(DATA_DIR, "combined_test.csv"),
    low_memory=False
)

print("Train:", len(train_df))
print("Validation:", len(valid_df))
print("Test:", len(test_df))


# ==================================================
# FEATURES
# ==================================================

embedding_cols = sorted(
    [c for c in train_df.columns if c.startswith("text_emb_")],
    key=lambda x: int(x.rsplit("_", 1)[1])
)

crystal_cols = [
    "number_of_atoms",
    "number_of_elements",
    "lattice_a",
    "lattice_b",
    "lattice_c",
    "angle_alpha",
    "angle_beta",
    "angle_gamma",
    "density",
    "mean_bond_length",
    "min_bond_length",
    "max_bond_length",
    "bond_count",
    "mean_coordination_number",
    "min_coordination_number",
    "max_coordination_number"
]

if len(embedding_cols) != 512:
    raise ValueError("Expected exactly 512 text embeddings.")

if len(crystal_cols) != 16:
    raise ValueError("Expected exactly 16 numerical features.")

for df in [train_df, valid_df, test_df]:
    for col in embedding_cols + crystal_cols:
        if col not in df.columns:
            raise ValueError(f"Missing feature: {col}")

print("\nFeature configuration:")
print("Band gap input: 528 features")
print("Volume input: 16 features")
print("Classification input: 16 features")


# ==================================================
# PREPROCESSING
# ==================================================

def get_raw_features(df, columns):
    return (
        df[columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=np.float32)
    )


# Band gap branch: text + numerical

Xbg_train_raw = get_raw_features(
    train_df, embedding_cols + crystal_cols
)

Xbg_valid_raw = get_raw_features(
    valid_df, embedding_cols + crystal_cols
)

Xbg_test_raw = get_raw_features(
    test_df, embedding_cols + crystal_cols
)


# Volume and classification branches: numerical only

Xnum_train_raw = get_raw_features(train_df, crystal_cols)
Xnum_valid_raw = get_raw_features(valid_df, crystal_cols)
Xnum_test_raw = get_raw_features(test_df, crystal_cols)


# Separate imputers

bg_imputer = SimpleImputer(strategy="median")
num_imputer = SimpleImputer(strategy="median")

Xbg_train_imp = bg_imputer.fit_transform(Xbg_train_raw)
Xbg_valid_imp = bg_imputer.transform(Xbg_valid_raw)
Xbg_test_imp = bg_imputer.transform(Xbg_test_raw)

Xnum_train_imp = num_imputer.fit_transform(Xnum_train_raw)
Xnum_valid_imp = num_imputer.transform(Xnum_valid_raw)
Xnum_test_imp = num_imputer.transform(Xnum_test_raw)


# Separate feature scalers

bg_feature_scaler = StandardScaler()
num_feature_scaler = StandardScaler()

Xbg_train = bg_feature_scaler.fit_transform(
    Xbg_train_imp
).astype(np.float32)

Xbg_valid = bg_feature_scaler.transform(
    Xbg_valid_imp
).astype(np.float32)

Xbg_test = bg_feature_scaler.transform(
    Xbg_test_imp
).astype(np.float32)

Xnum_train = num_feature_scaler.fit_transform(
    Xnum_train_imp
).astype(np.float32)

Xnum_valid = num_feature_scaler.transform(
    Xnum_valid_imp
).astype(np.float32)

Xnum_test = num_feature_scaler.transform(
    Xnum_test_imp
).astype(np.float32)


# ==================================================
# TARGETS
# ==================================================

def numeric_target(df, name):
    return pd.to_numeric(
        df[name], errors="coerce"
    ).to_numpy(dtype=np.float32)


ybg_train = numeric_target(train_df, "band_gap")
ybg_valid = numeric_target(valid_df, "band_gap")
ybg_test = numeric_target(test_df, "band_gap")

yvol_train = numeric_target(train_df, "volume")
yvol_valid = numeric_target(valid_df, "volume")
yvol_test = numeric_target(test_df, "volume")


def class_target(series):
    mapping = {
        True: 1.0,
        False: 0.0,
        "True": 1.0,
        "False": 0.0,
        "true": 1.0,
        "false": 0.0,
        1: 1.0,
        0: 0.0,
        "1": 1.0,
        "0": 0.0
    }

    return series.map(mapping).to_numpy(dtype=np.float32)


ycls_train = class_target(train_df["is_gap_direct"])
ycls_valid = class_target(valid_df["is_gap_direct"])
ycls_test = class_target(test_df["is_gap_direct"])


# Missing target masks

bg_mask_train = np.isfinite(ybg_train)
bg_mask_valid = np.isfinite(ybg_valid)

vol_mask_train = np.isfinite(yvol_train)
vol_mask_valid = np.isfinite(yvol_valid)

cls_mask_train = np.isfinite(ycls_train)
cls_mask_valid = np.isfinite(ycls_valid)


# Separate target scalers

bg_scaler = StandardScaler()
vol_scaler = StandardScaler()

bg_train_scaled = np.zeros(len(train_df), dtype=np.float32)
bg_valid_scaled = np.zeros(len(valid_df), dtype=np.float32)

vol_train_scaled = np.zeros(len(train_df), dtype=np.float32)
vol_valid_scaled = np.zeros(len(valid_df), dtype=np.float32)

bg_train_scaled[bg_mask_train] = bg_scaler.fit_transform(
    ybg_train[bg_mask_train].reshape(-1, 1)
).ravel()

bg_valid_scaled[bg_mask_valid] = bg_scaler.transform(
    ybg_valid[bg_mask_valid].reshape(-1, 1)
).ravel()

vol_train_scaled[vol_mask_train] = vol_scaler.fit_transform(
    yvol_train[vol_mask_train].reshape(-1, 1)
).ravel()

vol_valid_scaled[vol_mask_valid] = vol_scaler.transform(
    yvol_valid[vol_mask_valid].reshape(-1, 1)
).ravel()


# Classification class weight

positive_count = np.sum(ycls_train[cls_mask_train] == 1)
negative_count = np.sum(ycls_train[cls_mask_train] == 0)

if positive_count == 0 or negative_count == 0:
    raise ValueError("Training data must contain both classes.")

pos_weight_value = negative_count / positive_count

print("\nPositive class weight:", round(pos_weight_value, 3))


# ==================================================
# MODEL ARCHITECTURE
# ==================================================

class TaskSpecificModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Branch 1: Band gap (528 features)

        self.band_gap_branch = nn.Sequential(
            nn.Linear(528, 256),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(128, 1)
        )

        # Branch 2: Volume (16 features)

        self.volume_branch = nn.Sequential(
            nn.Linear(16, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, 1)
        )

        # Branch 3: Classification (16 features)

        self.classification_branch = nn.Sequential(
            nn.Linear(16, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, 1)
        )

    def forward(self, xbg, xnum):

        pred_bg = self.band_gap_branch(xbg).squeeze(1)

        pred_vol = self.volume_branch(xnum).squeeze(1)

        pred_cls = self.classification_branch(
            xnum
        ).squeeze(1)

        return pred_bg, pred_vol, pred_cls


model = TaskSpecificModel().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

mse = nn.MSELoss()

pos_weight = torch.tensor(
    [pos_weight_value],
    dtype=torch.float32
)

bce = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ==================================================
# TRAINING DATA
# ==================================================

def safe_target(arr):
    return np.nan_to_num(
        arr, nan=0.0
    ).astype(np.float32)


train_tensors = TensorDataset(
    torch.from_numpy(Xbg_train),
    torch.from_numpy(Xnum_train),

    torch.from_numpy(safe_target(bg_train_scaled)),
    torch.from_numpy(safe_target(vol_train_scaled)),
    torch.from_numpy(safe_target(ycls_train)),

    torch.from_numpy(bg_mask_train.astype(np.float32)),
    torch.from_numpy(vol_mask_train.astype(np.float32)),
    torch.from_numpy(cls_mask_train.astype(np.float32))
)

train_loader = DataLoader(
    train_tensors,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# Validation tensors

Xbgv = torch.from_numpy(Xbg_valid).to(device)
Xnumv = torch.from_numpy(Xnum_valid).to(device)

bgv = torch.from_numpy(bg_valid_scaled).to(device)
volv = torch.from_numpy(vol_valid_scaled).to(device)
clsv = torch.from_numpy(safe_target(ycls_valid)).to(device)

mbgv = torch.from_numpy(
    bg_mask_valid.astype(np.float32)
).to(device)

mvolv = torch.from_numpy(
    vol_mask_valid.astype(np.float32)
).to(device)

mclsv = torch.from_numpy(
    cls_mask_valid.astype(np.float32)
).to(device)


# ==================================================
# TRAINING LOOP
# ==================================================

print("\nStarting task-specific training...")

best_val = float("inf")
best_epoch = 0
wait = 0

history = []

MODEL_PATH = os.path.join(
    OUT_DIR, "task_specific_model.pth"
)

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0.0

    for batch in train_loader:

        (
            xb_bg, xb_num,
            bgb, vb, cb,
            mbg, mv, mc
        ) = batch

        xb_bg = xb_bg.to(device)
        xb_num = xb_num.to(device)

        bgb = bgb.to(device)
        vb = vb.to(device)
        cb = cb.to(device)

        mbg = mbg.to(device).bool()
        mv = mv.to(device).bool()
        mc = mc.to(device).bool()

        pred_bg, pred_vol, pred_cls = model(
            xb_bg, xb_num
        )

        losses = []

        if mbg.any():
            losses.append(
                mse(pred_bg[mbg], bgb[mbg])
            )

        if mv.any():
            losses.append(
                mse(pred_vol[mv], vb[mv])
            )

        if mc.any():
            losses.append(
                bce(pred_cls[mc], cb[mc])
            )

        loss = torch.stack(losses).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation

    model.eval()

    with torch.no_grad():

        pbg, pvol, pcl = model(
            Xbgv, Xnumv
        )

        val_losses = []

        if mbgv.any():
            val_losses.append(
                mse(pbg[mbgv.bool()], bgv[mbgv.bool()]).item()
            )

        if mvolv.any():
            val_losses.append(
                mse(pvol[mvolv.bool()], volv[mvolv.bool()]).item()
            )

        if mclsv.any():
            val_losses.append(
                bce(pcl[mclsv.bool()], clsv[mclsv.bool()]).item()
            )

        val_loss = float(np.mean(val_losses))

    train_loss = total_loss / len(train_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train: {train_loss:.4f} | "
        f"Validation: {val_loss:.4f}"
    )

    if val_loss < best_val:

        best_val = val_loss
        best_epoch = epoch
        wait = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

    else:

        wait += 1

        if wait >= PATIENCE:
            print("\nEarly stopping.")
            break


# ==================================================
# RESTORE BEST MODEL
# ==================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

print("\nBest epoch:", best_epoch)


# ==================================================
# VALIDATION PREDICTIONS
# ==================================================

with torch.no_grad():

    val_bg_s, val_vol_s, val_cls_logits = model(
        Xbgv, Xnumv
    )

    val_bg = bg_scaler.inverse_transform(
        val_bg_s.numpy().reshape(-1, 1)
    ).ravel()

    val_vol = vol_scaler.inverse_transform(
        val_vol_s.numpy().reshape(-1, 1)
    ).ravel()

    val_prob = torch.sigmoid(
        val_cls_logits
    ).numpy()


# Select classification threshold using validation only

best_threshold = 0.50
best_f1 = -1

valid_mask = np.isfinite(ycls_valid)

for threshold in np.linspace(0.05, 0.95, 181):

    predictions = (
        val_prob[valid_mask] >= threshold
    ).astype(int)

    score = f1_score(
        ycls_valid[valid_mask].astype(int),
        predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = float(threshold)

print("\nValidation-selected threshold:", best_threshold)
print("Validation F1:", best_f1)


# ==================================================
# TEST EVALUATION
# ==================================================

Xbgt = torch.from_numpy(Xbg_test).to(device)
Xnumt = torch.from_numpy(Xnum_test).to(device)

with torch.no_grad():

    test_bg_s, test_vol_s, test_cls_logits = model(
        Xbgt, Xnumt
    )

    pred_bg = bg_scaler.inverse_transform(
        test_bg_s.numpy().reshape(-1, 1)
    ).ravel()

    pred_vol = vol_scaler.inverse_transform(
        test_vol_s.numpy().reshape(-1, 1)
    ).ravel()

    pred_prob = torch.sigmoid(
        test_cls_logits
    ).numpy()

pred_cls = (
    pred_prob >= best_threshold
).astype(int)


# ==================================================
# METRICS
# ==================================================

def regression_metrics(y_true, y_pred):

    mask = np.isfinite(y_true)

    return {
        "count": int(mask.sum()),

        "MAE": float(
            mean_absolute_error(
                y_true[mask], y_pred[mask]
            )
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    y_true[mask], y_pred[mask]
                )
            )
        ),

        "R2": float(
            r2_score(
                y_true[mask], y_pred[mask]
            )
        ) if mask.sum() > 1 else None
    }


metrics = {
    "best_epoch": best_epoch,
    "best_validation_loss": best_val,

    "band_gap": regression_metrics(
        ybg_test, pred_bg
    ),

    "volume": regression_metrics(
        yvol_test, pred_vol
    ),

    "classification_threshold": best_threshold
}


class_mask = np.isfinite(ycls_test)

if class_mask.sum():

    yt = ycls_test[class_mask].astype(int)
    yp = pred_cls[class_mask]
    probabilities = pred_prob[class_mask]

    metrics["direct_indirect"] = {
        "count": int(class_mask.sum()),

        "accuracy": float(
            accuracy_score(yt, yp)
        ),

        "precision": float(
            precision_score(
                yt, yp, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                yt, yp, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                yt, yp, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(yt, probabilities)
        ) if len(np.unique(yt)) == 2 else None,

        "confusion_matrix": confusion_matrix(
            yt, yp
        ).tolist()
    }


# ==================================================
# SAVE RESULTS
# ==================================================

test_predictions = pd.DataFrame({

    "material_id": test_df["material_id"],

    "actual_band_gap": ybg_test,
    "predicted_band_gap": pred_bg,

    "actual_volume": yvol_test,
    "predicted_volume": pred_vol,

    "actual_is_gap_direct": ycls_test,
    "predicted_is_gap_direct": pred_cls,

    "direct_probability": pred_prob
})

test_predictions.to_csv(
    os.path.join(OUT_DIR, "test_predictions.csv"),
    index=False
)


validation_predictions = pd.DataFrame({

    "material_id": valid_df["material_id"],

    "actual_band_gap": ybg_valid,
    "predicted_band_gap": val_bg,

    "actual_volume": yvol_valid,
    "predicted_volume": val_vol,

    "actual_is_gap_direct": ycls_valid,
    "direct_probability": val_prob
})

validation_predictions.to_csv(
    os.path.join(OUT_DIR, "validation_predictions.csv"),
    index=False
)


with open(
    os.path.join(OUT_DIR, "metrics.json"), "w"
) as f:

    json.dump(metrics, f, indent=4)


with open(
    os.path.join(OUT_DIR, "training_history.json"), "w"
) as f:

    json.dump(history, f, indent=4)


joblib.dump({

    "band_gap_imputer": bg_imputer,
    "numerical_imputer": num_imputer,

    "band_gap_feature_scaler": bg_feature_scaler,
    "numerical_feature_scaler": num_feature_scaler,

    "band_gap_target_scaler": bg_scaler,
    "volume_target_scaler": vol_scaler,

    "embedding_columns": embedding_cols,
    "crystal_columns": crystal_cols,

    "classification_threshold": best_threshold

}, os.path.join(OUT_DIR, "preprocessing.joblib"))


print("\n===================================")
print("TASK-SPECIFIC TRAINING COMPLETE")
print("===================================")

print(json.dumps(metrics, indent=4))

print("\nResults saved in:")
print(OUT_DIR)

print("\nSaved files:")
print("- task_specific_model.pth")
print("- preprocessing.joblib")
print("- metrics.json")
print("- training_history.json")
print("- test_predictions.csv")
print("- validation_predictions.csv")