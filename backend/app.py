import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from flask import Flask, request, jsonify, send_from_directory

from transformers import AutoTokenizer, T5EncoderModel

from pymatgen.core import Structure
from pymatgen.analysis.local_env import CrystalNN


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

BACKEND_DIR = BASE_DIR / "backend"
MODEL_DIR = BASE_DIR / "model_experiments" / "task_specific"

MODEL_PATH = MODEL_DIR / "task_specific_model.pth"
PREPROCESSING_PATH = MODEL_DIR / "preprocessing.joblib"

FRONTEND_DIR = BASE_DIR / "LLM-Prop-main" / "frontend"

DEVICE = torch.device("cpu")
torch.set_num_threads(1)

# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================

class TaskSpecificModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Band gap: uses text embeddings + numerical features (528)
        self.band_gap_branch = nn.Sequential(
            nn.Linear(528, 256),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1)
        )

        # Volume: uses only numerical features (16)
        self.volume_branch = nn.Sequential(
            nn.Linear(16, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )

        # Direct/indirect classification: numerical features (16)
        self.classification_branch = nn.Sequential(
            nn.Linear(16, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )

    def forward(self, x_bg, x_num):
        band_gap = self.band_gap_branch(x_bg).squeeze(1)
        volume = self.volume_branch(x_num).squeeze(1)
        classification = self.classification_branch(x_num).squeeze(1)

        return band_gap, volume, classification
# Load preprocessing objects
preprocessing = joblib.load(PREPROCESSING_PATH)

embedding_columns = preprocessing["embedding_columns"]
crystal_columns = preprocessing["crystal_columns"]

if len(embedding_columns) != 512:
    raise ValueError("Expected exactly 512 text embedding features.")

if len(crystal_columns) != 16:
    raise ValueError("Expected exactly 16 numerical crystal features.")

# Create task-specific model
model = TaskSpecificModel()

# Load trained weights
state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

# Load classification threshold
CLASSIFICATION_THRESHOLD = preprocessing["classification_threshold"]

print("Task-specific model loaded successfully!")
print("Classification threshold:", CLASSIFICATION_THRESHOLD)

print("Trained model loaded successfully!")


# ==========================================
# 4. LOAD T5-SMALL ENCODER
# ==========================================

print("Loading T5-small encoder...")

tokenizer = None
text_encoder = None

print("T5-small encoder loaded successfully!")
# ==========================================
# 5. CLEAN TEXT DESCRIPTION
# ==========================================

def clean_description(text):

    if text is None:
        return ""

    text = str(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 6. EXTRACT LOCAL CRYSTAL FEATURES
# ==========================================

def extract_local_features(structure):

    cnn = CrystalNN()

    bond_lengths = []
    coordination_numbers = []

    for i in range(len(structure)):

        neighbors = cnn.get_nn_info(structure, i)

        coordination_numbers.append(len(neighbors))

        for neighbor in neighbors:

            distance = structure[i].distance(
                neighbor["site"]
            )

            if distance > 0:
                bond_lengths.append(distance)

    if not bond_lengths:
        raise ValueError("Unable to calculate bond lengths.")

    if not coordination_numbers:
        raise ValueError("Unable to calculate coordination numbers.")

    return {
        "mean_bond_length": np.mean(bond_lengths),
        "min_bond_length": np.min(bond_lengths),
        "max_bond_length": np.max(bond_lengths),
        "bond_count": len(bond_lengths),

        "mean_coordination_number": np.mean(coordination_numbers),
        "min_coordination_number": np.min(coordination_numbers),
        "max_coordination_number": np.max(coordination_numbers)
    }


# ==========================================
# 7. EXTRACT ALL 16 CRYSTAL FEATURES
# ==========================================

def extract_crystal_features(cif_text):

    if not cif_text or not str(cif_text).strip():
        raise ValueError("Please provide a CIF structure.")

    # Parse CIF
    structure = Structure.from_str(
        str(cif_text),
        fmt="cif"
    )

    if len(structure) == 0:
        raise ValueError("No atoms found in CIF structure.")

    features = {

        "number_of_atoms": len(structure),

        "number_of_elements": len(
            structure.composition.elements
        ),

        "lattice_a": structure.lattice.a,
        "lattice_b": structure.lattice.b,
        "lattice_c": structure.lattice.c,

        "angle_alpha": structure.lattice.alpha,
        "angle_beta": structure.lattice.beta,
        "angle_gamma": structure.lattice.gamma,

        "density": structure.density
    }

    # Extract local features.
    # If CrystalNN fails, the trained imputer handles missing values.

    try:

        local_features = extract_local_features(structure)

        features.update(local_features)

    except Exception as error:

        print("Local feature extraction warning:", error)

        features.update({

            "mean_bond_length": np.nan,
            "min_bond_length": np.nan,
            "max_bond_length": np.nan,
            "bond_count": 0,

            "mean_coordination_number": np.nan,
            "min_coordination_number": np.nan,
            "max_coordination_number": np.nan
        })

    return features


print("Crystal feature extraction functions loaded.")
# ==========================================
# 8. GENERATE T5 TEXT EMBEDDINGS
# ==========================================

def generate_text_embedding(description):

    global tokenizer, text_encoder

    description = clean_description(description)

    if not description:
        raise ValueError("Please provide a material description.")

    # Load T5 only when prediction is requested
    if tokenizer is None or text_encoder is None:

        print("Loading T5-small encoder...")

        tokenizer = AutoTokenizer.from_pretrained("t5-small")

        text_encoder = T5EncoderModel.from_pretrained(
            "t5-small",
            torch_dtype=torch.float16
        )

        text_encoder.to(DEVICE)
        text_encoder.eval()

        print("T5-small encoder loaded successfully!")

    inputs = tokenizer(
        [description],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = text_encoder(**inputs)

        hidden_states = outputs.last_hidden_state

        attention_mask = inputs["attention_mask"].unsqueeze(-1)
        attention_mask = attention_mask.to(hidden_states.dtype)

        pooled = (
            (hidden_states * attention_mask).sum(dim=1)
            / attention_mask.sum(dim=1)
        )

    embedding = pooled.cpu().numpy().flatten()

    if embedding.shape[0] != 512:
        raise ValueError("T5 embedding must contain 512 features.")

    return embedding
print("T5 embedding function loaded.")
# ==========================================
# ==========================================
# 9. PREPARE MODEL INPUT
# ==========================================

def prepare_model_input(description, cif_text):

    # Generate 512 text features
    text_embedding = generate_text_embedding(description)

    # Extract 16 numerical crystal features
    crystal_features = extract_crystal_features(cif_text)

    # Prepare band gap input (512 + 16 = 528)
    band_gap_features = {}

    for i, value in enumerate(text_embedding):
        band_gap_features[f"text_emb_{i}"] = value

    band_gap_features.update(crystal_features)

    band_gap_df = pd.DataFrame(
        [[band_gap_features.get(col, np.nan)
          for col in embedding_columns + crystal_columns]],
        columns=embedding_columns + crystal_columns
    )

    # Prepare numerical-only input (16 features)
    numerical_df = pd.DataFrame(
        [[crystal_features.get(col, np.nan)
          for col in crystal_columns]],
        columns=crystal_columns
    )

    # Apply band gap preprocessing
    band_gap_imputed = preprocessing[
        "band_gap_imputer"
    ].transform(band_gap_df)

    band_gap_scaled = preprocessing[
        "band_gap_feature_scaler"
    ].transform(band_gap_imputed)

    # Apply numerical preprocessing
    numerical_imputed = preprocessing[
        "numerical_imputer"
    ].transform(numerical_df)

    numerical_scaled = preprocessing[
        "numerical_feature_scaler"
    ].transform(numerical_imputed)

    # Convert to PyTorch tensors
    band_gap_tensor = torch.tensor(
        band_gap_scaled,
        dtype=torch.float32,
        device=DEVICE
    )

    numerical_tensor = torch.tensor(
        numerical_scaled,
        dtype=torch.float32,
        device=DEVICE
    )

    return band_gap_tensor, numerical_tensor


print("Task-specific input preparation loaded.")


# ==========================================
# 10. GENERATE FINAL PREDICTIONS
# ==========================================

def predict_properties(description, cif_text):

    # Prepare separate model inputs
    band_gap_input, numerical_input = prepare_model_input(
        description,
        cif_text
    )

    # Run trained model
    with torch.no_grad():

        band_gap_output, volume_output, direct_output = model(
            band_gap_input,
            numerical_input
        )

    # Convert outputs to NumPy
    band_gap_scaled = band_gap_output.cpu().numpy().reshape(-1, 1)
    volume_scaled = volume_output.cpu().numpy().reshape(-1, 1)

    # Convert predictions back to original units
    band_gap = preprocessing[
        "band_gap_target_scaler"
    ].inverse_transform(band_gap_scaled)[0][0]

    volume = preprocessing[
        "volume_target_scaler"
    ].inverse_transform(volume_scaled)[0][0]

    # Classification probability
    direct_probability = torch.sigmoid(direct_output).item()

    # Use threshold selected from validation data
    threshold = CLASSIFICATION_THRESHOLD

    is_direct = direct_probability >= threshold

    results = {
        "band_gap": round(float(band_gap), 4),

        "volume": round(float(volume), 4),

        "band_gap_type": (
            "Direct Band Gap" if is_direct
            else "Indirect Band Gap"
        ),

        "direct_probability": round(
            float(direct_probability), 4
        ),

        "classification_threshold": round(
            float(threshold), 4
        )
    }

    return results


print("Task-specific prediction function loaded.")
# ==========================================
# 11. FLASK APPLICATION
# ==========================================

app = Flask(__name__)


# ==========================================
# 12. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )
# Dashboard page
@app.route("/dashboard")
@app.route("/dashboard.html")
def dashboard():

    return send_from_directory(
        FRONTEND_DIR,
        "dashboard.html"
    )


# Frontend CSS and JavaScript files
@app.route("/assets/<path:filename>")
def frontend_assets(filename):

    return send_from_directory(
        FRONTEND_DIR,
        filename
    )


# ==========================================
# 13. HEALTH CHECK
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "success",
        "message": "LLM-Prop++ backend is running!"
    })


# ==========================================
# 14. PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "error": "Please provide valid JSON input."
            }), 400

        description = data.get("description", "")
        cif_text = data.get("cif", "")

        if not description.strip():
            return jsonify({
                "error": "Material description is required."
            }), 400

        if not cif_text.strip():
            return jsonify({
                "error": "CIF structure is required."
            }), 400

        # Generate predictions
        results = predict_properties(
            description,
            cif_text
        )

        return jsonify({
            "status": "success",
            "predictions": results
        })

    except Exception as error:

        print("Prediction error:", error)

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


# ==========================================
# 15. RUN FLASK SERVER
# ==========================================

if __name__ == "__main__":

    print("\nLLM-Prop++ Backend Starting...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )