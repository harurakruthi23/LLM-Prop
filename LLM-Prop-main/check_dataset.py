import pandas as pd
from pathlib import Path

# Get the folder where this Python file is located
project_path = Path(__file__).resolve().parent

# Dataset folder
data_path = project_path / "data" / "samples"

# Load datasets
train = pd.read_csv(data_path / "textedge_prop_mp22_train.csv")
valid = pd.read_csv(data_path / "textedge_prop_mp22_valid.csv")
test = pd.read_csv(data_path / "textedge_prop_mp22_test.csv")

# Display sample counts
print("Training samples:", len(train))
print("Validation samples:", len(valid))
print("Testing samples:", len(test))

print("\nColumn names:")
print(train.columns.tolist())

print("\nFirst material:")
print(train.iloc[0])