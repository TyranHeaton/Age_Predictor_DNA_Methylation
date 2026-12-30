"""Exploratory Data Analysis and Neural Network Implementation on GSE40279 data."""

# Imports
import GEOparse
import gzip
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

# GEOparse.get_GEO asks GEOparse to fetch one GEO sample record
# geo="GSM989827" identifies the record to fetch
# destdir="data/metadata" shows where to save the record file
# how="brief" asks for metadata only
sample = GEOparse.get_GEO(
    geo="GSM989827",
    destdir="data/metadata",
    how="brief"
)
print()

print("Sample title field:")
print(sample.metadata["title"])
print()
print("Sample field names:")
print(sample.metadata.keys()) 
print()
print("Sample values in characteristics_ch1 field:")
print(sample.metadata["characteristics_ch1"])
print()

print("Age in sample characteristics_ch1 field for individual:")
for characteristic in sample.metadata["characteristics_ch1"]:
    if characteristic.startswith("age (y):"):
        age_text = characteristic.split(":")[1].strip()
        age = int(age_text)
        print(age)
print()

with open("data/metadata/GSE40279-query.txt", "r", encoding="utf-8") as metadata_file:
    lines = metadata_file.readlines()

sample_age_pairs = []
current_sample_id = None

for line in lines:
    if line.startswith("!Sample_source_name_ch1 = "):
        current_sample_id = line.split("=", 1)[1].strip()
    elif line.startswith("!Sample_characteristics_ch1 = age (y):"):
        age_text = line.split(":", 1)[1].strip()
        age = int(age_text)
        sample_age_pairs.append((current_sample_id, age))

print("Sample age pairs:")
print(sample_age_pairs)
print()

with gzip.open("GSE40279_average_beta.txt.gz", "rt", encoding="utf-8") as matrix_file:
    header = matrix_file.readline().strip().split("\t")

print("Ages of the individuals in the order of the samples:")
matrix_sample_ids = header[1:]
sample_age_pairs_dict = dict(sample_age_pairs)
age_in_sample_order = [sample_age_pairs_dict[sample] for sample in matrix_sample_ids]
print(age_in_sample_order)
print()

print("GSE40279_average_beta.txt.gz dataset as a pandas dataframe:")
table = pd.read_csv(
    "GSE40279_average_beta.txt.gz",
    sep="\t",
    compression="gzip"
)
print(table)
print()

print("The transpose of the table, along with the shape (number of rows and columns) and number of labels (ages):")
X = table.T
y = age_in_sample_order
X.columns = X.loc["ID_REF"]
X = X.drop(index="ID_REF")
print(X)
print("Input shape:", X.shape)
print("Number of labels:", len(y))
print()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

pca = PCA(n_components=50)
fit_pca = pca.fit_transform(X_fit)
val_pca = pca.transform(X_val)
test_pca = pca.transform(X_test)

X_fit_tensor = torch.as_tensor(fit_pca, dtype=torch.float32)
y_fit_tensor = torch.as_tensor(y_fit, dtype=torch.float32).reshape(-1,1)
X_val_tensor = torch.as_tensor(val_pca, dtype=torch.float32)
X_test_tensor = torch.as_tensor(test_pca, dtype=torch.float32)

age_mean = y_fit_tensor.mean()
age_std = y_fit_tensor.std()
y_fit_scaled = (y_fit_tensor - age_mean) / age_std
print("Scaled target tensor mean and std")
print(y_fit_scaled.mean().item(), y_fit_scaled.std().item())
print()

print("X_fit_tensor shape, y_fit_tensor shape, X_val_tensor shape, X_test_tensor shape")
print(X_fit_tensor.shape, y_fit_tensor.shape, X_val_tensor.shape, X_test_tensor.shape)
print()

neural_network = nn.Sequential(
    nn.Linear(50, 8),
    nn.ReLU(),
    nn.Linear(8, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
)

loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(neural_network.parameters(), lr=0.001)
print("Losses every 10 epochs:")
for epoch in range(100):
    optimizer.zero_grad()
    train_predictions = neural_network(X_fit_tensor)
    loss = loss_function(train_predictions, y_fit_scaled)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(loss.item())
print()

neural_network.eval()

val_predictions_scaled = neural_network(X_val_tensor)
val_predictions_years = (
    val_predictions_scaled * age_std + age_mean
)
val_actual_years = torch.as_tensor(
    y_val, dtype=torch.float32
).reshape(-1, 1)
val_mae = torch.mean(
    torch.abs(val_predictions_years - val_actual_years)
)
print("Validation MAE:")
print(val_mae)
print()

val_baseline_mae = torch.mean(
    torch.abs(val_actual_years - age_mean)
)
print("Validation baseline MAE:")
print(val_baseline_mae)
print()


