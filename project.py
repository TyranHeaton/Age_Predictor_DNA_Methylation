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
print("Shape of the feature training data and testing data (CpG):")
print(X_train.shape, X_test.shape)
print("Length of the target training data and testing data (age):")
print(len(y_train), len(y_test))
print()

pca = PCA(n_components=50)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
print("Shape of the pca transformed feature training data and testing data (CpG):")
print(X_train_pca.shape, X_test_pca.shape)
print("Check for only finite values for training data:")
print(np.isfinite(X_train_pca).all())
print("Check for only finite values for testing data:")
print(np.isfinite(X_test_pca).all())
print("Amount of variance the PCA components retain:")
print(pca.explained_variance_ratio_.sum())
print()

X_numeric = X.astype(float)
missing_count = X_numeric.isna().sum().sum()
infinite_count = np.isinf(X_numeric.to_numpy()).sum()
print("Missing feature values:", missing_count)
print("Infinite feature values:", infinite_count)
print()

X_train_tensor = torch.tensor(X_train_pca, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
X_test_tensor = torch.tensor(X_test_pca, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
print("X_train_tensor shape:", X_train_tensor.shape)
print("y_train_tensor shape:", y_train_tensor.shape)
print("X_test_tensor shape:", X_test_tensor.shape)
print("y_test_tensor shape:", y_test_tensor.shape)
print()

neural_network = nn.Sequential(
    nn.Linear(50, 8),
    nn.ReLU(),
    nn.Linear(8, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
)

train_targets_mean = y_train_tensor.mean()
train_targets_std = y_train_tensor.std()
scaled_targets = (y_train_tensor - train_targets_mean) / train_targets_std

print("Shape of the training predictions scaled:")
batch = X_train_tensor
train_predictions_scaled = neural_network(batch)
print(train_predictions_scaled.shape)
print()

loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(neural_network.parameters(), lr=0.001)
print("Losses every 10 epochs:")
for epoch in range(100):
    optimizer.zero_grad()
    train_predictions = neural_network(X_train_tensor)
    loss = loss_function(train_predictions, scaled_targets)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(loss.item())
print()

neural_network.eval()

test_predictions_scaled = neural_network(X_test_tensor)
test_predictions_years = (test_predictions_scaled * train_targets_std + train_targets_mean)
test_mae = torch.mean(torch.abs(test_predictions_years - y_test_tensor))
print("Test MAE:", test_mae.item())
print()

train_predictions_years = (train_predictions_scaled * train_targets_std + train_targets_mean)
train_mae = torch.mean(torch.abs(train_predictions_years - y_train_tensor))
print("Train MAE:", train_mae.item())
print()

print("[Predicted age, Actual age]")
print(torch.cat((test_predictions_years, y_test_tensor), dim=1))
print()

print("Baseline MAE:")
baseline_age = y_train_tensor.mean()
baseline_predictions = torch.full_like(y_test_tensor, baseline_age.item())
baseline_mae = torch.mean(torch.abs(baseline_predictions - y_test_tensor))
print(baseline_mae)
print()

mean_actual = y_train_tensor.mean().item()
mean_predicted = train_predictions_years.mean().item()
print("Mean training age, Mean age predicted for training samples")
print(mean_actual, mean_predicted)
print()


