
# ============================================================
# EXERCISE 4: ZERO-DAY ATTACK DETECTION
# Dataset: UNSW-NB15
# Model: Isolation Forest
# ============================================================


# ------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import time

from load_datasets import load_unsw

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ------------------------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------------------------

print("\nLoading UNSW-NB15 Dataset...")

df = load_unsw()

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print(df.head())


# ------------------------------------------------------------
# STEP 3: DATA CLEANING
# ------------------------------------------------------------

print("\nCleaning Dataset...")

df.columns = df.columns.str.strip().str.lower()

# Replace infinite values
df = df.replace([np.inf, -np.inf], np.nan)

# Clean attack categories
df["attack_cat"] = (
    df["attack_cat"]
    .fillna("Normal")
    .astype(str)
    .str.strip()
)

# Correct category names
df["attack_cat"] = df["attack_cat"].replace({
    "Backdoors": "Backdoor"
})

# Remove duplicate rows
df = df.drop_duplicates()

print("Cleaning completed!")

print("\nAttack categories:")
print(df["attack_cat"].value_counts())


# ------------------------------------------------------------
# STEP 4: SELECT ZERO-DAY ATTACK
# ------------------------------------------------------------

ZERO_DAY = "Worms"

print("\nSelected Zero-Day Attack:", ZERO_DAY)


# ------------------------------------------------------------
# STEP 5: PREPARE FEATURES AND LABELS
# ------------------------------------------------------------

# Save labels before removing label columns
y = df["attack_cat"].copy()

# Columns to remove
drop_cols = [
    "id",
    "srcip",
    "dstip",
    "sport",
    "dsport",
    "stime",
    "ltime",
    "stcpb",
    "dtcpb",
    "tcprtt",
    "label",
    "attack_cat"
]

# Keep useful features only
X = df.drop(
    columns=[c for c in drop_cols if c in df.columns]
)

print("\nFeatures shape:", X.shape)
print("Labels shape:", y.shape)


# ------------------------------------------------------------
# STEP 6: SPLIT DATASET (70% TRAIN / 30% TEST)
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ------------------------------------------------------------
# STEP 7: KEEP NORMAL TRAFFIC ONLY
# ------------------------------------------------------------

X_train_normal = X_train[
    y_train == "Normal"
].copy()

print("\nNormal training samples:", len(X_train_normal))


# ------------------------------------------------------------
# STEP 8: CREATE VALIDATION SET
# ------------------------------------------------------------

X_fit, X_val = train_test_split(
    X_train_normal,
    test_size=0.20,
    random_state=42
)

print("\nFit samples:", X_fit.shape)
print("Validation samples:", X_val.shape)


 
# ------------------------------------------------------------
# STEP 9: PREPROCESSING
# ------------------------------------------------------------

# Identify categorical columns
categorical_cols = X_fit.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

# Identify numerical columns
numerical_cols = [
    c for c in X_fit.columns
    if c not in categorical_cols
]

print("\nNumerical columns:", numerical_cols)
print("\nCategorical columns:", categorical_cols)

# Convert all categorical values to strings
# This avoids mixed integer and string values

for col in categorical_cols:

    X_fit[col] = (
        X_fit[col]
        .fillna("MISSING")
        .astype(str)
    )

    X_val[col] = (
        X_val[col]
        .fillna("MISSING")
        .astype(str)
    )

    X_test[col] = (
        X_test[col]
        .fillna("MISSING")
        .astype(str)
    )


# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])


# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
], sparse_threshold=1.0)


# Fit on training data only
X_fit_processed = preprocessor.fit_transform(X_fit)


# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)

X_test_processed = preprocessor.transform(X_test)


print("\nPreprocessing completed!")

print("Fit:", X_fit_processed.shape)

print("Validation:", X_val_processed.shape)

print("Test:", X_test_processed.shape)

# ------------------------------------------------------------
# STEP 10: TRAIN ISOLATION FOREST
# ------------------------------------------------------------

print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    max_samples=256,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

start = time.time()

model.fit(X_fit_processed)

end = time.time()

training_time = end - start

print("\nTraining completed!")
print("Training time:", training_time, "seconds")


# ------------------------------------------------------------
# STEP 11: CALCULATE ANOMALY SCORES
# ------------------------------------------------------------

# Higher score = more anomalous
val_scores = -model.score_samples(
    X_val_processed
)

test_scores = -model.score_samples(
    X_test_processed
)

print("\nAnomaly scores calculated!")


# ------------------------------------------------------------
# STEP 12: CHOOSE THRESHOLDS (1% AND 5% FPR)
# ------------------------------------------------------------

threshold_1 = np.percentile(
    val_scores, 99
)

threshold_5 = np.percentile(
    val_scores, 95
)

print("\nThreshold at 1% FPR:", threshold_1)

print("Threshold at 5% FPR:", threshold_5)


# ------------------------------------------------------------
# STEP 13: DETECT ANOMALIES
# ------------------------------------------------------------

pred_1 = (
    test_scores > threshold_1
).astype(int)

pred_5 = (
    test_scores > threshold_5
).astype(int)

print("\nPredictions completed!")

print("0 = Normal")
print("1 = Anomaly")


# ------------------------------------------------------------
# STEP 14: EVALUATION
# ------------------------------------------------------------

# Identify test samples
normal_mask = (y_test == "Normal")

worms_mask = (y_test == ZERO_DAY)

known_mask = (
    (y_test != "Normal") &
    (y_test != ZERO_DAY)
)

# False Positive Rate
fpr_1 = pred_1[normal_mask].mean()

fpr_5 = pred_5[normal_mask].mean()

# Worms detection rate
detection_1 = pred_1[worms_mask].mean()

detection_5 = pred_5[worms_mask].mean()

# Known attack detection rate
known_detection = pred_5[known_mask].mean()

print("\n========== RESULTS ==========")

print("\nAt 1% FPR:")
print("FPR:", fpr_1)
print("Worms Detection Rate:", detection_1)

print("\nAt 5% FPR:")
print("FPR:", fpr_5)
print("Worms Detection Rate:", detection_5)

print("\nKnown Attack Detection Rate:", known_detection)


# ------------------------------------------------------------
# STEP 15: ROC-AUC AND PR-AUC
# ------------------------------------------------------------

# Compare only Normal and Worms
mask = normal_mask | worms_mask

y_binary = (
    y_test[mask] == ZERO_DAY
).astype(int)

scores_binary = test_scores[mask]

auc = roc_auc_score(
    y_binary,
    scores_binary
)

pr_auc = average_precision_score(
    y_binary,
    scores_binary
)

print("\nROC-AUC:", auc)

print("PR-AUC:", pr_auc)


# ------------------------------------------------------------
# STEP 16: CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(
    y_binary,
    pred_5[mask],
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)


# ------------------------------------------------------------
# STEP 17: FINAL SUMMARY
# ------------------------------------------------------------

print("\n===================================")
print("       EXERCISE 4 SUMMARY")
print("===================================")

print("Dataset: UNSW-NB15")

print("Zero-Day Attack:", ZERO_DAY)

print("Detector: Isolation Forest")

print("Training time:", training_time)

print("Detection Rate @ 5% FPR:", detection_5)

print("False Positive Rate:", fpr_5)

print("ROC-AUC:", auc)

print("PR-AUC:", pr_auc)

print("\nExercise 4 completed successfully!")
