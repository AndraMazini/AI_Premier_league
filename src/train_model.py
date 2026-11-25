
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "dataset" / "processed" / "epl_features.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 60)
print("       FOOT PREDICT AI - MODEL TRAINING")
print("=" * 60)

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

data = pd.read_csv(INPUT_FILE)

print("\nDataset berhasil dibaca!")
print("Total data:", len(data))

# Memastikan target tersedia
if "FTR" not in data.columns:
    raise ValueError("Kolom target FTR tidak ditemukan!")

# Menghapus data yang tidak memiliki target
data = data.dropna(subset=["FTR"]).copy()

# Memastikan hanya tiga kelas hasil pertandingan
data = data[data["FTR"].isin(["H", "D", "A"])].copy()

# ==========================================
# 3. MENENTUKAN FITUR DAN TARGET
# ==========================================

target = "FTR"

# Kolom identitas tim digunakan sebagai kategori
categorical_features = ["HomeTeam", "AwayTeam"]

# Fitur numerik selain kolom target dan identitas
numeric_features = [
    col for col in data.select_dtypes(include=np.number).columns
]

feature_columns = categorical_features + numeric_features

X = data[feature_columns]
y = data[target]

print("\nJumlah fitur:", len(feature_columns))
print("Fitur kategorikal:", categorical_features)
print("Jumlah fitur numerik:", len(numeric_features))

# ==========================================
# 4. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================

# Data sudah diurutkan berdasarkan tanggal.
# 80% data awal untuk training, 20% terakhir untuk testing.

split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nPembagian dataset:")
print("Training:", len(X_train))
print("Testing :", len(X_test))

print("\nDistribusi target training:")
print(y_train.value_counts())

print("\nDistribusi target testing:")
print(y_test.value_counts())

# ==========================================
# 5. PREPROCESSING FITUR
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            StandardScaler(),
            numeric_features
        )
    ]
)

# ==========================================
# 6. MENENTUKAN ALGORITMA
# ==========================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    )
}

# ==========================================
# 7. TRAINING DAN EVALUASI
# ==========================================

results = []
trained_models = {}

for name, algorithm in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", algorithm)
        ]
    )

    # Training
    pipeline.fit(X_train, y_train)

    # Prediksi
    predictions = pipeline.predict(X_test)

    # Evaluasi
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\nAccuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-Score :", round(f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=["H", "D", "A"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=["H", "D", "A"]
        )
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    trained_models[name] = pipeline

# ==========================================
# 8. MEMBANDINGKAN MODEL
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-Score",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 60)
print("PERBANDINGAN HASIL MODEL")
print("=" * 60)

print(results_df.to_string(index=False))

# ==========================================
# 9. MENYIMPAN MODEL TERBAIK
# ==========================================

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

model_path = MODEL_DIR / "best_model.pkl"

joblib.dump(best_model, model_path)

results_path = MODEL_DIR / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 60)
print("MODEL TERBAIK")
print("=" * 60)

print("Algoritma:", best_model_name)
print("Accuracy :", round(results_df.iloc[0]["Accuracy"], 4))
print("F1-Score :", round(results_df.iloc[0]["F1-Score"], 4))

print("\nModel disimpan di:", model_path)
print("Hasil evaluasi disimpan di:", results_path)

print("\nMODEL TRAINING SELESAI!")
print("=" * 60)
