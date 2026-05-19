"""
Early Semester Performance Predictor — CLI companion to the notebook.

Dataset: https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset
Place CSV in ./data/ (see DATA_CANDIDATES).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
PASS_THRESHOLD = 60.0

DATA_CANDIDATES = [
    Path("data/Students Performance Dataset.csv"),
    Path("data/Students_Grading_Dataset_Biased.csv"),
    Path("Students Performance Dataset.csv"),
    Path("Students_Grading_Dataset_Biased.csv"),
]


def find_data_path() -> Path:
    for p in DATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Place 'Students Performance Dataset.csv' from Kaggle in ./data/ or next to this script."
    )


def main() -> None:
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)

    data_path = find_data_path()
    print("Data file:", data_path.resolve())

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    if "Final_Score" not in df.columns:
        raise KeyError("Expected column 'Final_Score' in the CSV.")

    y = (df["Final_Score"] >= PASS_THRESHOLD).astype(int)
    id_like = {"Student_ID", "First_Name", "Last_Name", "Email"}
    leakage = {"Final_Score", "Total_Score", "Grade"}
    drop_cols = [c for c in id_like.union(leakage) if c in df.columns]
    X = df.drop(columns=drop_cols)

    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    def make_preprocessor() -> ColumnTransformer:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
                ),
            ]
        )
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipe, num_cols),
                ("cat", categorical_pipe, cat_cols),
            ]
        )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11, weights="distance"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    rows = []
    for name, clf in models.items():
        pipe = Pipeline(steps=[("prep", make_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "_pipe": pipe,
                "_y_pred": y_pred,
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    print("\nTest metrics (sorted by F1):")
    print(metrics_df.drop(columns=["_pipe", "_y_pred"]).to_string(index=False))

    best = max(rows, key=lambda r: r["f1"])
    print(f"\nBest by F1: {best['model']}")
    print(classification_report(y_test, best["_y_pred"], target_names=["fail (0)", "pass (1)"]))

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        best["_y_pred"],
        display_labels=["fail", "pass"],
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )
    ax.set_title(f"Confusion matrix — {best['model']}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # Unsupervised: K-Means + PCA on full X (exploratory)
    X_proc = make_preprocessor().fit_transform(X)
    k_range = range(2, 9)
    sil = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init="auto")
        lab = km.fit_predict(X_proc)
        sil.append(silhouette_score(X_proc, lab))
    best_k = int(list(k_range)[int(np.argmax(sil))])
    km_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init="auto")
    clusters = km_final.fit_predict(X_proc)
    Z = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_proc)

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=clusters, cmap="tab10", s=15, alpha=0.85)
    ax.set_title(f"PCA of preprocessed features (K-Means k={best_k})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax, label="cluster")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_kmeans.png", dpi=150)
    plt.close(fig)

    pass_by_cluster = (
        pd.DataFrame({"cluster": clusters, "pass": y})
        .groupby("cluster")["pass"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "pass_rate"})
    )
    print("\nPass rate by K-Means cluster:")
    print(pass_by_cluster.to_string())
    print("\nSaved:", out_dir / "confusion_matrix_best.png", out_dir / "pca_kmeans.png")


if __name__ == "__main__":
    main()
