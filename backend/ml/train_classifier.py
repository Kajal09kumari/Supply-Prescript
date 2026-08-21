import sys
from pathlib import Path

# Ensure project root is in sys.path for direct script execution
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from backend.ml.preprocess import build_preprocessor, extract_features_and_targets


def train_classifier(
    data_path: str = "data/supply_chain_data.csv",
    model_dir: str = "backend/ml/model",
    random_seed: int = 42
):
    """
    Train and evaluate the XGBoost classification model, saving artifacts.
    """
    # 1. Load Data
    data_file = Path(data_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Dataset not found at {data_file.resolve()}. Run generate_data.py first.")

    df = pd.read_csv(data_file)
    X, y_class, _ = extract_features_and_targets(df)

    if y_class is None:
        raise ValueError("Target column 'disrupted' not found in dataset.")

    # 2. Train / Test Split with Stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_class,
        test_size=0.20,
        random_state=random_seed,
        stratify=y_class
    )

    # 3. Fit Preprocessing Pipeline on Training Data Only
    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # 4. Train XGBoost Classifier
    model = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_seed,
        eval_metric="logloss"
    )
    model.fit(X_train_transformed, y_train)

    # 5. Model Evaluation
    y_pred = model.predict(X_test_transformed)
    y_prob = model.predict_proba(X_test_transformed)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    # 6. Print Report
    print("\n===== SUPPLYPRESCRIPT CLASSIFICATION MODEL =====\n")
    print(f"Accuracy : {acc:.2f}")
    print(f"Precision: {prec:.2f}")
    print(f"Recall   : {rec:.2f}")
    print(f"F1 Score : {f1:.2f}")
    print(f"ROC-AUC  : {roc_auc:.2f}")
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0, 0]:<4} FP: {cm[0, 1]:<4}")
    print(f"  FN: {cm[1, 0]:<4} TP: {cm[1, 1]:<4}")

    # 7. Save Artifacts
    save_path = Path(model_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    classifier_path = save_path / "classifier.joblib"
    preprocessor_path = save_path / "preprocessor.joblib"

    joblib.dump(model, classifier_path)
    joblib.dump(preprocessor, preprocessor_path)
    print(f"\nSaved classifier to: {classifier_path.resolve()}")
    print(f"Saved preprocessor to: {preprocessor_path.resolve()}")

    # 8. Save Confusion Matrix Plot
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title("SupplyPrescript Confusion Matrix")
        fig.colorbar(im)
        classes = ["Not Disrupted (0)", "Disrupted (1)"]
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, rotation=15)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black"
                )

        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.tight_layout()
        cm_path = save_path / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=150)
        plt.close()
        print(f"Saved confusion matrix plot to: {cm_path.resolve()}")
    except Exception as e:
        print(f"Note: Could not save confusion matrix plot ({e})")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist()
    }


if __name__ == "__main__":
    train_classifier()
