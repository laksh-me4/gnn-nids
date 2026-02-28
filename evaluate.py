import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              classification_report, confusion_matrix)
os.makedirs("outputs", exist_ok=True)

def evaluate_model(model, A_norm, x, y, test_mask):
    # Run prediction on all nodes
    probs, _ = model.forward(A_norm, x, training=False)
    preds    = probs.argmax(axis=1)

    # Extract only test nodes
    y_true = y[test_mask]
    y_pred = preds[test_mask]

    # Compute metrics
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("=" * 45)
    print("       EVALUATION RESULTS")
    print("=" * 45)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print("=" * 45)

    print(classification_report(y_true, y_pred,
          labels=[0, 1],
          target_names=["BENIGN", "Attack"],
          zero_division=0))

    # Confusion matrix plot
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["BENIGN", "Attack"],
                yticklabels=["BENIGN", "Attack"], ax=ax)
    ax.set_title("Confusion Matrix — GNN NIDS",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()
    print("Confusion matrix saved → outputs/confusion_matrix.png")

    return {"accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1}