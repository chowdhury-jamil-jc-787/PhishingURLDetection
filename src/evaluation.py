
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_models(models, X_test, y_test, training_times):

    results = []

    plt.style.use("default")

    fig, ax = plt.subplots(figsize=(10, 8))

    for name, model in models.items():

        print("\nEvaluating:", name)

        predictions = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = model.decision_function(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        auc = roc_auc_score(y_test, scores)

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": auc,
            "True Negative": tn,
            "False Positive": fp,
            "False Negative": fn,
            "True Positive": tp,
            "Training Time (s)": training_times.get(
                name, 0
            )
        })

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {auc:.4f}")

        filename = name.lower().replace(" ", "_")

        # Save detailed classification report

        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "Legitimate",
                "Phishing"
            ],
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).transpose().to_csv(
            METRICS_DIR / f"{filename}_report.csv"
        )

        # Generate confusion matrix

        cm_fig, cm_ax = plt.subplots(
            figsize=(7, 6)
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[
                "Legitimate",
                "Phishing"
            ],
            yticklabels=[
                "Legitimate",
                "Phishing"
            ],
            ax=cm_ax
        )

        cm_ax.set_title(
            f"Confusion Matrix - {name}"
        )

        cm_ax.set_xlabel("Predicted Label")
        cm_ax.set_ylabel("Actual Label")

        cm_fig.tight_layout()

        cm_fig.savefig(
            FIGURES_DIR / f"{filename}_confusion_matrix.png",
            dpi=300
        )

        plt.close(cm_fig)

        # Add ROC curve

        fpr, tpr, _ = roc_curve(
            y_test, scores
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC = {auc:.4f})"
        )

    # Final ROC comparison

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    ax.set_title("ROC Curve - Model Comparison")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "roc_curve_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # Save model comparison results

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        METRICS_DIR / "model_comparison.csv",
        index=False
    )

    # Generate performance comparison chart

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]

    chart_data = results_df.set_index("Model")[
        metric_columns
    ]

    ax = chart_data.plot(
        kind="bar",
        figsize=(14, 8),
        width=0.8,
        colormap="viridis"
    )

    ax.set_title(
        "Machine Learning Model Performance Comparison"
    )

    ax.set_ylabel("Performance Score")
    ax.set_xlabel("Machine Learning Models")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=25, ha="right")
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "model_performance_comparison.png",
        dpi=300
    )

    plt.close()

    # Accuracy comparison chart

    fig, ax = plt.subplots(figsize=(11, 6))

    accuracy_values = results_df["Accuracy"] * 100

    bars = ax.barh(
        results_df["Model"],
        accuracy_values,
        color="#2563eb"
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison")
    ax.invert_yaxis()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "accuracy_comparison.png",
        dpi=300
    )

    plt.close(fig)

    print("\n" + "=" * 80)
    print("FINAL MODEL COMPARISON")
    print("=" * 80)

    print(
        results_df[
            ["Model"] + metric_columns
        ].round(4).to_string(index=False)
    )

    print("\nBest model by test F1 Score:")
    print(results_df.iloc[0]["Model"])

    print("\nEvaluation completed successfully!")
    print("Metrics saved:", METRICS_DIR)
    print("Figures saved:", FIGURES_DIR)

    return results_df
