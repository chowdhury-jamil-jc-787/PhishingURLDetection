
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.prediction import (
    load_model,
    predict_url
)

from src.explainability import (
    load_background,
    explain_prediction
)


BASE_DIR = Path(__file__).resolve().parent

FIGURES_DIR = BASE_DIR / "results" / "figures"
METRICS_DIR = BASE_DIR / "results" / "metrics"


st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide"
)


st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 15px;
    padding: 18px;
}

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 10px;
    min-height: 45px;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():

    return load_model()


@st.cache_data
def get_background(columns):

    return load_background(list(columns))


@st.cache_data
def get_metrics():

    return pd.read_csv(
        METRICS_DIR / "model_comparison.csv"
    )


@st.cache_data
def get_split_info():

    with open(
        METRICS_DIR / "dataset_split.json"
    ) as file:

        return json.load(file)


def show_image(filename):

    path = FIGURES_DIR / filename

    if path.exists():
        st.image(str(path))
    else:
        st.info(
            f"Figure not generated: {filename}"
        )


try:

    bundle = get_model()
    metrics = get_metrics()
    split = get_split_info()

except FileNotFoundError as error:

    st.error(str(error))

    st.code(
        "python -m src.train_models"
    )

    st.stop()


ensemble_metrics = metrics.loc[
    metrics["Model"] == "Voting Ensemble"
].iloc[0]


# Sidebar

with st.sidebar:

    st.title("🛡️ PhishGuard AI")

    st.caption(
        "Machine Learning & Cybersecurity"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "URL Detection",
            "Model Performance",
            "Explainable AI",
            "About Project"
        ]
    )

    st.divider()

    st.success("ML models loaded")

    st.caption(
        "Python • Scikit-learn • SHAP"
    )


# URL Detection

if page == "URL Detection":

    st.title("🛡️ Phishing URL Detection")

    st.caption(
        "An Explainable Machine Learning Framework "
        "Using Ensemble Classification"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Ensemble Accuracy",
        f"{ensemble_metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "Training Records",
        f"{split['training_records']:,}"
    )

    c3.metric(
        "ML Features",
        len(bundle["feature_columns"])
    )

    c4.metric(
        "ML Classifiers",
        len(metrics)
    )

    st.divider()

    st.subheader("Analyze a website URL")

    with st.form("url_detection"):

        url = st.text_input(
            "Website URL",
            placeholder="https://example.com",
            max_chars=4096
        )

        submitted = st.form_submit_button(
            "Analyze URL",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:

            with st.spinner(
                "Analyzing URL..."
            ):

                result = predict_url(
                    url,
                    bundle
                )

            st.divider()

            st.subheader("Prediction Result")

            if result["prediction"] == 1:

                st.error(
                    "⚠️ PHISHING — "
                    "Potentially suspicious URL"
                )

            else:

                st.success(
                    "✅ LEGITIMATE — "
                    "Classified as non-phishing"
                )

            c1, c2 = st.columns(2)

            c1.metric(
                "Legitimate Score",
                f"{result['legitimate_probability']:.2%}"
            )

            c2.metric(
                "Phishing Score",
                f"{result['phishing_probability']:.2%}"
            )

            st.progress(
                result["phishing_probability"],
                text="Model phishing score"
            )

            st.caption(
                "Model scores are not verified "
                "real-world probabilities of safety."
            )

            st.subheader(
                "Why did the model make this prediction?"
            )

            with st.spinner(
                "Generating SHAP explanation..."
            ):

                background = get_background(
                    tuple(bundle["feature_columns"])
                )

                explanation = explain_prediction(
                    bundle,
                    background,
                    result["features"]
                )

            shap.plots.waterfall(
                explanation[0],
                max_display=12,
                show=False
            )

            fig = plt.gcf()

            st.pyplot(
                fig,
                clear_figure=True
            )

            plt.close(fig)

            st.caption(
                "Positive SHAP values increase the "
                "model's phishing score. Negative values "
                "decrease it relative to the baseline."
            )

            contributions = pd.DataFrame({
                "Feature": bundle["feature_columns"],
                "Value": (
                    result["features"]
                    .iloc[0]
                    .to_numpy()
                ),
                "SHAP Contribution": (
                    explanation.values[0]
                )
            })

            contributions["Importance"] = (
                contributions["SHAP Contribution"]
                .abs()
            )

            contributions = contributions.sort_values(
                "Importance",
                ascending=False
            ).drop(columns=["Importance"])

            st.subheader("Feature Contributions")

            st.dataframe(
                contributions.round(6),
                hide_index=True,
                use_container_width=True
            )

            with st.expander(
                "View extracted URL features"
            ):

                st.dataframe(
                    result["features"].T.rename(
                        columns={0: "Value"}
                    )
                )

        except ValueError as error:

            st.warning(str(error))

        except Exception as error:

            st.error(
                f"Analysis could not complete: {error}"
            )

    st.info(
        "This research prototype analyzes URL text only. "
        "A legitimate prediction does not guarantee "
        "that a website is safe."
    )


# Model Performance

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Experimental evaluation on held-out domains"
    )

    best_model = metrics.sort_values(
        "F1 Score",
        ascending=False
    ).iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Best Model by Test F1",
        best_model["Model"]
    )

    c2.metric(
        "Ensemble F1 Score",
        f"{ensemble_metrics['F1 Score']:.2%}"
    )

    c3.metric(
        "Ensemble ROC-AUC",
        f"{ensemble_metrics['ROC AUC']:.4f}"
    )

    st.subheader("Model Comparison")

    display = metrics.copy()

    percentage_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]

    for column in percentage_columns:

        display[column] = display[column].map(
            lambda value: f"{value:.2%}"
        )

    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Model Results",
        data=metrics.to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv"
    )

    st.divider()

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Accuracy Comparison")
        show_image("accuracy_comparison.png")

    with c2:

        st.subheader("ROC-AUC Curves")
        show_image("roc_curve_comparison.png")

    st.subheader("Overall Model Comparison")

    show_image(
        "model_performance_comparison.png"
    )

    st.subheader("Confusion Matrix")

    selected = st.selectbox(
        "Select a model",
        metrics["Model"].tolist()
    )

    filename = selected.lower().replace(
        " ",
        "_"
    )

    show_image(
        f"{filename}_confusion_matrix.png"
    )


# Explainable AI

elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.caption(
        "Understanding the Voting Ensemble with SHAP"
    )

    st.subheader("Global Feature Importance")

    show_image(
        "shap_feature_importance.png"
    )

    importance_file = (
        METRICS_DIR / "shap_feature_importance.csv"
    )

    if importance_file.exists():

        importance = pd.read_csv(
            importance_file
        )

        st.dataframe(
            importance,
            hide_index=True,
            use_container_width=True
        )

    st.subheader("SHAP Beeswarm Plot")

    show_image("shap_beeswarm.png")

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Phishing Explanation")

        show_image(
            "shap_phishing_waterfall.png"
        )

    with c2:

        st.subheader("Legitimate Explanation")

        show_image(
            "shap_legitimate_waterfall.png"
        )

    st.info(
        "Global explanations summarize a sample "
        "of held-out test records. They are not "
        "causal explanations."
    )


# About Project

elif page == "About Project":

    st.title("About the Research Project")

    st.subheader(
        "An Explainable Machine Learning Framework "
        "for Phishing URL Detection Using "
        "Ensemble Classification"
    )

    st.write(
        "This research investigates machine learning "
        "classification techniques for phishing URL "
        "detection and uses SHAP to explain the "
        "predictions of a soft-voting ensemble."
    )

    st.subheader("Dataset Information")

    st.table(pd.DataFrame({
        "Description": [
            "Total records",
            "Training records",
            "Testing records",
            "Numerical features",
            "Training/testing domain overlap"
        ],
        "Value": [
            str(split["total_records"]),
            str(split["training_records"]),
            str(split["testing_records"]),
            str(len(bundle["feature_columns"])),
            str(split["domain_overlap"])
        ]
    }))

    st.subheader("Machine Learning Algorithms")

    for name in metrics["Model"]:

        st.write("•", name)

    st.subheader("System Architecture")

    st.code(
        "URL Input\n"
        "    ↓\n"
        "Feature Extraction\n"
        "    ↓\n"
        "Machine Learning Models\n"
        "    ↓\n"
        "Voting Ensemble\n"
        "    ↓\n"
        "SHAP Explanation\n"
        "    ↓\n"
        "Final Prediction",
        language=None
    )

    st.subheader("Research Dataset")

    st.markdown(
        "[UCI PhiUSIIL Phishing URL Dataset]"
        "(https://archive.ics.uci.edu/dataset/967/"
        "phiusil-phishing-url-dataset)"
    )

    st.caption(
        "Research prototype. Predictions are not "
        "a replacement for security verification."
    )


st.divider()

st.caption(
    "PhishGuard AI | Explainable Machine Learning "
    "Research Project"
)
