from sklearn.ensemble import VotingClassifier


def build_ensemble(models):

    ensemble = VotingClassifier(
        estimators=[
            ("lr", models["Logistic Regression"]),
            ("rf", models["Random Forest"]),
            ("gb", models["Gradient Boosting"])
        ],
        voting="soft",
        weights=[1, 1, 1],
        n_jobs=1
    )

    return ensemble
