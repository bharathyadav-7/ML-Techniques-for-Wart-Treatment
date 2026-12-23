import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

def analyze_dataset(file_name, model_name, drop_columns=[]):

    print("\n=================================================")
    print(file_name)
    print("=================================================")

    df = pd.read_excel(file_name)

    X = df.drop(
        ["Result_of_Treatment"] + drop_columns,
        axis=1
    )

    y = df["Result_of_Treatment"]

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42
    )

    rfe = RFE(
        estimator=rf,
        n_features_to_select=1
    )

    rfe.fit(X, y)

    ranking = pd.DataFrame({
        "Feature": X.columns,
        "Rank": rfe.ranking_
    }).sort_values("Rank")

    print("\nFeature Ranking\n")
    print(ranking)

    ordered_features = ranking["Feature"].tolist()

    best_accuracy = 0
    best_f1 = 0
    best_features = None
    best_model = None

    print("\n=================================================")
    print("Feature Subset Performance")
    print("=================================================")

    for i in range(1, len(ordered_features)+1):

        selected_features = ordered_features[:i]

        scores = cross_validate(

            rf,

            X[selected_features],

            y,

            cv=cv,

            scoring=scoring,

            n_jobs=-1

        )

        accuracy = scores["test_accuracy"].mean()
        precision = scores["test_precision"].mean()
        recall = scores["test_recall"].mean()
        f1 = scores["test_f1"].mean()

        print("\n--------------------------------------")
        print(f"Top {i} Features")
        print(selected_features)
        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

        if (
            accuracy > best_accuracy or
            (
                abs(accuracy-best_accuracy) < 1e-6 and
                f1 > best_f1
            )
        ):

            best_accuracy = accuracy
            best_f1 = f1
            best_features = selected_features

    print("\n=================================================")
    print("BEST FEATURE SUBSET")
    print("=================================================")

    print(best_features)
    print(f"Accuracy : {best_accuracy:.4f}")
    print(f"F1 Score : {best_f1:.4f}")

    final_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42
    )

    final_model.fit(
        X[best_features],
        y
    )

    joblib.dump(
        {
            "model": final_model,
            "features": best_features
        },
        model_name
    )

    print("\nModel Saved Successfully")

analyze_dataset(
    "Cryotherapy.xlsx",
    "cryotherapy_best_model.pkl"
)

analyze_dataset(
    "Immunotherapy.xlsx",
    "immunotherapy_best_model.pkl",
    drop_columns=["induration_diameter"]
)