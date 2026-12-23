import pandas as pd
import joblib

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from sklearn.ensemble import RandomForestClassifier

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

def train(file_name, save_name, drop_columns=[]):

    print("\n======================================")
    print(file_name)
    print("======================================")

    df = pd.read_excel(file_name)

    X = df.drop(
        ["Result_of_Treatment"] + drop_columns,
        axis=1
    )

    y = df["Result_of_Treatment"]

    print("\nOriginal Class Distribution")
    print(y.value_counts())

    pipeline = Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("rf", RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42
        ))
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    print("\nAverage Performance (10-Fold CV)")
    print(f"Accuracy  : {scores['test_accuracy'].mean():.4f}")
    print(f"Precision : {scores['test_precision'].mean():.4f}")
    print(f"Recall    : {scores['test_recall'].mean():.4f}")
    print(f"F1 Score  : {scores['test_f1'].mean():.4f}")

    pipeline.fit(X, y)

    joblib.dump(pipeline, save_name)

    print("\nModel Saved Successfully")


train(
    "Cryotherapy.xlsx",
    "cryotherapy_smote_model.pkl"
)

train(
    "Immunotherapy.xlsx",
    "immunotherapy_smote_model.pkl",
    drop_columns=["induration_diameter"]
)