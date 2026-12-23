import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import StackingClassifier

from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy":"accuracy",
    "precision":"precision",
    "recall":"recall",
    "f1":"f1"
}

def train(file_name,save_name,drop_columns=[]):

    print("\n======================================")
    print(file_name)
    print("======================================")

    df = pd.read_excel(file_name)

    X = df.drop(
        ["Result_of_Treatment"]+drop_columns,
        axis=1
    )

    y = df["Result_of_Treatment"]

    base_models = [

        (
            "rf",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                random_state=42
            )
        ),

        (
            "xgb",
            XGBClassifier(
                eval_metric="logloss",
                random_state=42
            )
        ),

        (
            "lr",
            LogisticRegression(
                max_iter=1000
            )
        )

    ]

    model = StackingClassifier(

        estimators=base_models,

        final_estimator=LogisticRegression(),

        cv=5,

        n_jobs=-1

    )

    scores = cross_validate(

        model,

        X,

        y,

        cv=cv,

        scoring=scoring,

        n_jobs=-1

    )

    print("Accuracy :",scores["test_accuracy"].mean())

    print("Precision :",scores["test_precision"].mean())

    print("Recall :",scores["test_recall"].mean())

    print("F1 Score :",scores["test_f1"].mean())

    model.fit(X,y)

    joblib.dump(model,save_name)

train(
    "Cryotherapy.xlsx",
    "cryotherapy_stacking.pkl"
)

train(
    "Immunotherapy.xlsx",
    "immunotherapy_stacking.pkl",
    drop_columns=["induration_diameter"]
)