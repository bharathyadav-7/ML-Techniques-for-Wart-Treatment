import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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

def compare_models(file_name, save_name, drop_columns=[]):

    print("\n====================================")
    print(file_name)
    print("====================================")

    df = pd.read_excel(file_name)

    X = df.drop(
        ["Result_of_Treatment"] + drop_columns,
        axis=1
    )

    y = df["Result_of_Treatment"]

    models = {

        "Random Forest": RandomForestClassifier(

            n_estimators=200,

            max_depth=5,

            min_samples_split=2,

            min_samples_leaf=1,

            random_state=42

        ),

        "XGBoost": XGBClassifier(

            random_state=42,

            eval_metric="logloss"

        )

    }

    best_accuracy = 0

    best_model = None

    best_name = ""

    for name, model in models.items():

        scores = cross_validate(

            model,

            X,

            y,

            cv=cv,

            scoring=scoring,

            n_jobs=-1

        )

        accuracy = scores["test_accuracy"].mean()

        precision = scores["test_precision"].mean()

        recall = scores["test_recall"].mean()

        f1 = scores["test_f1"].mean()

        print(f"\n{name}")

        print(f"Accuracy  : {accuracy:.4f}")

        print(f"Precision : {precision:.4f}")

        print(f"Recall    : {recall:.4f}")

        print(f"F1 Score  : {f1:.4f}")

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            best_model = model

            best_name = name

    print("\n--------------------------------")

    print("Best Model :", best_name)

    print("Best Accuracy :", best_accuracy)

    print("--------------------------------")

    best_model.fit(X,y)

    joblib.dump(

        best_model,

        save_name

    )

compare_models(

    "Cryotherapy.xlsx",

    "cryotherapy_best_model.pkl"

)

compare_models(

    "Immunotherapy.xlsx",

    "immunotherapy_best_model.pkl",

    drop_columns=["induration_diameter"]

)