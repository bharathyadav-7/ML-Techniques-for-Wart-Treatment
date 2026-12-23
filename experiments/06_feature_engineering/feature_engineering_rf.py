import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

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

def feature_engineering(df):

    df["Wart_Density"] = df["Area"] / (df["Number_of_Warts"] + 1)

    df["Duration_per_Wart"] = df["Time"] / (df["Number_of_Warts"] + 1)

    df["Age_Time"] = df["age"] * df["Time"]

    df["Area_Time"] = df["Area"] * df["Time"]

    return df

def train(file_name, save_name, drop_columns=[]):

    print("\n======================================")
    print(file_name)
    print("======================================")

    df = pd.read_excel(file_name)

    df = feature_engineering(df)

    X = df.drop(
        ["Result_of_Treatment"] + drop_columns,
        axis=1
    )

    y = df["Result_of_Treatment"]

    model = RandomForestClassifier(

        n_estimators=200,

        max_depth=5,

        min_samples_split=2,

        min_samples_leaf=1,

        random_state=42

    )

    scores = cross_validate(

        model,

        X,

        y,

        cv=cv,

        scoring=scoring,

        n_jobs=-1

    )

    print("Accuracy :", scores["test_accuracy"].mean())

    print("Precision :", scores["test_precision"].mean())

    print("Recall :", scores["test_recall"].mean())

    print("F1 Score :", scores["test_f1"].mean())

    model.fit(X,y)

    joblib.dump(model,save_name)

train(
    "Cryotherapy.xlsx",
    "cryotherapy_fe_model.pkl"
)

train(
    "Immunotherapy.xlsx",
    "immunotherapy_fe_model.pkl",
    drop_columns=["induration_diameter"]
)