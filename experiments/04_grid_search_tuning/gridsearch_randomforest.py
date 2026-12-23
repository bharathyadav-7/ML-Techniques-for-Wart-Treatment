import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

param_grid = {

    "n_estimators":[100,200,300],

    "max_depth":[5,10,15,None],

    "min_samples_split":[2,5,10],

    "min_samples_leaf":[1,2,4]
}

def train_dataset(file_name, save_name, drop_columns=[]):

    print("\n======================================")
    print(file_name)
    print("======================================")

    df = pd.read_excel(file_name)

    X = df.drop(["Result_of_Treatment"] + drop_columns, axis=1)

    y = df["Result_of_Treatment"]

    rf = RandomForestClassifier(
        random_state=42
    )

    grid = GridSearchCV(

        estimator=rf,

        param_grid=param_grid,

        cv=cv,

        scoring="accuracy",

        n_jobs=-1
    )

    grid.fit(X,y)

    print("\nBest Accuracy")

    print(grid.best_score_)

    print("\nBest Parameters")

    print(grid.best_params_)

    joblib.dump(
        grid.best_estimator_,
        save_name
    )

train_dataset(

    "Cryotherapy.xlsx",

    "cryotherapy_best_model.pkl"
)

train_dataset(

    "Immunotherapy.xlsx",

    "immunotherapy_best_model.pkl",

    drop_columns=["induration_diameter"]
)