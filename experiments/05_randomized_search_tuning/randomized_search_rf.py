import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

param_dist = {

    "n_estimators":[100,200,300,400,500,700,1000],

    "max_depth":[3,5,8,10,15,20,25,30,None],

    "min_samples_split":[2,3,4,5,8,10,15],

    "min_samples_leaf":[1,2,3,4,5],

    "max_features":["sqrt","log2",None],

    "criterion":["gini","entropy"],

    "bootstrap":[True,False],

    "class_weight":[None,"balanced"]

}

def train_dataset(file_name, save_name, drop_columns=[]):

    print("\n========================================")
    print(file_name)
    print("========================================")

    df = pd.read_excel(file_name)

    X = df.drop(["Result_of_Treatment"] + drop_columns, axis=1)

    y = df["Result_of_Treatment"]

    rf = RandomForestClassifier(
        random_state=42
    )

    random_search = RandomizedSearchCV(

        estimator=rf,

        param_distributions=param_dist,

        n_iter=200,

        scoring="accuracy",

        cv=cv,

        random_state=42,

        n_jobs=-1

    )

    random_search.fit(X,y)

    print("\nBest Accuracy")

    print(random_search.best_score_)

    print("\nBest Parameters")

    print(random_search.best_params_)

    joblib.dump(

        random_search.best_estimator_,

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