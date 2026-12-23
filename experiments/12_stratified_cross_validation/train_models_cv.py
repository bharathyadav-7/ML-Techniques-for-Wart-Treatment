import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB()
}

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

def train_dataset(file_name, save_name, drop_columns=[]):

    print("\n===================================")
    print(file_name)
    print("===================================")

    df = pd.read_excel(file_name)

    X = df.drop(["Result_of_Treatment"] + drop_columns, axis=1)
    y = df["Result_of_Treatment"]

    best_model = None
    best_name = ""
    best_accuracy = 0

    for name, model in models.items():

        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="accuracy"
        )

        mean_accuracy = scores.mean()

        print(f"{name:25} : {mean_accuracy:.4f}")

        if mean_accuracy > best_accuracy:

            best_accuracy = mean_accuracy
            best_model = model
            best_name = name

    print("\nBest Model :", best_name)
    print("Cross Validation Accuracy :", best_accuracy)

    best_model.fit(X, y)

    joblib.dump(best_model, save_name)

train_dataset(
    "Cryotherapy.xlsx",
    "cryotherapy_best_model.pkl"
)

train_dataset(
    "Immunotherapy.xlsx",
    "immunotherapy_best_model.pkl",
    drop_columns=["induration_diameter"]
)