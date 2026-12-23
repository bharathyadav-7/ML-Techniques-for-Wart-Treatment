import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB()
}

def train_dataset(file_name, save_name, drop_columns=[]):

    print("\n======================================")
    print(file_name)
    print("======================================")

    df = pd.read_excel(file_name)

    X = df.drop(["Result_of_Treatment"] + drop_columns, axis=1)
    y = df["Result_of_Treatment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    best_accuracy = 0
    best_model = None
    best_name = ""

    for name, model in models.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, pred)

        print(f"{name:25} : {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name

    print("\nBest Model :", best_name)
    print("Best Accuracy :", best_accuracy)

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