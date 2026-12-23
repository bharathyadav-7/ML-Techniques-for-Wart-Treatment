import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

def analyze_feature_importance(file_name, title, drop_columns=[]):

    print("\n====================================")
    print(title)
    print("====================================")

    df = pd.read_excel(file_name)

    X = df.drop(["Result_of_Treatment"] + drop_columns, axis=1)

    y = df["Result_of_Treatment"]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42
    )

    model.fit(X, y)

    importance = model.feature_importances_

    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importance
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    print(feature_importance)

    plt.figure(figsize=(8,5))

    plt.bar(
        feature_importance["Feature"],
        feature_importance["Importance"]
    )

    plt.title(title)

    plt.xlabel("Features")

    plt.ylabel("Importance")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.show()

analyze_feature_importance(
    "Cryotherapy.xlsx",
    "Cryotherapy Feature Importance"
)

analyze_feature_importance(
    "Immunotherapy.xlsx",
    "Immunotherapy Feature Importance",
    drop_columns=["induration_diameter"]
)