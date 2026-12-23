import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load Model
model = joblib.load("cryotherapy_best_model.pkl")

# Load Dataset
data = pd.read_excel("Cryotherapy.xlsx")

X = data.drop(columns=["Result_of_Treatment"])

# Feature Importance
importance = model.feature_importances_

# Convert to percentage
importance_percent = importance * 100

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance_percent
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=True
)

# Plot
plt.figure(figsize=(9,6))

bars = plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"],
    edgecolor="black"
)

# Add percentage values
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 0.3,
        bar.get_y() + bar.get_height()/2,
        f"{width:.2f}%",
        va="center",
        fontsize=10
    )

plt.xlabel("Feature Importance (%)", fontsize=12)
plt.ylabel("Clinical Features", fontsize=12)
plt.title("Random Forest Feature Importance - Cryotherapy", fontsize=14)

plt.xlim(0, max(feature_importance["Importance"]) + 10)

plt.grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    "Cryotherapy_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Print percentages
print("\nFeature Importance (%)")
print(feature_importance.sort_values(by="Importance", ascending=False))