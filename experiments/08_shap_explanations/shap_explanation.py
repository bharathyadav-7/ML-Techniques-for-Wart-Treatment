import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Load Models
cryo_model = joblib.load("cryotherapy_best_model.pkl")
immuno_model = joblib.load("immunotherapy_best_model.pkl")

# Patient Details
sex = int(input("Sex (1=Male,2=Female): "))
age = int(input("Age: "))
time = float(input("Duration(Time): "))
number = int(input("Number of Warts: "))
wart_type = int(input("Type: "))
area = float(input("Area: "))

patient = pd.DataFrame({
    "sex": [sex],
    "age": [age],
    "Time": [time],
    "Number_of_Warts": [number],
    "Type": [wart_type],
    "Area": [area]
})

# Prediction
cryo_probability = cryo_model.predict_proba(patient)[0][1]
immuno_probability = immuno_model.predict_proba(patient)[0][1]

print("\n==========================================")
print(f"Cryotherapy Success Probability   : {cryo_probability*100:.2f}%")
print(f"Immunotherapy Success Probability : {immuno_probability*100:.2f}%")
print("==========================================")

if cryo_probability > immuno_probability:
    print("\nRecommended Treatment : Cryotherapy")
else:
    print("\nRecommended Treatment : Immunotherapy")

# ======================================================
# Cryotherapy SHAP
# ======================================================

print("\n==========================================")
print("Cryotherapy SHAP Explanation")
print("==========================================")

cryo_explainer = shap.TreeExplainer(cryo_model)
cryo_shap = cryo_explainer(patient)

cryo_values = cryo_shap.values[0, :, 1]

features = patient.columns.tolist()

importance = list(zip(features, cryo_values))
importance.sort(key=lambda x: abs(x[1]), reverse=True)

print("\nTop Positive Factors")

for feature, value in importance:
    if value > 0:
        print(f"✔ {feature:<20} {value:.4f}")

print("\nTop Negative Factors")

for feature, value in importance:
    if value < 0:
        print(f"✘ {feature:<20} {value:.4f}")

print("\nClinical Explanation")

positive = [f for f, v in importance if v > 0][:2]
negative = [f for f, v in importance if v < 0][:2]

print(f"The Cryotherapy model predicts a success probability of {cryo_probability*100:.2f}%.")

if positive:
    print(f"The features that most increased the probability were: {', '.join(positive)}.")

if negative:
    print(f"The features that reduced the probability were: {', '.join(negative)}.")

shap.plots.waterfall(cryo_shap[0, :, 1])

# ======================================================
# Immunotherapy SHAP
# ======================================================

print("\n==========================================")
print("Immunotherapy SHAP Explanation")
print("==========================================")

immuno_explainer = shap.TreeExplainer(immuno_model)
immuno_shap = immuno_explainer(patient)

immuno_values = immuno_shap.values[0, :, 1]

importance = list(zip(features, immuno_values))
importance.sort(key=lambda x: abs(x[1]), reverse=True)

print("\nTop Positive Factors")

for feature, value in importance:
    if value > 0:
        print(f"✔ {feature:<20} {value:.4f}")

print("\nTop Negative Factors")

for feature, value in importance:
    if value < 0:
        print(f"✘ {feature:<20} {value:.4f}")

print("\nClinical Explanation")

positive = [f for f, v in importance if v > 0][:2]
negative = [f for f, v in importance if v < 0][:2]

print(f"The Immunotherapy model predicts a success probability of {immuno_probability*100:.2f}%.")

if positive:
    print(f"The features that most increased the probability were: {', '.join(positive)}.")

if negative:
    print(f"The features that reduced the probability were: {', '.join(negative)}.")

shap.plots.waterfall(immuno_shap[0, :, 1])