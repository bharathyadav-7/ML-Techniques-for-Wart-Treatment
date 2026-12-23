import joblib
import pandas as pd

cryo = joblib.load("cryotherapy_rfe.pkl")
immuno = joblib.load("immunotherapy_rfe.pkl")

patient = {}

patient["sex"] = int(input("Sex (1=Male,2=Female): "))
patient["age"] = int(input("Age: "))
patient["Time"] = float(input("Time: "))
patient["Number_of_Warts"] = int(input("Number of Warts: "))
patient["Type"] = int(input("Type: "))
patient["Area"] = float(input("Area: "))

cryo_df = pd.DataFrame([{f:patient[f] for f in cryo["features"]}])

immuno_df = pd.DataFrame([{f:patient[f] for f in immuno["features"]}])

cryo_prob = cryo["model"].predict_proba(cryo_df)[0][1]

immuno_prob = immuno["model"].predict_proba(immuno_df)[0][1]

print("\n======================================")

print(f"Cryotherapy : {cryo_prob*100:.2f}%")

print(f"Immunotherapy : {immuno_prob*100:.2f}%")

print("======================================")

if cryo_prob > immuno_prob:
    print("\nRecommended Treatment : Cryotherapy")
else:
    print("\nRecommended Treatment : Immunotherapy")