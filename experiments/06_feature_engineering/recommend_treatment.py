import joblib
import pandas as pd

cryo_model = joblib.load("cryotherapy_fe_model.pkl")
immuno_model = joblib.load("immunotherapy_fe_model.pkl")

sex = int(input("Sex (1=Male,2=Female): "))
age = int(input("Age: "))
time = float(input("Duration(Time): "))
number = int(input("Number of Warts: "))
wart_type = int(input("Type: "))
area = float(input("Area: "))

patient = pd.DataFrame({
    "sex":[sex],
    "age":[age],
    "Time":[time],
    "Number_of_Warts":[number],
    "Type":[wart_type],
    "Area":[area]
})

patient["Wart_Density"] = patient["Area"] / (patient["Number_of_Warts"] + 1)

patient["Duration_per_Wart"] = patient["Time"] / (patient["Number_of_Warts"] + 1)

patient["Age_Time"] = patient["age"] * patient["Time"]

patient["Area_Time"] = patient["Area"] * patient["Time"]

cryo_probability = cryo_model.predict_proba(patient)[0][1]

immuno_probability = immuno_model.predict_proba(patient)[0][1]

print("\n======================================")

print(f"Cryotherapy : {cryo_probability*100:.2f}%")

print(f"Immunotherapy : {immuno_probability*100:.2f}%")

print("======================================")

if cryo_probability > immuno_probability:
    print("\nRecommended Treatment : Cryotherapy")
else:
    print("\nRecommended Treatment : Immunotherapy")