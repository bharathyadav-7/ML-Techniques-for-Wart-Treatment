import joblib
import pandas as pd

cryo_model = joblib.load("cryotherapy_stacking.pkl")
immuno_model = joblib.load("immunotherapy_stacking.pkl")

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

cryo = cryo_model.predict_proba(patient)[0][1]

immuno = immuno_model.predict_proba(patient)[0][1]

print("\n======================================")

print(f"Cryotherapy Success Probability : {cryo*100:.2f}%")

print(f"Immunotherapy Success Probability : {immuno*100:.2f}%")

print("======================================")

if cryo>immuno:
    print("\nRecommended Treatment : Cryotherapy")
else:
    print("\nRecommended Treatment : Immunotherapy")