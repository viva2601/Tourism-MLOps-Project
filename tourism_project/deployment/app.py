"""Streamlit app: predict whether a customer will buy the Wellness Tourism Package."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "best_tourism_model_v1.joblib"
THRESHOLD = 0.5  # probability above which we call the customer a likely buyer


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳")
st.title("🧳 Wellness Tourism Package - Purchase Predictor")
st.write("Enter the customer's details to estimate how likely they are to buy the package.")

model = load_model()

st.subheader("Customer details")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 70, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    monthly_income = st.number_input("Monthly income", 1000, 150000, 23000, step=500)
    city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
    passport = st.selectbox("Holds a valid passport?", ["No", "Yes"])
    own_car = st.selectbox("Owns a car?", ["No", "Yes"])
with c2:
    num_persons = st.number_input("Number of people visiting", 1, 10, 3)
    num_children = st.number_input("Children (below 5) visiting", 0, 5, 1)
    num_trips = st.number_input("Average trips per year", 1, 25, 3)
    property_star = st.selectbox("Preferred hotel rating", [3.0, 4.0, 5.0])

st.subheader("Interaction details")
c3, c4 = st.columns(2)
with c3:
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    num_followups = st.number_input("Number of follow-ups", 1, 10, 4)
with c4:
    pitch_duration = st.number_input("Duration of pitch (minutes)", 1, 130, 15)
    pitch_score = st.slider("Pitch satisfaction score", 1, 5, 3)

# Save the inputs into a dataframe (column names must match the training data)
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": pitch_duration,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_persons,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "MonthlyIncome": monthly_income,
}])

if st.button("Predict"):
    probability = float(model.predict_proba(input_df)[0, 1])
    st.subheader("Input data")
    st.dataframe(input_df)
    st.metric("Purchase probability", f"{probability:.1%}")
    if probability >= THRESHOLD:
        st.success("Likely to buy the Wellness Tourism Package - worth contacting.")
    else:
        st.warning("Unlikely to buy the Wellness Tourism Package.")
