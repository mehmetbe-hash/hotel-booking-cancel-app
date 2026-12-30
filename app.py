import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Reservation Cancellation Predictor", layout="centered")
st.title("Reservation Cancellation Prediction")
st.write("Kaggle Playground Series S3E7 - HistGradientBoostingClassifier")

@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    feature_columns = joblib.load("feature_columns.joblib")
    return model, feature_columns

model, feature_columns = load_artifacts()

no_of_adults = st.number_input("no_of_adults", min_value=0, max_value=10, value=2)
no_of_children = st.number_input("no_of_children", min_value=0, max_value=10, value=0)
no_of_weekend_nights = st.number_input("no_of_weekend_nights", min_value=0, max_value=14, value=1)
no_of_week_nights = st.number_input("no_of_week_nights", min_value=0, max_value=30, value=2)
lead_time = st.number_input("lead_time", min_value=0, max_value=600, value=90)
arrival_year = st.selectbox("arrival_year", [2017, 2018], index=1)
arrival_month = st.selectbox("arrival_month", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], index=6)
arrival_date = st.number_input("arrival_date", min_value=1, max_value=31, value=15)
market_segment_type = st.selectbox("market_segment_type", [0, 1, 2, 3, 4], index=4)
repeated_guest = st.selectbox("repeated_guest", [0, 1], index=0)
no_of_previous_cancellations = st.number_input("no_of_previous_cancellations", min_value=0, max_value=20, value=0)
no_of_previous_bookings_not_canceled = st.number_input("no_of_previous_bookings_not_canceled", min_value=0, max_value=100, value=0)
avg_price_per_room = st.number_input("avg_price_per_room", min_value=0.0, max_value=600.0, value=105.0)
no_of_special_requests = st.number_input("no_of_special_requests", min_value=0, max_value=6, value=1)
type_of_meal_plan = st.selectbox("type_of_meal_plan", [0, 1, 2, 3], index=0)
room_type_reserved = st.selectbox("room_type_reserved", [0, 1, 2, 3, 4, 5, 6], index=0)
required_car_parking_space = st.selectbox("required_car_parking_space", [0, 1], index=0)

total_nights = no_of_weekend_nights + no_of_week_nights
total_guests = no_of_adults + no_of_children
total_revenue_proxy = avg_price_per_room * total_nights
weekend_ratio = no_of_weekend_nights / (total_nights + 1)

base_values = [
    ("no_of_adults", no_of_adults),
    ("no_of_children", no_of_children),
    ("no_of_weekend_nights", no_of_weekend_nights),
    ("no_of_week_nights", no_of_week_nights),
    ("required_car_parking_space", required_car_parking_space),
    ("lead_time", lead_time),
    ("arrival_year", arrival_year),
    ("arrival_month", arrival_month),
    ("arrival_date", arrival_date),
    ("repeated_guest", repeated_guest),
    ("no_of_previous_cancellations", no_of_previous_cancellations),
    ("no_of_previous_bookings_not_canceled", no_of_previous_bookings_not_canceled),
    ("avg_price_per_room", avg_price_per_room),
    ("no_of_special_requests", no_of_special_requests),
    ("total_nights", total_nights),
    ("total_guests", total_guests),
    ("total_revenue_proxy", total_revenue_proxy),
    ("weekend_ratio", weekend_ratio),
]

row = []
for col in feature_columns:
    val = 0
    for k, v in base_values:
        if col == k:
            val = v
    if col == "type_of_meal_plan_" + str(type_of_meal_plan):
        val = 1
    if col == "room_type_reserved_" + str(room_type_reserved):
        val = 1
    if col == "market_segment_type_" + str(market_segment_type):
        val = 1
    row.append(val)

input_df = pd.DataFrame([row], columns=feature_columns)

if st.button("Predict Cancellation"):
    proba = float(model.predict_proba(input_df)[0][1])
    pred = int(proba >= 0.5)
    st.write("Cancellation probability:", round(proba, 4))
    st.write("Predicted booking_status:", pred)