import streamlit as st
import pandas as pd
import joblib

model = joblib.load("rain_prediction.pkl")
label_encoders = joblib.load("label_encoders.pkl")

st.title("Rain Prediction")
st.write("Enter the given details below:")

day = st.number_input("Day")
pressure = st.number_input("Pressure")
maxtemp = st.number_input("Maximum Temperature")
temparature = st.number_input("Temperature")
mintemp = st.number_input("Minimum Temperature")
dewpoint = st.number_input("Dew Point")
humidity = st.number_input("Humidity")
cloud = st.number_input("Cloud")
sunshine = st.number_input("Sunshine")
winddirection = st.number_input("Wind Direction")
windspeed = st.number_input("Wind Speed")

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "day": day,
        "pressure": pressure,
        "maxtemp": maxtemp,
        "temparature": temparature,
        "mintemp": mintemp,
        "dewpoint": dewpoint,
        "humidity": humidity,
        "cloud": cloud,
        "sunshine": sunshine,
        "winddirection": winddirection,
        "windspeed": windspeed,
    }])

    
    for col, le in label_encoders.items():
        if col in input_df.columns:
            input_df[col] = le.transform(input_df[col])

   
    if hasattr(model, "feature_names_in_"):
        input_df = input_df[model.feature_names_in_]

    prediction = model.predict(input_df)
    proba = model.predict_proba(input_df)[0]

    st.write(f"Confidence — No rain: {proba[0]:.2f}, Rain: {proba[1]:.2f}")

    if prediction[0] == 1:
        st.success("It will Rain")
    else:
        st.error("It will not Rain")
