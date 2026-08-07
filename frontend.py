import streamlit as st
import requests

st.title("Insurance Premium Predictor")
st.markdown("Enter your details below:")



# Input fields
age = st.number_input("Age", min_value=1, max_value=119, value=30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])



# Button
if st.button("Predict Premium"):
    data = {
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }


    # Call FastAPI
    response = requests.post("http://127.0.0.1:8000/predict", json=data)

    if response.status_code == 200:
        result = response.json()
        st.success(f"Predicted Charges: ₹ {result['predicted_charges']}")
    else:
        error_detail = response.json().get('detail', 'Unknown error')
        st.error(f"Error in prediction: {error_detail}")