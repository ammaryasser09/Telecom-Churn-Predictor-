import streamlit as st
import numpy as np
import onnxruntime as ort

@st.cache_resource
def load_models():
    models = {
        "Random Forest": ort.InferenceSession(r"C:\Users\User\project6\Random_forest_model.onnx"),
        "Decision Tree": ort.InferenceSession(r"C:\Users\User\project6\decision_tree_model.onnx"),
        "Logistic Regression": ort.InferenceSession(r"C:\Users\User\project6\lg_model.onnx"),
        "KNN": ort.InferenceSession(r"C:\Users\User\project6\knn_model.onnx")
    }
    return models

models = load_models()
selected_model = st.selectbox("Select Model", options=list(models.keys()))
ort_session = models[selected_model]

# -------------------------------
# App title
# -------------------------------
st.title("📞 Telecom Churn Predictor 🚀")
st.header("Enter Customer Data 📝")

# -------------------------------
# Input fields
# -------------------------------
account_length = st.number_input("Account Length", min_value=0, max_value=500, value=100)
number_vmail_messages = st.number_input("Number Vmail Messages", min_value=0, max_value=100, value=10)
total_day_minutes = st.number_input("Total Day Minutes", min_value=0.0, max_value=5000.0, value=200.0)
total_day_calls = st.number_input("Total Day Calls", min_value=0, max_value=500, value=100)
total_day_charge = st.number_input("Total Day Charge", min_value=0.0, max_value=1000.0, value=30.0)

total_eve_minutes = st.number_input("Total Eve Minutes", min_value=0.0, max_value=5000.0, value=200.0)
total_eve_calls = st.number_input("Total Eve Calls", min_value=0, max_value=500, value=100)
total_eve_charge = st.number_input("Total Eve Charge", min_value=0.0, max_value=1000.0, value=30.0)

total_night_minutes = st.number_input("Total Night Minutes", min_value=0.0, max_value=5000.0, value=200.0)
total_night_calls = st.number_input("Total Night Calls", min_value=0, max_value=500, value=100)
total_night_charge = st.number_input("Total Night Charge", min_value=0.0, max_value=1000.0, value=30.0)

total_intl_minutes = st.number_input("Total Intl Minutes", min_value=0.0, max_value=1000.0, value=10.0)
total_intl_calls = st.number_input("Total Intl Calls", min_value=0, max_value=50, value=5)
total_intl_charge = st.number_input("Total Intl Charge", min_value=0.0, max_value=100.0, value=2.0)

customer_service_calls = st.number_input("Customer Service Calls", min_value=0, max_value=50, value=1)

international_plan = st.selectbox("International Plan", options=[0,1])
voice_mail_plan = st.selectbox("Voice Mail Plan", options=[0,1])

# -------------------------------
# Convert inputs to NumPy array
# -------------------------------
input_data = np.array([[account_length, international_plan, voice_mail_plan,
                        number_vmail_messages, total_day_minutes, total_day_calls,
                        total_day_charge, total_eve_minutes, total_eve_calls,
                        total_eve_charge, total_night_minutes, total_night_calls,
                        total_night_charge, total_intl_minutes, total_intl_calls,
                        total_intl_charge, customer_service_calls]], dtype=np.float32)

# -------------------------------
# Prediction function
# -------------------------------
def predict(data, session):
    inputs = {session.get_inputs()[0].name: data}
    pred = session.run(None, inputs)
    return pred[0]

# -------------------------------
# Prediction button
# -------------------------------
if st.button("Predict"):
    prediction = predict(input_data, ort_session)
    if prediction[0] == 1:
        st.write(f"Churn Prediction ({selected_model}): Yes ❌😢")
    else:
        st.write(f"Churn Prediction ({selected_model}): No ✅🎉")
