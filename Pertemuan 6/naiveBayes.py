import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Muat model dari file .pkl [cite: 203, 204, 205]
with open('cat_diabetes_mod.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

# Judul aplikasi Streamlit [cite: 207, 208]
st.title("Categorical Naive Bayes Diabetes Prediction")

# Input sidebar untuk data pengguna [cite: 210, 211]
st.sidebar.header("Input Data Baru")
age = st.sidebar.selectbox("Age", ["<30", "30-40", "40-50", "50-60", "60+"])
bmi = st.sidebar.selectbox("BMI", ["<18.5", "18.5-24.9", "25-29.9", "30+"])
blood_sugar = st.sidebar.selectbox("Blood Sugar Level", ["<100", "100-125", "125-150", "150+"])
family_history = st.sidebar.selectbox("Family History of Diabetes", ["No", "Yes"])
diet = st.sidebar.selectbox("Diet", ["Good", "Moderate", "Poor"])

# Mapping input ke nilai numerik [cite: 223]
age_map = {"<30": 0, "30-40": 1, "40-50": 2, "50-60": 3, "60+": 4}
bmi_map = {"<18.5": 0, "18.5-24.9": 1, "25-29.9": 2, "30+": 3}
blood_sugar_map = {"<100": 0, "100-125": 1, "125-150": 2, "150+": 3}
family_history_map = {"No": 0, "Yes": 1}
diet_map = {"Good": 2, "Moderate": 1, "Poor": 0}

# Konversi input pengguna ke format input model [cite: 230, 231, 234]
input_data = np.array([[age_map[age], bmi_map[bmi], blood_sugar_map[blood_sugar],
                      family_history_map[family_history], diet_map[diet]]])

# Lakukan prediksi [cite: 233, 235, 236]
prediction = model.predict(input_data)
prediction_prob = model.predict_proba(input_data)

# Tampilkan hasil prediksi [cite: 238, 240, 241, 242]
st.subheader("Prediction Result")
result = "Diabetes (Yes)" if prediction[0] == 1 else "No Diabetes"
st.write(f"The model predicts: **{result}**")

# Plot probabilitas prediksi [cite: 244, 245, 246, 247, 248, 249, 250]
fig, ax = plt.subplots()
labels = ['No Diabetes', 'Diabetes']
ax.bar(labels, prediction_prob[0], color=['green', 'red'])
ax.set_ylabel('Probability')
ax.set_title('Prediction Probability')
st.pyplot(fig)

# Tampilkan ringkasan input [cite: 252, 253, 254, 255, 256, 257, 258]
st.subheader("Input Summary")
st.write(f"**Age**: {age}")
st.write(f"**BMI**: {bmi}")
st.write(f"**Blood Sugar Level**: {blood_sugar}")
st.write(f"**Family History**: {family_history}")
st.write(f"**Diet**: {diet}")