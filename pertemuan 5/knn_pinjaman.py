import streamlit as st
import numpy as np
import pickle
import plotly.express as px
import pandas as pd

# Load the trained KNN model
with open('knn_pinjam_mod.pkl', 'rb') as model_file:
    knn = pickle.load(model_file)

# Create a title for the web app
st.title('K-Nearest Neighbor (KNN) Loan Eligibility Prediction')

# Input fields for new data in the sidebar
usia = st.sidebar.number_input('Usia', min_value=18, max_value=70, value=30)
pendapatan = st.sidebar.number_input('Pendapatan', min_value=10, max_value=200, value=50)
status_perkawinan_option = st.sidebar.selectbox('Status Perkawinan', ["Belum Menikah", "Menikah"])
jumlah_pinjaman = st.sidebar.number_input("Jumlah Pinjaman", min_value=10, max_value=500, value=100)
durasi_pinjaman = st.sidebar.number_input('Durasi Pinjaman', min_value=1, max_value=30, value=10)
status_pekerjaan_option = st.sidebar.selectbox('Status Pekerjaan', ['Karyawan Kontrak', 'Karyawan Tetap', 'Pensiunan', 'Wirausaha'])

# Convert categorical inputs to numerical
status_perkawinan = 0 if status_perkawinan_option == "Belum Menikah" else 1

if status_pekerjaan_option == 'Karyawan Kontrak':
    status_pekerjaan = 0
elif status_pekerjaan_option == 'Karyawan Tetap':
    status_pekerjaan = 1
elif status_pekerjaan_option == 'Pensiunan':
    status_pekerjaan = 2
elif status_pekerjaan_option == 'Wirausaha':
    status_pekerjaan = 3

# New data for prediction
new_data = np.array([[usia, pendapatan, status_perkawinan, jumlah_pinjaman, durasi_pinjaman, status_pekerjaan]])

# Predict button
if st.sidebar.button("Predict"):
    # Predict the result
    prediction = knn.predict(new_data)
    
    # Invert the prediction to 'Layak' or 'Tidak Layak'
    # Note: Assumes 0 is 'Layak' and 1 is 'Tidak Layak' based on context
    result = 'Layak' if prediction[0] == 0 else 'Tidak Layak'

    # Show the prediction result
    st.write(f'**Hasil prediksi: {result}**')

# Plot for KNN visualization
df_plot = pd.DataFrame({
    'Usia': np.random.randint(18, 70, size=60),
    'Pendapatan': np.random.randint(10, 200, size=60),
    'Jumlah Pinjaman': np.random.uniform(10, 500, size=60),
    'Lulus_Kredit': np.random.choice(['0', '1'], size=60)
})

fig = px.scatter_3d(df_plot, x='Usia', y='Pendapatan', z='Jumlah Pinjaman', color='Lulus_Kredit', title='KNN Prediction')
st.plotly_chart(fig)