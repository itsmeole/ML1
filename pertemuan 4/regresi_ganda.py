import pickle
import streamlit as st

st.title('Prediksi Klaori')

st.header('Masukkan Data Diri Anda')
umur = st.number_input('Umur', min_value=25, max_value=55)
bb = st.number_input('Berat Badan (kg)', min_value=60, max_value=95)
tb = st.number_input('Tinggi Badan (cm)', min_value=155, max_value=180)
olahraga = st.number_input('Olahraga (menit)', min_value=20, max_value=90)

if st.button('Prediksi Kalori'):
    # Load the model
    loaded_model = pickle.load(open('regression model.pkl', 'rb'))
    
    # Prepare the input data
    input_data = [[umur, bb, tb, olahraga]]
    prediction = loaded_model.predict(input_data)
    
    st.header('Hasil Prediksi')
    st.write(f'Kalori yang Anda Butuhkan: {prediction[0]:.2f} kalori')