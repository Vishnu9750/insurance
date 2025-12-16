import streamlit as st
import pandas as pd
import joblib

# Load the pre-trained model and scaler
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load('model.joblib')
    scaler = joblib.load('scaler_model.joblib')
    return model, scaler

model, scaler = load_model_and_scaler()

# Get the original training column names for one-hot encoding alignment
# Assuming X was the DataFrame before scaling, and after get_dummies
# We'll re-create a dummy DataFrame to get these columns in the app
# For robust deployment, it's better to save X.columns during training.
align_columns = ['age', 'bmi', 'children', 'sex_male', 'smoker_yes', 'region_northwest', 'region_southeast', 'region_southwest']

st.title('Insurance Charge Prediction App')
st.write('Enter the details below to predict insurance charges:')

# Input fields for user
age = st.slider('Age', 18, 65, 30)
sex = st.selectbox('Sex', ['female', 'male'])
bmi = st.slider('BMI', 15.0, 50.0, 25.0)
children = st.slider('Number of Children', 0, 5, 1)
smoker = st.selectbox('Smoker', ['no', 'yes'])
region = st.selectbox('Region', ['southwest', 'southeast', 'northwest', 'northeast'])

if st.button('Predict Charges'):
    # Create a DataFrame from user input
    input_data = pd.DataFrame({
        'age': [age],
        'sex': [sex],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker],
        'region': [region]
    })

    # Apply one-hot encoding, matching the training data columns
    input_data_processed = pd.get_dummies(input_data, columns=['sex', 'smoker', 'region'], drop_first=True)
    
    # Ensure all original columns from training data X are present, fill missing with False
    for col in align_columns:
        if col not in input_data_processed.columns:
            input_data_processed[col] = False
    
    # Reorder columns to match the training data order
    input_data_processed = input_data_processed[align_columns]

    # Scale the input data
    input_data_scaled = scaler.transform(input_data_processed)

    # Make prediction
    prediction = model.predict(input_data_scaled)

    st.success(f'Predicted Insurance Charge: ${prediction[0][0]:,.2f}')
