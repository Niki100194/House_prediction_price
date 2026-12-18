import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from catboost import CatBoostRegressor

st.title("California Housing Machine Learning Problem")

best_model = pickle.load(open('best_model_CB.pkl', 'rb'))

# Get the input data from the user which i need to predict the housing price

st.sidebar.header("User Input Parameter")
MedInc = st.sidebar.slider("Median_Income", 20000, 150000,3000)
HouseAge = st.sidebar.slider("House Age", 1, 100,25)
AveRooms = st.sidebar.slider("Average Rooms", 1, 10,5)
AveBedrms = st.sidebar.slider("Average Bedrooms", 1, 10,5)
Population = st.sidebar.slider("Population", 100, 5000,1000)
AveOccup = st.sidebar.slider("Average Occupancy", 1,10,5)
Latitude = st.sidebar.slider("Latitude", 32.0,42.0,37.0)
Longitude = st.sidebar.slider("Longitude", -124.0,-114.0, -120.0)

# convert input data into dataframe
input_data = pd.DataFrame({
    "MedInc" : [MedInc],
    "HouseAge" : [HouseAge],
    "AveRooms" : [AveRooms],
    "AveBedrms" : [AveBedrms],
    "Population" : [Population],
    "AveOccup" : [AveOccup],
    "Latitude" : [Latitude],
    "Longitude" : [Longitude],
})

# Make prediction using the best model 
Prediction = best_model.predict(input_data)[0]

if st.button("Predict"):

    st.write(f"Predicted Hose Price : ${Prediction:.2f}")
else:
    st.write("Please Click the 'Predict' Button to see predicted house price.")