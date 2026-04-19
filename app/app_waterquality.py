#%% Imports
from pyexpat import model

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

import streamlit as st

#%% Data reading
waterq_raw = pd.read_csv("data/water_potability_raw.csv")
waterq = waterq_raw.copy()


#%% Handle missing data
waterq["ph"] = waterq["ph"].fillna(waterq["ph"].median())
waterq["Sulfate"] = waterq["Sulfate"].fillna(waterq["Sulfate"].median())
waterq["Trihalomethanes"] = waterq["Trihalomethanes"].fillna(waterq["Trihalomethanes"].median())
print(waterq.isna().sum())

#%% Median values
median_values = waterq.median()
print(median_values.drop("Potability"))

#%%Streamlite - Overview
st.subheader("Data Overview")
st.dataframe(waterq.head())

# %% Target
X = waterq.drop("Potability", axis=1)
y = waterq["Potability"]


#%% Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#%% Scaling

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#%%
# Model
models = SVC(C=10, gamma=0.1, class_weight="balanced", probability=True)
models.fit(X_train_scaled, y_train)

#%% Streamlite

st.subheader("Input Parameter Values")

ph = st.text_input("pH")
hardness = st.text_input("Hardness in ppm")
solids = st.text_input("Total Solids in ppm")
chloramines = st.text_input("Chloramines in ppm")
sulfate = st.text_input("Sulfate in ppm")
conductivity = st.text_input("Conductivity in μS/cm")
organic_carbon = st.text_input("Organic Carbon in ppm")
trihalomethanes = st.text_input("Trihalomethanes in μg/L")
turbidity = st.text_input("Turbidity in NTU")

#%% Prediction
if st.button("Prediction"):
    try:
        input_data = np.array([
            float(ph) if ph != "" else median_values["ph"],
            float(hardness) if hardness != "" else median_values["Hardness"],
            float(solids) if solids != "" else median_values["Solids"],
            float(chloramines) if chloramines != "" else median_values["Chloramines"],
            float(sulfate) if sulfate != "" else median_values["Sulfate"],
            float(conductivity) if conductivity != "" else median_values["Conductivity"],
            float(organic_carbon) if organic_carbon != "" else median_values["Organic_carbon"],
            float(trihalomethanes) if trihalomethanes != "" else median_values["Trihalomethanes"],
            float(turbidity) if turbidity != "" else median_values["Turbidity"]
        ]).reshape(1, -1)

        input_data_scaled = scaler.transform(input_data)
        proba = models.predict_proba(input_data_scaled)

        st.subheader("Result")

        # Display prediction
        if proba[0][1] > proba[0][0]:
            st.success("Potable.")
        else:
            st.error("Not Potable.")

        # Display scores
        st.write(f"Not Potable: {proba[0][0]:.3f}")
        st.write(f"Potable: {proba[0][1]:.3f}")

    except:
        st.error("Please enter values!")

