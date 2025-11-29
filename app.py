import streamlit as st
import pandas as pd
import numpy as np
import datetime
from keras.models import Sequential
from keras.layers import Dense
from sklearn.model_selection import train_test_split

# ------------------ LOAD DATA ------------------
st.title("🌍 Earthquake Magnitude Prediction")
st.markdown("### Predict earthquake magnitude using deep learning")

data = pd.read_csv("database.csv")
st.success("✅ Dataset Loaded Successfully!")

# Keep only required columns
data = data[['Latitude', 'Longitude', 'Depth', 'Magnitude']]
data = data.apply(pd.to_numeric, errors='coerce')
data = data.dropna()

st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# ------------------ FEATURES ------------------
X = data[['Latitude', 'Longitude', 'Depth']]     # INPUTS
y = data[['Magnitude']]                           # OUTPUT

# Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to numpy
X_train = np.array(X_train)
X_test = np.array(X_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

# ------------------ SCALING ------------------
# Min-max from training data
lat_min, lat_max = data['Latitude'].min(), data['Latitude'].max()
lon_min, lon_max = data['Longitude'].min(), data['Longitude'].max()
dep_min, dep_max = data['Depth'].min(), data['Depth'].max()
mag_min, mag_max = data['Magnitude'].min(), data['Magnitude'].max()

def normalize(value, min_val, max_val):
    return (value - min_val) / (max_val - min_val)

def denormalize(value, min_val, max_val):
    return value * (max_val - min_val) + min_val

# Normalize training data
X_train_norm = np.column_stack([
    normalize(X_train[:, 0], lat_min, lat_max),
    normalize(X_train[:, 1], lon_min, lon_max),
    normalize(X_train[:, 2], dep_min, dep_max)
])

X_test_norm = np.column_stack([
    normalize(X_test[:, 0], lat_min, lat_max),
    normalize(X_test[:, 1], lon_min, lon_max),
    normalize(X_test[:, 2], dep_min, dep_max)
])

y_train_norm = normalize(y_train, mag_min, mag_max)
y_test_norm = normalize(y_test, mag_min, mag_max)

# ------------------ MODEL ------------------
st.subheader("⚙️ Training Magnitude Regression Model...")

model = Sequential()
model.add(Dense(16, activation='relu', input_shape=(3,)))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='linear'))

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train
model.fit(X_train_norm, y_train_norm, epochs=30, batch_size=16,
          validation_data=(X_test_norm, y_test_norm), verbose=0)

# Evaluate
loss, mae = model.evaluate(X_test_norm, y_test_norm, verbose=0)
st.write(f"🔧 Model MAE (normalized): {mae:.4f}")

# ------------------ USER INPUT ------------------
st.subheader("🔢 Enter Earthquake Parameters for Prediction")

lat_in = st.number_input("Latitude", value=10.0, format="%.4f")
lon_in = st.number_input("Longitude", value=20.0, format="%.4f")
dep_in = st.number_input("Depth (km)", value=10.0, format="%.2f")

# ------------------ PREDICTION ------------------
if st.button("🔮 Predict Magnitude"):

    # Normalize user input
    x_in = np.array([[
        normalize(lat_in, lat_min, lat_max),
        normalize(lon_in, lon_min, lon_max),
        normalize(dep_in, dep_min, dep_max)
    ]])

    # Predict normalized magnitude
    pred_norm = model.predict(x_in)[0][0]

    # Convert back to real magnitude (0–10)
    pred_mag = denormalize(pred_norm, mag_min, mag_max)

    # Clamp value (avoid negative or >10)
    pred_mag = max(0, min(10, pred_mag))

    st.success("✅ Prediction Complete!")
    st.write(f"### **Predicted Magnitude: {pred_mag:.2f}**")
