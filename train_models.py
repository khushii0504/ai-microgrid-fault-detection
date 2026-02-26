import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create models folder if not exists
os.makedirs("models", exist_ok=True)

# Dummy synthetic dataset (for testing)
np.random.seed(42)
X = np.random.rand(1000, 6)
y = np.random.randint(0, 3, 1000)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_scaled, y)

# Isolation Forest
iso = IsolationForest()
iso.fit(X_scaled)

# Save models
joblib.dump(rf, "models/rf_model.pkl")
joblib.dump(iso, "models/iso_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Models saved successfully.")