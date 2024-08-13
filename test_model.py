import joblib
import numpy as np
from tensorflow.keras.models import load_model

# Charger le modèle et les scalers
model = load_model('modelllstm.h5')
scaler = joblib.load('scaler.pkl')
scaler_y = joblib.load('scaler_y.pkl')

# Les valeurs d'entrée
values = np.array([376.5,48.6875,23370.0,57.8641625,114.2971,357.08187499999997,4.7990625,16.625,43.4875,-0.48562500000000003,118.72000000000001,11187.3271484375,0.0,0.0,0.0,0.0,-10.277777777777775,99.01,6280.0,300.0,140.625,3.375,0.0,41.4375,-4.734375,10
])
expected_autonomy = [161.2126]  # Valeur d'autonomie attendue pour les données de test

# Ajouter une colonne pour correspondre aux 27 caractéristiques attendues par le scaler
values = np.hstack((values, np.zeros((1), dtype='float32')))

# Reshape pour le scaler
values = values.reshape(1, -1)

# Normaliser les valeurs
values_scaled = scaler.transform(values)

# Reshape pour le modèle LSTM
values_scaled = values_scaled.reshape((1, values_scaled.shape[1], 1))

# Prédire l'autonomie
prediction = model.predict(values_scaled)

# Dénormaliser la prédiction
predicted_autonomy_km = scaler_y.inverse_transform(prediction)

# Afficher l'autonomie prédite
print(f"L'autonomie prédite est de {predicted_autonomy_km[0][0]:.2f} km")
print(f'Autonomie attendue: {expected_autonomy[0]:.2f} km')
