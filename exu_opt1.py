import joblib
import numpy as np
import can
import cantools
from tensorflow.keras.models import load_model
import threading
import time

# Charger le modèle et les scalers
model = load_model('modelllstm.h5')
scaler = joblib.load('scaler.pkl')
scaler_y = joblib.load('scaler_y.pkl')

# Charger le fichier DBC
dbc_file = 'vescc.dbc'
db = cantools.database.load_file(dbc_file)

# Dictionnaire pour mapper les noms de signaux aux indices dans le tableau de données
signal_indices = {
    'ELV': 0,
    'SPEED': 1,
    'GIDS': 2,
    'SOC_SIM': 3,
    'AHR': 4,
    'PACKVOLTS': 5,
    'PACKAMPS': 6,
    'CPMVDIFF': 7,
    'PACKT1C': 8,
    'BAT12VAMPS': 9,
    'HX': 10,
    'ODO': 11,
    'TP_FL': 12,
    'TP_FR': 13,
    'TP_RR': 14,
    'TP_RL': 15,
    'AMBIENT': 16,
    'SOH': 17,
    'MOTORPWR': 18,
    'AUXPWR': 19,
    'ACPWR': 20,
    'ESTPWRAC': 21,
    'MOTOR_TMP': 22,
    'TORQUENM': 23,
    'DRIVERAGRESSION': 24,
    'ESTPWRHTR': 25  # Exclure RANGE
}

# Fonction pour lire et décoder les données du bus CAN
def read_can_data():
    bus = can.interface.Bus(channel='can0', interface='socketcan')
    data = np.zeros((1, 26), dtype='float32')  # 26 caractéristiques en excluant RANGE
    index = 0

    while index < 26:
        message = bus.recv()
        if message is not None:
            try:
                decoded_message = db.decode_message(message.arbitration_id, message.data)
                for signal_name, value in decoded_message.items():
                    if signal_name in signal_indices:
                        data[0, signal_indices[signal_name]] = value
                        index += 1
            except KeyError:
                # Ignorer les messages qui ne sont pas définis dans le DBC
                continue

    return data

# Fonction pour prédire l'autonomie
def predict_autonomy(data):
    if data.shape[1] != 26:
        raise ValueError("Les données CAN ne contiennent pas 26 caractéristiques.")
    # Ajouter une colonne par défaut pour correspondre aux 27 caractéristiques attendues
    data = np.hstack((data, np.zeros((data.shape[0], 1), dtype='float32')))
    data = scaler.transform(data)  # Normaliser les données
    data = data.reshape((1, data.shape[1], 1))  # Reshaper les données
    prediction = model.predict(data)
    prediction_km = scaler_y.inverse_transform(prediction)  # Reconvertir en km
    return prediction_km

# Fonction pour envoyer l'autonomie estimée sur le bus CAN
def send_autonomy_can(bus, autonomy_km):
    # Créer le message CAN
    message_data = {
        'RANGE_SPEC': float(autonomy_km)  # Convertir l'autonomie en float
    }
    # Encoder le message en utilisant cantools
    encoded_message = db.encode_message('vesc_rt4_part6', message_data)
    message = can.Message(arbitration_id=2147483653, data=encoded_message, is_extended_id=True)
    
    # Envoyer le message sur le bus CAN
    #bus.send(message)
    print(f"Message CAN envoyé avec autonomie: {autonomy_km:.2f} km")

# Fonction pour exécuter le modèle en temps réel et envoyer le message CAN
def run_real_time_prediction():
    bus = can.interface.Bus(channel='can0', interface='socketcan')
    
    while True:
        try:
            data = read_can_data()
            predicted_autonomy = predict_autonomy(data)
            autonomy_km = predicted_autonomy[0][0]
            print(f"L'autonomie prédite est de {autonomy_km:.2f} km")
            
            message_name = 'vesc_rt4_part6'
            message_data = {'RANGE_SPEC': float(autonomy_km)}
            encoded_message = db.encode_message(message_name, message_data)

            message = can.Message(arbitration_id=2147483653, data=encoded_message, is_extended_id=True)

            # send_autonomy_can(autonomy_km)
            bus.send(message)
           # print(f"Message CAN envoyé avec autonomie: {150.0:.2f} km")
        except Exception as e:
            print(f"Erreur lors de la prédiction de l'autonomie: {e}")
        time.sleep(15)  # Attendre 15 secondes avant de lire les données à nouveau

# Créer et démarrer le thread
thread = threading.Thread(target=run_real_time_prediction)
thread.start()
