import can

# Fonction pour envoyer des données statiques sur le bus CAN
def send_static_data(bus):
    # Exemple de données statiques (peut être remplacé par vos propres données)
    data = {
        'value1': 123,
        'value2': 456,
        'value3': 789
    }
    
    # Encoder le message
    message = can.Message(arbitration_id=0x123, data=[data['value1'], data['value2'], data['value3']], is_extended_id=False)
    
    # Envoyer le message sur le bus CAN
    try:
        bus.send(message)
        print("Message CAN envoyé avec succès")
    except can.CanError:
        print("Erreur lors de l'envoi du message CAN")

# Configuration du bus CAN
bus = can.interface.Bus(channel='can0', bustype='socketcan')

# Appel de la fonction pour envoyer les données statiques
send_static_data(bus)
