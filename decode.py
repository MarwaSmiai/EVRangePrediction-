import can
import cantools

# Charger le fichier DBC
dbc_file = 'vescc.dbc'
db = cantools.database.load_file(dbc_file)

# Fonction pour lire et décoder les données du bus CAN
def read_can_data():
    bus = can.interface.Bus(channel='can0', interface='socketcan')

    while True:
        message = bus.recv()
        if message is not None:
            try:
                decoded_message = db.decode_message(message.arbitration_id, message.data)
                print(f"Message ID: {message.arbitration_id}")
                for signal_name, value in decoded_message.items():
                    print(f"  {signal_name}: {value}")
            except KeyError:
                # Ignorer les messages qui ne sont pas définis dans le DBC
                print(f"Unrecognized message with ID {message.arbitration_id}")
                continue

# Lire et décoder les données du bus CAN
read_can_data()
