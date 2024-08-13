import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, RepeatVector, LSTM, Dropout, Dense, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from pandas import read_csv
import pandas as pd
from pandas import DataFrame
from pandas import concat
import numpy as np
from numpy import concatenate
import matplotlib.pyplot as plt
from math import sqrt
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
import joblib
dataset = read_csv('dataprocessed1.csv', header=0, index_col=0)
dataset
if 'epoch time' in dataset.columns:
    column_data = dataset.pop('epoch time')
else:
    print("La colonne 'epoch time' n'existe pas dans le DataFrame.")


def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg

def augment_data(train_X, train_y, augmentation_factor=2, noise_level=0.01):
    augmented_train_X = train_X
    augmented_train_y = train_y
    for _ in range(augmentation_factor - 1):
        noise = noise_level * np.random.randn(*train_X.shape)
        new_train_X = train_X + noise
        augmented_train_X = np.vstack((augmented_train_X, new_train_X))
        augmented_train_y = np.hstack((augmented_train_y, train_y))
    return augmented_train_X, augmented_train_y

def LSTM_ML(dataset_path, sample_fraction=0.1):
    dataset = read_csv(dataset_path, header=0, index_col=0)
    dataset = dataset.sample(frac=sample_fraction, random_state=1)
    if dataset.empty:
        raise ValueError("Les données échantillonnées sont vides. Essayez d'augmenter la fraction des données échantillonnées.")
    values = dataset.values.astype('float32')
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(values)
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    scaled_y = scaler_y.fit_transform(values[:, -1].reshape(-1, 1))
    reframed = series_to_supervised(scaled, 1, 1)
    col = ['var%d(t)' % (i+1) for i in range(values.shape[1])]
    reframed.drop(col, axis=1, inplace=True)
    values = reframed.values
    train = values[:-1473, :]
    test = values[-1473:, :]
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Les ensembles de données d'entraînement ou de test sont vides. Essayez d'augmenter la fraction des données échantillonnées.")
    train_X, train_y = train[:, :-1], train[:, -1]
    test_X, test_y = test[:, :-1], test[:, -1]
    train_X = train_X.reshape((train_X.shape[0], train_X.shape[1], 1))
    test_X = test_X.reshape((test_X.shape[0], test_X.shape[1], 1))
    train_X, train_y = augment_data(train_X, train_y, augmentation_factor=5, noise_level=0.01)
    model = Sequential()
    model.add(Conv1D(32, 3, activation='relu', input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Conv1D(32, 3, activation='relu'))
    model.add(MaxPooling1D())
    model.add(BatchNormalization())
    model.add(Flatten())
    model.add(RepeatVector(1))
    model.add(LSTM(50, activation='relu', return_sequences=True, kernel_regularizer=l2(0.01)))
    model.add(Dropout(0.6))
    model.add(LSTM(50, activation='relu', return_sequences=False, kernel_regularizer=l2(0.01)))
    model.add(Dropout(0.6))
    model.add(Dense(1))
    model.compile(loss=tf.keras.losses.MeanAbsoluteError(), optimizer=Adam(learning_rate=0.0001), metrics=[tf.keras.metrics.RootMeanSquaredError(name='rmse'), 'mae', 'mse', 'mape'])
    model.summary()
    history = model.fit(train_X, train_y, epochs=50, batch_size=32, validation_data=(test_X, test_y))
    yhat = model.predict(test_X)
    model.save('modelllstm.h5')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(scaler_y, 'scaler_y.pkl')
    return model, history, yhat, test_y, scaler_y

model, history, yhat, test_y, scaler_y = LSTM_ML('dataprocessed1.csv', sample_fraction=0.7)

def plot_learning_curves(history):
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Perte d\'Entraînement')
    plt.plot(history.history['val_loss'], label='Perte de Validation')
    plt.title('Perte du Modèle')
    plt.xlabel('Époque')
    plt.ylabel('Perte')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['rmse'], label='RMSE d\'Entraînement')
    plt.plot(history.history['val_rmse'], label='RMSE de Validation')
    plt.title('RMSE du Modèle')
    plt.xlabel('Époque')
    plt.ylabel('RMSE')
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_predictions(y_true, y_pred):
    plt.figure(figsize=(10, 6))
    plt.plot(y_true, label='Valeurs Réelles')
    plt.plot(y_pred, label='Valeurs Prédites')
    plt.title('Valeurs Réelles vs Prédites')
    plt.xlabel('Échantillons')
    plt.ylabel('Valeur')
    plt.legend()
    plt.show()

plot_learning_curves(history)
plot_predictions(test_y, yhat)

def convert_to_km(scaled_values, scaler_y):
    return scaler_y.inverse_transform(scaled_values)

yhat_km = convert_to_km(yhat, scaler_y)
test_y_km = convert_to_km(test_y.reshape(-1, 1), scaler_y)

for i in range(len(test_y_km)):
    print(f'Valeur réelle: {test_y_km[i][0]:.2f} km, Valeur prédite: {yhat_km[i][0]:.2f} km')
