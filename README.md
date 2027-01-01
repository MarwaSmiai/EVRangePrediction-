# EV Range Prediction with CNN-LSTM

Final-year engineering project: predicting the remaining range of an
electric vehicle with a lightweight deep learning model running on a
Raspberry Pi.

## Overview
- Dataset: about 10,000 samples, 26 parameters influencing the range
- Model: hybrid CNN-LSTM
- Deployment: Raspberry Pi, validated on real vehicle data over CAN

## Results
- Validation MSE: 0.0138

## Main files
- `opt_train.py`: model training
- `test_model.py`: model evaluation
- `decode.py`: CAN data decoding
- `requirements.txt`: dependencies

## Installation
    pip install -r requirements.txt

## Author
Marwa Smiai, Computer Vision & Embedded AI Engineer
