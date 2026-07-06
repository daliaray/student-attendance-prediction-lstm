# Student Absenteeism Prediction using Stacked LSTM

## 📊 Project Overview

A deep learning model that predicts student absenteeism patterns using a **Stacked LSTM** architecture with 3 layers. This was my Master's thesis project at the University of Ammar Telidji Laghouat (2023), where I achieved the highest grade in my section (17.5/20).

## 🎯 Key Features

- **3 Stacked LSTM layers** for deep sequential learning
- **Dropout regularization** (0.2) to prevent overfitting
- **Early stopping** for optimal training
- **IoT integration** with Arduino fingerprint attendance system
- **Full-stack implementation** (Angular + Node.js + MySQL)
- **Docker deployment** for portability

## 🏗️ Model Architecture
Input (Sequence of 8 days)
↓
LSTM (64 units)
return_sequences=True
↓
Dropout (0.2)
↓
LSTM (64 units)
return_sequences=True
↓
Dropout (0.2)
↓
LSTM (64 units)
return_sequences=False
↓
Dropout (0.2)
↓
Dense (32, ReLU)
↓
Dense (3, Softmax)
↓
Prediction (Week Category)


## 🛠️ Technology Stack

- **Python** with TensorFlow/Keras
- **Stacked LSTM** networks (3 layers)
- **Pandas** & **NumPy** for data processing
- **Scikit-learn** for preprocessing
- **Early Stopping** for optimization

