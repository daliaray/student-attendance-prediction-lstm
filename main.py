"""
Student Absenteeism Prediction using Stacked LSTM
Author: Dalia Yassmine Rayane

"""

import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

print("="*60)
print("🎓 STUDENT ATTENDANCE PREDICTION WITH STACKED LSTM")
print("="*60)

# ============================================
# 1. DATA LOADING
# ============================================
print("\n📂 Loading attendance data...")

data_path = 'attendance_data_improved.csv'

if not os.path.exists(data_path):
    print(f"⚠️ Warning: '{data_path}' not found.")
    print("Creating sample data for demonstration...\n")
    
    np.random.seed(42)
    n_students = 10
    n_days = 30
    
    data = pd.DataFrame()
    for student in range(n_students):
        for day in range(n_days):
            status = np.random.choice(['present', 'absent'], p=[0.7, 0.3])
            week = f"week_{day//7 + 1}"
            data = pd.concat([data, pd.DataFrame({
                'student_id': [student],
                'date': [f"2023-01-{day+1:02d}"],
                'status': [status],
                'semaine': [week]
            })])
    data = data.reset_index(drop=True)
    print("✅ Sample data created successfully!")
else:
    data = pd.read_csv(data_path)
    print(f"✅ Data loaded from '{data_path}'")

print(f"📊 Data shape: {data.shape[0]} rows, {data.shape[1]} columns")
print(f"📊 Students: {data['student_id'].nunique()}")
print(f"📊 Unique weeks: {data['semaine'].unique()}")

# ============================================
# 2. CONFIGURATION
# ============================================
sequence_length = 8
print(f"\n⚙️ Sequence length: {sequence_length} days")

# ============================================
# 3. DATA PREPROCESSING
# ============================================
print("\n🔄 Preprocessing data...")

label_encoder = LabelEncoder()
data['semaine_encoded'] = label_encoder.fit_transform(data['semaine'])
print(f"✅ Encoded weeks: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

status_map = {'present': 1, 'absent': 0}
data['status_numeric'] = data['status'].map(status_map)
print(f"✅ Status mapping: {status_map}")

# ============================================
# 4. SEQUENCE GENERATION
# ============================================
print("\n📦 Generating sequences...")

X, y = [], []

for student_id, student_data in data.groupby('student_id'):
    student_data = student_data.sort_values('date')
    if len(student_data) > sequence_length:
        for i in range(len(student_data) - sequence_length):
            X.append(student_data['status_numeric'].values[i:i+sequence_length])
            y.append(student_data['semaine_encoded'].values[i+sequence_length])

X = np.array(X)
y = np.array(y)

X = X.reshape((X.shape[0], X.shape[1], 1))

print(f"✅ X shape: {X.shape}")
print(f"✅ y shape: {y.shape}")
print(f"✅ Total sequences generated: {len(X)}")

# ============================================
# 5. TRAIN/VALIDATION/TEST SPLIT
# ============================================
print("\n📊 Splitting data...")

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.66, random_state=42)

print(f"✅ Training: {X_train.shape[0]} samples")
print(f"✅ Validation: {X_val.shape[0]} samples")
print(f"✅ Test: {X_test.shape[0]} samples")

# ============================================
# 6. MODEL ARCHITECTURE (3 Stacked LSTMs)
# ============================================
print("\n🧠 Building model architecture...")

model = Sequential([
    Input(shape=(sequence_length, 1)),
    
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    
    Dense(32, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n📋 Model Summary:")
model.summary()

# ============================================
# 7. TRAINING WITH EARLY STOPPING
# ============================================
print("\n🚀 Starting training...")

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

# ============================================
# 8. EVALUATION
# ============================================
print("\n📈 Evaluating model on test data...")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"✅ Test Loss: {test_loss:.4f}")
print(f"✅ Test Accuracy: {test_accuracy:.4f}")

print(f"\n📊 Training History:")
print(f"   Final Training Loss: {history.history['loss'][-1]:.4f}")
print(f"   Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
print(f"   Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"   Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")

# ============================================
# 9. PREDICTION DEMO
# ============================================
print("\n🔮 Making a prediction on sample sequence...")

future_sequence = np.array([[0, 1, 0, 1, 0, 1, 0, 1]])
future_sequence = future_sequence.reshape((1, sequence_length, 1))

predictions = model.predict(future_sequence, verbose=0)
predicted_label = np.argmax(predictions, axis=1)
predicted_category = label_encoder.inverse_transform(predicted_label)

print(f"Input sequence: [0, 1, 0, 1, 0, 1, 0, 1] (0=absent, 1=present)")
print(f"✅ Predicted Category: {predicted_category[0]}")
print(f"   Prediction probabilities: {predictions[0]}")

# ============================================
# 10. SKILLS DEMONSTRATED
# ============================================
print("\n" + "="*60)
print("🎯 SKILLS DEMONSTRATED IN THIS PROJECT")
print("="*60)
print("✅ Sequential Data Processing")
print("✅ Stacked LSTM Architecture (3 layers)")
print("✅ Dropout Regularization")
print("✅ Early Stopping for Optimal Training")
print("✅ Data Preprocessing & Encoding")
print("✅ Train/Validation/Test Split")
print("✅ Multi-class Classification (3 weeks)")
print("✅ Real-time Prediction")
print("\n💡 These skills are transferable to:")
print("   - Medical Time Series Analysis")
print("   - Patient Monitoring Systems")
print("   - Disease Progression Prediction")
print("   - Neuropathological Imaging Analysis")
print("="*60)
print("\n✅ Project completed successfully!")
print("📧 Contact: daliarayane@email.com")
print("🐙 GitHub: https://github.com/daliaray")