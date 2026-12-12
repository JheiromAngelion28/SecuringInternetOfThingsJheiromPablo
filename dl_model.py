# dl_model.py
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
from evaluation import evaluate_performance

# ---------------------------------------------------------
# 1. Configuration (Adjust Train/Test split here)
# ---------------------------------------------------------
TEST_SIZE = 0.20       # 20% of data for testing, 80% for training
RANDOM_STATE = 42
EPOCHS = 50
BATCH_SIZE = 32
USE_SYNTHETIC_DATA = True # Set to False to load from CSV

# ---------------------------------------------------------
# 2. Load and Scale Data
# ---------------------------------------------------------
if USE_SYNTHETIC_DATA:
    print("Generating synthetic data for Deep Learning...")
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=RANDOM_STATE)
else:
    print("Loading data from dataset folders...")
    data_path = "private_dataset/your_private_data.csv"
    df = pd.read_csv(data_path)
    X = df.drop('target_column_name', axis=1).values
    y = df['target_column_name'].values

# Neural networks require normalized data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------
# 3. Train/Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# ---------------------------------------------------------
# 4. Build Deep Learning Model
# ---------------------------------------------------------
print("Building Deep Learning Model...")
dl_model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid') # Sigmoid for binary classification
])

dl_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------------------------------------------------
# 5. Train Model
# ---------------------------------------------------------
print("Training Deep Learning Model...")
dl_model.fit(
    X_train, y_train, 
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE, 
    validation_split=0.1, 
    verbose=1 # Change to 0 to hide training logs
)

# ---------------------------------------------------------
# 6. Predict and Evaluate
# ---------------------------------------------------------
# For binary classification, Keras returns probabilities. 
# We threshold at 0.5 for actual class predictions.
y_prob = dl_model.predict(X_test).ravel()
y_pred = (y_prob >= 0.5).astype(int)

# Call the evaluation script
evaluate_performance(y_test, y_pred, y_prob, model_name="Deep Learning (Keras Sequential)")