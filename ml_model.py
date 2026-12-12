# ml_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from evaluation import evaluate_performance

# ---------------------------------------------------------
# 1. Configuration (Adjust Train/Test split here)
# ---------------------------------------------------------
TEST_SIZE = 0.30       # 30% of data for testing, 70% for training
RANDOM_STATE = 42      # For reproducibility
USE_SYNTHETIC_DATA = True # Set to False to load from CSV

# ---------------------------------------------------------
# 2. Load Data
# ---------------------------------------------------------
if USE_SYNTHETIC_DATA:
    print("Generating synthetic data for Machine Learning...")
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=RANDOM_STATE)
else:
    print("Loading data from dataset folders...")
    # Example: Replace with your actual file path
    data_path = "public_dataset/your_data.csv" 
    df = pd.read_csv(data_path)
    X = df.drop('target_column_name', axis=1).values
    y = df['target_column_name'].values

# ---------------------------------------------------------
# 3. Train/Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# ---------------------------------------------------------
# 4. Initialize and Train Model
# ---------------------------------------------------------
print("Training Machine Learning Model (Random Forest)...")
ml_model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
ml_model.fit(X_train, y_train)

# ---------------------------------------------------------
# 5. Predict and Evaluate
# ---------------------------------------------------------
y_pred = ml_model.predict(X_test)
y_prob = ml_model.predict_proba(X_test)[:, 1] # Get probabilities for the positive class (1)

# Call the evaluation script
evaluate_performance(y_test, y_pred, y_prob, model_name="Machine Learning (Random Forest)")