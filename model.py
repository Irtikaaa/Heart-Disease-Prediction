"""
Heart Disease Prediction - Model Training Script
Skills Used: Python, NumPy, Pandas, Scikit-learn (Logistic Regression, Decision Tree, Random Forest)
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'heart.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'heart_disease_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')

def train_and_evaluate_models():
    """
    Loads dataset, trains 3 models (Logistic Regression, Decision Tree, Random Forest),
    compares metrics, and saves the best model and scaler.
    """
    print("=" * 60)
    print(" HEART DISEASE PREDICTION - MACHINE LEARNING MODEL TRAINING ")
    print("=" * 60)

    # 1. Load Dataset
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")
    
    df = pd.read_csv(DATASET_PATH)
    print(f"\n[+] Dataset loaded successfully! Total records: {len(df)}")
    print(f"[+] Dataset Features: {list(df.columns)}")

    # 2. Features and Target
    X = df.drop(columns=['target'])
    y = df['target']

    # 3. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Standard Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Define Models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5)
    }

    results = {}
    best_model_name = None
    best_accuracy = 0
    best_model = None

    print("\n" + "-" * 70)
    print(f"{'Model Name':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 70)

    # 6. Train and Evaluate Each Model
    for name, model in models.items():
        # Tree models can use raw features or scaled; scaled works for all
        if name in ['Decision Tree', 'Random Forest']:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            'accuracy': round(acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1_score': round(f1 * 100, 2),
            'confusion_matrix': cm.tolist()
        }

        print(f"{name:<22} | {acc*100:>8.2f}% | {prec*100:>8.2f}% | {rec*100:>8.2f}% | {f1*100:>8.2f}%")

        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model

    print("-" * 70)
    print(f"\n[*] Best Performing Model: {best_model_name} with Accuracy of {best_accuracy * 100:.2f}%")

    # Save Best Model & Scaler
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(best_model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)

    print(f"[+] Saved model to '{MODEL_PATH}'")
    print(f"[+] Saved scaler to '{SCALER_PATH}'")

    return results, best_model_name, best_accuracy

if __name__ == '__main__':
    train_and_evaluate_models()
