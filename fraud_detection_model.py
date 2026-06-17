import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import pickle
import os

def load_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    print("Preprocessing data...")
    # Drop duplicates
    df = df.drop_duplicates()
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Scale Time and Amount
    scaler = StandardScaler()
    X[['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])
    
    return X, y, scaler

def train_model():
    data_path = 'data/creditcard.csv'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
    
    df = load_data(data_path)
    X, y, scaler = preprocess_data(df)
    
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Handling class imbalance using SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
    model.fit(X_train_smote, y_train_smote)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    print("Saving model and scaler...")
    os.makedirs('saved_model', exist_ok=True)
    with open('saved_model/model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('saved_model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("Model and scaler saved successfully to 'saved_model' directory.")

if __name__ == "__main__":
    train_model()
