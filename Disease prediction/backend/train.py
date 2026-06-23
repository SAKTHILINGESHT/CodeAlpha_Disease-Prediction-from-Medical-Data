import os
import pandas as pd
import numpy as np
import urllib.request
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from xgboost import XGBClassifier

# Create saved models directory
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')
os.makedirs(MODELS_DIR, exist_ok=True)

# Datasets URLs
HEART_DISEASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
DIABETES_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

def download_file(url, filename):
    print(f"Downloading {url} to {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print("Download successful.")
        return True
    except Exception as e:
        print(f"Failed to download from {url}: {e}")
        return False

def get_heart_disease_data():
    csv_path = os.path.join(MODELS_DIR, "heart_disease_raw.csv")
    columns = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
    ]
    
    success = False
    if not os.path.exists(csv_path):
        success = download_file(HEART_DISEASE_URL, csv_path)
    else:
        success = True
        
    if success:
        try:
            df = pd.read_csv(csv_path, names=columns, na_values="?")
            # Handle missing values
            df["ca"] = df["ca"].fillna(df["ca"].mode()[0])
            df["thal"] = df["thal"].fillna(df["thal"].mode()[0])
            # Binarize target (0 = no disease, >=1 = disease)
            df["target"] = df["target"].apply(lambda x: 1 if x >= 1 else 0)
            return df
        except Exception as e:
            print(f"Error parsing heart disease file: {e}")
            
    # Fallback: Synthetic data generation that resembles the Cleveland dataset
    print("Generating synthetic Heart Disease dataset...")
    np.random.seed(42)
    n_samples = 300
    age = np.random.normal(54, 9, n_samples).clip(29, 77)
    sex = np.random.choice([0, 1], n_samples, p=[0.32, 0.68])
    cp = np.random.choice([1, 2, 3, 4], n_samples, p=[0.07, 0.16, 0.28, 0.49])
    trestbps = np.random.normal(131, 17, n_samples).clip(94, 200)
    chol = np.random.normal(246, 51, n_samples).clip(126, 564)
    fbs = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
    restecg = np.random.choice([0, 1, 2], n_samples, p=[0.49, 0.01, 0.50])
    thalach = np.random.normal(149, 23, n_samples).clip(71, 202)
    exang = np.random.choice([0, 1], n_samples, p=[0.67, 0.33])
    oldpeak = np.random.exponential(1.0, n_samples).clip(0, 6.2)
    slope = np.random.choice([1, 2, 3], n_samples, p=[0.46, 0.46, 0.08])
    ca = np.random.choice([0, 1, 2, 3], n_samples, p=[0.58, 0.22, 0.13, 0.07])
    thal = np.random.choice([3, 6, 7], n_samples, p=[0.55, 0.06, 0.39])
    
    # Simple risk score calculation to assign targets logically
    risk = (
        (age > 55) * 0.1 + 
        sex * 0.1 + 
        (cp == 4) * 0.3 + 
        (trestbps > 140) * 0.1 + 
        (chol > 240) * 0.1 + 
        (thalach < 140) * 0.15 + 
        exang * 0.2 + 
        (oldpeak > 1.5) * 0.2 + 
        (ca > 0) * 0.25 + 
        (thal == 7) * 0.3
    )
    # Binarize based on median risk
    target = (risk > np.median(risk)).astype(int)
    
    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal, "target": target
    })
    return df

def get_diabetes_data():
    csv_path = os.path.join(MODELS_DIR, "diabetes_raw.csv")
    columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
    ]
    
    success = False
    if not os.path.exists(csv_path):
        success = download_file(DIABETES_URL, csv_path)
    else:
        success = True
        
    if success:
        try:
            df = pd.read_csv(csv_path, header=None, names=columns)
            # Check if headers were downloaded
            if df.iloc[0]["Pregnancies"] == "Pregnancies":
                df = pd.read_csv(csv_path, header=0, names=columns)
            return df.apply(pd.to_numeric, errors='coerce').dropna()
        except Exception as e:
            print(f"Error parsing diabetes file: {e}")
            
    # Fallback: Synthetic data generation resembling Pima Indians dataset
    print("Generating synthetic Diabetes dataset...")
    np.random.seed(42)
    n_samples = 768
    pregnancies = np.random.poisson(3.8, n_samples).clip(0, 17)
    glucose = np.random.normal(120.8, 32.0, n_samples).clip(44, 199)
    blood_pressure = np.random.normal(69.1, 19.3, n_samples).clip(24, 122)
    skin_thickness = np.random.normal(20.5, 15.9, n_samples).clip(7, 99)
    insulin = np.random.exponential(79.7, n_samples).clip(14, 846)
    bmi = np.random.normal(32.0, 7.8, n_samples).clip(18.2, 67.1)
    dpf = np.random.exponential(0.47, n_samples).clip(0.08, 2.42)
    age = np.random.normal(33.2, 11.7, n_samples).clip(21, 81)
    
    # Simple risk score calculation to assign outcomes logically
    risk = (
        (glucose > 130) * 0.4 + 
        (bmi > 30) * 0.2 + 
        (blood_pressure > 85) * 0.1 + 
        (age > 45) * 0.1 + 
        (pregnancies > 5) * 0.1 + 
        (dpf > 0.5) * 0.15
    )
    outcome = (risk > np.median(risk)).astype(int)
    
    df = pd.DataFrame({
        "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness, "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": dpf, "Age": age, "Outcome": outcome
    })
    return df

def get_breast_cancer_data():
    print("Loading Breast Cancer dataset from sklearn...")
    cancer = load_breast_cancer(as_frame=True)
    df = cancer.frame
    
    # Keep only the first 10 mean features (columns 0-9) and target
    mean_cols = [
        "mean radius", "mean texture", "mean perimeter", "mean area", 
        "mean smoothness", "mean compactness", "mean concavity", 
        "mean concave points", "mean symmetry", "mean fractal dimension"
    ]
    # Verify exact column names in sklearn dataset
    matching_cols = []
    for col in mean_cols:
        for c in df.columns:
            if c.startswith(col):
                matching_cols.append(c)
                break
    
    sub_df = df[matching_cols + ["target"]].copy()
    # Rename for simplicity and consistency
    rename_dict = {c: c.replace(" ", "_") for c in matching_cols}
    sub_df = sub_df.rename(columns=rename_dict)
    return sub_df

def train_and_save_models(disease_name, df, target_col):
    print(f"\n--- Training models for {disease_name} ---")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print(f"Features: {list(X.columns)}")
    print(f"Dataset shape: {df.shape}")
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    scaler_path = os.path.join(MODELS_DIR, f"{disease_name}_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler to {scaler_path}")
    
    # Algorithms to train
    models = {
        "lr": LogisticRegression(max_iter=1000, random_state=42),
        "svm": SVC(probability=True, random_state=42),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "xgb": XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False)
    }
    
    stats = {}
    
    for name, model in models.items():
        print(f"Training {name.upper()}...")
        model.fit(X_train_scaled, y_train)
        
        train_acc = model.score(X_train_scaled, y_train)
        test_acc = model.score(X_test_scaled, y_test)
        
        print(f"{name.upper()} - Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
        
        # Save model
        model_path = os.path.join(MODELS_DIR, f"{disease_name}_model_{name}.joblib")
        joblib.dump(model, model_path)
        
        stats[name] = {
            "train_acc": float(train_acc),
            "test_acc": float(test_acc)
        }
        
    # Save training statistics
    stats_path = os.path.join(MODELS_DIR, f"{disease_name}_stats.joblib")
    joblib.dump(stats, stats_path)
    
    return stats

if __name__ == "__main__":
    # 1. Heart Disease
    heart_df = get_heart_disease_data()
    train_and_save_models("heart_disease", heart_df, "target")
    
    # 2. Diabetes
    diabetes_df = get_diabetes_data()
    train_and_save_models("diabetes", diabetes_df, "Outcome")
    
    # 3. Breast Cancer
    cancer_df = get_breast_cancer_data()
    train_and_save_models("breast_cancer", cancer_df, "target")
    
    print("\nAll models trained and saved successfully!")
