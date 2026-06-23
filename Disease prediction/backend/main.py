import os
import uvicorn
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Disease Prediction API", version="1.0.0")

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')

# Global dictionary to hold models and scalers
models_cache = {}

# Input schemas
class HeartDiseaseInput(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float

class DiabetesInput(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float

class BreastCancerInput(BaseModel):
    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float
    mean_compactness: float
    mean_concavity: float
    mean_concave_points: float
    mean_symmetry: float
    mean_fractal_dimension: float

def load_resources(disease_name):
    """Load models, scaler, and stats for a specific disease if not already cached."""
    if disease_name in models_cache:
        return models_cache[disease_name]
    
    resources = {}
    try:
        # Load scaler
        scaler_path = os.path.join(MODELS_DIR, f"{disease_name}_scaler.joblib")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler for {disease_name} not found.")
        resources["scaler"] = joblib.load(scaler_path)
        
        # Load models
        models = {}
        for algo in ["lr", "svm", "rf", "xgb"]:
            model_path = os.path.join(MODELS_DIR, f"{disease_name}_model_{algo}.joblib")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model {algo} for {disease_name} not found.")
            models[algo] = joblib.load(model_path)
        resources["models"] = models
        
        # Load stats
        stats_path = os.path.join(MODELS_DIR, f"{disease_name}_stats.joblib")
        if os.path.exists(stats_path):
            resources["stats"] = joblib.load(stats_path)
        else:
            resources["stats"] = {}
            
        models_cache[disease_name] = resources
        return resources
    except Exception as e:
        print(f"Error loading resources for {disease_name}: {e}")
        return None

@app.on_event("startup")
def startup_event():
    # Attempt to load resources on startup (will fail if models are not trained yet, which is fine, they will load dynamically)
    for disease in ["heart_disease", "diabetes", "breast_cancer"]:
        load_resources(disease)

@app.get("/api/model_stats")
def get_model_stats():
    """Retrieve accuracy statistics for all models."""
    stats = {}
    for disease in ["heart_disease", "diabetes", "breast_cancer"]:
        res = load_resources(disease)
        if res and "stats" in res:
            stats[disease] = res["stats"]
        else:
            stats[disease] = {
                "lr": {"train_acc": 0.0, "test_acc": 0.0},
                "svm": {"train_acc": 0.0, "test_acc": 0.0},
                "rf": {"train_acc": 0.0, "test_acc": 0.0},
                "xgb": {"train_acc": 0.0, "test_acc": 0.0}
            }
    return stats

def predict_disease(disease_name, input_features, selected_algo="rf"):
    """Core prediction function helper."""
    res = load_resources(disease_name)
    if not res:
        raise HTTPException(status_code=500, detail=f"Models for {disease_name} are not trained or available.")
    
    scaler = res["scaler"]
    models = res["models"]
    
    # Scale input
    input_arr = np.array([input_features])
    input_scaled = scaler.transform(input_arr)
    
    all_results = {}
    
    # Predict with all models for comparison
    for algo, model in models.items():
        pred = int(model.predict(input_scaled)[0])
        # Get probability if available
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(input_scaled)[0][1])
        elif hasattr(model, "decision_function"):
            # Normalize decision function value roughly to 0-1
            df_val = model.decision_function(input_scaled)[0]
            prob = float(1 / (1 + np.exp(-df_val)))
        else:
            prob = 1.0 if pred == 1 else 0.0
            
        all_results[algo] = {
            "prediction": pred,
            "probability": prob
        }
        
    if selected_algo not in all_results:
        selected_algo = "rf"
        
    primary_res = all_results[selected_algo]
    risk_percent = primary_res["probability"] * 100
    
    # Simple risk category translation
    if risk_percent < 30:
        risk_level = "Low Risk"
        recommendation = "Values are within optimal ranges. Maintain a healthy lifestyle and regular checkups."
    elif risk_percent < 70:
        risk_level = "Moderate Risk"
        recommendation = "Some parameters are elevated. Consultation with a healthcare provider and lifestyle modifications are recommended."
    else:
        risk_level = "High Risk"
        recommendation = "Clinical markers suggest a strong likelihood of the condition. Please consult a medical professional immediately for diagnostic verification."
        
    return {
        "disease": disease_name,
        "selected_algorithm": selected_algo,
        "prediction": primary_res["prediction"],
        "probability": primary_res["probability"],
        "risk_level": risk_level,
        "recommendation": recommendation,
        "all_models": all_results
    }

@app.post("/api/predict/heart")
def predict_heart(data: HeartDiseaseInput, algorithm: str = "rf"):
    features = [
        data.age, data.sex, data.cp, data.trestbps, data.chol, data.fbs,
        data.restecg, data.thalach, data.exang, data.oldpeak, data.slope,
        data.ca, data.thal
    ]
    return predict_disease("heart_disease", features, algorithm)

@app.post("/api/predict/diabetes")
def predict_diabetes(data: DiabetesInput, algorithm: str = "rf"):
    features = [
        data.Pregnancies, data.Glucose, data.BloodPressure, data.SkinThickness,
        data.Insulin, data.BMI, data.DiabetesPedigreeFunction, data.Age
    ]
    return predict_disease("diabetes", features, algorithm)

@app.post("/api/predict/cancer")
def predict_cancer(data: BreastCancerInput, algorithm: str = "rf"):
    features = [
        data.mean_radius, data.mean_texture, data.mean_perimeter, data.mean_area,
        data.mean_smoothness, data.mean_compactness, data.mean_concavity,
        data.mean_concave_points, data.mean_symmetry, data.mean_fractal_dimension
    ]
    return predict_disease("breast_cancer", features, algorithm)

# Serve Frontend static files
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))

@app.get("/")
def read_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend index.html not found. Please verify directories."}

# Mount static folder if it exists (for css/js)
app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="static")

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
