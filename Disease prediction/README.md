# MedPredict AI - Disease Prediction System

An interactive, AI-powered diagnostic simulation web application designed to predict the likelihood of three medical conditions (Heart Disease, Diabetes, and Breast Cancer) based on structured clinical patient data. The system features a responsive glassmorphic dark mode dashboard.

## Tech Stack
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript (ES6+)
- **Backend API**: FastAPI, Uvicorn
- **ML Engine**: Scikit-Learn, XGBoost, Pandas, Numpy

## Folder Structure
```text
├── backend/
│   ├── saved_models/      # Serialized scikit-learn/xgboost models & scalers
│   ├── main.py            # FastAPI backend server
│   └── train.py           # ML Model training & evaluation script
├── frontend/
│   ├── index.html         # Main dashboard layout
│   ├── style.css          # Clinical glassmorphic dark mode stylesheet
│   └── app.js             # Form handling, validation, and visual rendering
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Setup & Running the Application

### 1. Install Dependencies
Make sure you have Python 3.8+ installed, then install the package requirements:
```bash
pip install -r requirements.txt
```

### 2. Train the Classification Models
Run the training script to fetch clinical datasets (from UCI ML repository and Scikit-Learn), preprocess values, train 4 classifiers per disease (SVM, Logistic Regression, Random Forest, XGBoost), and serialize assets:
```bash
python backend/train.py
```

### 3. Start the Backend API & Frontend Server
Launch the FastAPI development server:
```bash
python backend/main.py
```
This runs the application locally at `http://127.0.0.1:8000`.

### 4. Access the Application
Open your web browser and go to [http://localhost:8000](http://localhost:8000). You can input patient variables, select algorithms, compare model risk probabilities, and clear values.
