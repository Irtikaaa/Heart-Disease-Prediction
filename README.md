# Heart Disease Prediction System (College Project)

An end-to-end Machine Learning web application built for predicting heart disease risk based on patient physiological parameters and diagnostic measurements.

---

## 📌 Project Overview & Skills Used

- **Programming Language**: Python 3.9+
- **Machine Learning & Data Science**: NumPy, Pandas, Scikit-Learn
- **Classification Algorithms**:
  1. **Logistic Regression** (Linear baseline probabilistic classification model)
  2. **Decision Tree Classifier** (Non-linear tree-based decision boundary model)
  3. **Random Forest Classifier** (Ensemble bagging method of multiple decision trees — **Best Model: ~88.5% Accuracy**)
- **Web Frontend & Backend**: Flask, HTML5, Vanilla CSS, JavaScript (Dynamic Form Presets)

---

## 📁 Project Directory Structure

```
HeartDisease/
│
├── app.py                   # Main Flask Web Application Server & Routes
├── model.py                 # Machine Learning pipeline, model training & pickle export
│
├── dataset/
│   └── heart.csv            # UCI Heart Disease Dataset (~300 records, 13 features + target)
│
├── templates/
│   ├── index.html           # Prediction form page with input tooltips & preset sample buttons
│   └── result.html          # Prediction results page with risk breakdown & confidence bar
│
├── static/
│   └── style.css            # Custom responsive CSS design system
│
└── requirements.txt         # Project dependencies for local run & deployment
```

---

## 🔬 Dataset Clinical Parameters

| Parameter | Name | Description & Scale |
|---|---|---|
| 1 | `age` | Patient Age in years |
| 2 | `sex` | Gender (1 = Male, 0 = Female) |
| 3 | `cp` | Chest Pain Type (0: Typical Angina, 1: Atypical Angina, 2: Non-anginal, 3: Asymptomatic) |
| 4 | `trestbps` | Resting Blood Pressure in mm Hg on admission |
| 5 | `chol` | Serum Cholesterol in mg/dl |
| 6 | `fbs` | Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False) |
| 7 | `restecg` | Resting Electrocardiographic Results (0: Normal, 1: ST-T wave abnormality, 2: LV hypertrophy) |
| 8 | `thalach` | Maximum Heart Rate Achieved during stress test |
| 9 | `exang` | Exercise Induced Angina (1 = Yes, 0 = No) |
| 10 | `oldpeak` | ST depression induced by exercise relative to rest |
| 11 | `slope` | Slope of peak exercise ST segment (0: Upsloping, 1: Flat, 2: Downsloping) |
| 12 | `ca` | Number of major vessels (0-4) colored by fluoroscopy |
| 13 | `thal` | Thalassemia blood defect (0: Normal, 1: Fixed Defect, 2: Reversable Defect, 3: Other) |
| **Target** | `target` | **Diagnosis (1 = Heart Disease Detected, 0 = Normal / Healthy)** |

---

## 🚀 How to Run Locally

### Step 1: Open Terminal and Navigate to Project Directory
```bash
cd HeartDisease
```

### Step 2: Create and Activate Virtual Environment (Recommended)
```bash
# On macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# On Windows Command Prompt
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train Machine Learning Models (Optional)
```bash
python model.py
```
*Note: `app.py` automatically trains the model if `.pkl` files are not found.*

### Step 5: Start the Flask Application
```bash
python app.py
```

### Step 6: Open Web Browser
Navigate to `http://127.0.0.1:5000` in your web browser.

---

## 🌐 Step-by-Step Deployment Instructions

### Option 1: Deploying on Render (Recommended & Easiest Free Cloud Hosting)

1. **Upload your code to GitHub**:
   - Create a new GitHub repository named `HeartDisease-Prediction`.
   - Push all files from `HeartDisease/` to your repository.

2. **Sign up on Render**:
   - Go to [render.com](https://render.com) and create a free account.

3. **Create a New Web Service**:
   - Click **New +** -> **Web Service**.
   - Connect your GitHub account and select your `HeartDisease-Prediction` repository.

4. **Configure Settings**:
   - **Name**: `heart-disease-prediction`
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
   - **Plan**: `Free`

5. **Deploy**:
   - Click **Create Web Service**. Render will automatically build and deploy your app.
   - Once complete, you will receive a public URL (e.g., `https://heart-disease-prediction.onrender.com`).

---

### Option 2: Deploying on PythonAnywhere

1. **Create Account**:
   - Register for a free account at [pythonanywhere.com](https://www.pythonanywhere.com).

2. **Upload Code**:
   - Go to **Files** tab and upload your files or use the Bash console to `git clone` your repository.

3. **Setup Virtual Environment & Install Dependencies**:
   - Open Bash console in PythonAnywhere:
     ```bash
     mkvirtualenv --python=/usr/bin/python3.10 heart-env
     pip install -r requirements.txt
     ```

4. **Configure Web App**:
   - Go to **Web** tab -> **Add a new web app**.
   - Select **Flask** -> **Python 3.10**.
   - Set the working directory to `/home/yourusername/HeartDisease`.
   - In WSGI configuration file, update the app import to:
     ```python
     from app import app as application
     ```
   - Click **Reload** to make your website live!

---

## 🏆 Presentation Demo Features

- **Preset Data Buttons**: Use the **"Fill Normal Sample"** or **"Fill High Risk Sample"** buttons on the home page during your viva or presentation to instantly demonstrate both outcomes without typing manually!
- **Model Comparison Table**: Highlights accuracy & F1 score comparisons between Logistic Regression, Decision Tree, and Random Forest.
