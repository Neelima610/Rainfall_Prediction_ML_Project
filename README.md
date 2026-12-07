# Rainfall Prediction Using Machine Learning

A complete beginner-friendly machine learning classification project that predicts whether it will rain tomorrow using historical weather observations.

## Project description

This project uses the **Rain in Australia (weatherAUS)** dataset to predict the `RainTomorrow` target (`Yes` or `No`). Weather attributes include temperature, humidity, atmospheric pressure, wind, cloud cover, rainfall, and location.

A scikit-learn pipeline handles missing values and categorical encoding before training a **Random Forest Classifier**. The notebook explores the data, trains and evaluates the model, and saves the complete pipeline. A **Streamlit** application lets users enter weather details and view the predicted outcome and estimated probability of rain.

**Problem type:** Supervised Learning – Binary Classification  
**Algorithm:** Random Forest Classifier  
**Target column:** `RainTomorrow`  
**Interface:** Streamlit

> Educational project only. It is not an official meteorological forecasting service.

## Dataset

Download `weatherAUS.csv` from [Rain in Australia – Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) and place it in the project root, next to `app.py`.

The `RISK_MM` column is excluded because it contains next-day rainfall amount and would leak information about the target.

## Project structure

```text
Rainfall_Prediction_GitHub_Project/
├── notebooks/
│   └── Rainfall_Prediction_ML_Project.ipynb
├── models/
│   └── .gitkeep
├── app.py
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

The dataset and generated model are not included in Git. The notebook creates `models/rainfall_prediction_model.joblib`.

## Installation

```bash
git clone <your-repository-url>
cd Rainfall_Prediction_GitHub_Project
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install -r requirements.txt
```

## Train the model

1. Download `weatherAUS.csv` from Kaggle into the project root.
2. Open `notebooks/Rainfall_Prediction_ML_Project.ipynb` in Jupyter.
3. Run all cells from top to bottom.
4. The trained pipeline will be saved in the `models` folder.

## Run the Streamlit app

From the project root, run:

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Machine learning workflow

1. Load and inspect the dataset.
2. Check duplicates and missing values.
3. Remove duplicates and exclude target leakage columns.
4. Explore rainfall distribution and numeric feature correlations.
5. Split the data into training and testing sets.
6. Impute missing values and one-hot encode categorical variables.
7. Train a Random Forest classifier.
8. Evaluate using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
9. Save the complete preprocessing and prediction pipeline.
10. Use Streamlit to make predictions from weather inputs.

## Evaluation

The notebook prints actual accuracy, ROC-AUC, and classification metrics and displays a confusion matrix and ROC curve. Run the notebook to generate scores for your copy of the dataset; no unverified performance score is claimed here.

## GitHub upload

Create a new empty repository on GitHub. From this project directory, run:

```bash
git init
git add .
git commit -m "Add rainfall prediction ML project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repository-name>.git
git push -u origin main
```

Replace the URL with your own GitHub repository URL.

## Resume / GitHub short description

**Rainfall Prediction using Machine Learning:** Built a binary classification model using historical Australian weather data to predict next-day rainfall. Developed a scikit-learn preprocessing and Random Forest pipeline, evaluated performance using classification metrics and ROC-AUC, and created an interactive Streamlit application for predictions.

## Skills demonstrated

Python, Pandas, NumPy, Matplotlib, Seaborn, Data Cleaning, Exploratory Data Analysis, Missing Value Imputation, One-Hot Encoding, Scikit-learn, Random Forest, Classification Metrics, Model Persistence, Streamlit, Git, and GitHub.
