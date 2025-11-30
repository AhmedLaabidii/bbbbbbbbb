# Mario Hack – Intelligent Stroke Prediction System

## Project Description
A production-ready machine learning system for predicting stroke risk, designed for clinical use and hackathon judging. The system is built to comply with the official Functional & Technical Specifications PDF.

## Dataset Description
- The dataset (`data/stroke.csv`) contains patient records with features:
  - Gender, Age, Residence, Marital Status, Glucose, BMI, Hypertension, Heart Disease, Smoking Status
- The target column is `stroke` (1 = stroke, 0 = no stroke).

## Preprocessing Steps (per PDF)
- Trim whitespace in categorical columns
- Impute missing BMI and glucose with median
- Impute missing categoricals with "Unknown"
- Remove duplicates
- Encode categoricals with OneHotEncoder
- Handle class imbalance using scale_pos_weight

## How to Run
### Train the Model
```powershell
pip install -r requirements.txt
python train.py
```
### Start the Web App
```powershell
streamlit run app.py
```

## Smart Prediction Explanation
- Predicts stroke risk (0–100%) in under 1 second
- Displays risk badge (Green/Orange/Red) and key aggravating factors
- Handles missing values automatically
- Uses adaptive thresholding (Youden’s J statistic)

## Innovation Notes
- Focus on AUC-ROC for robust evaluation
- Class imbalance handled via scale_pos_weight
- SHAP feature importance for clinical interpretability

## Folder Structure
```
hackathon/
│── train.py
│── preprocessing.py
│── app.py
│── utils.py
│── model/
│     └── pipeline.joblib
│── data/
│     └── stroke.csv
│── notebook/
│     └── stroke_training.ipynb
│── requirements.txt
│── README.md
```

## Screenshots
- [Placeholder for app UI screenshot]
- [Placeholder for ROC curve]

## Team Names
- [Add your team members here]

## Important Notes for Judges
- All code and logic strictly follow the official PDF specification.
- Model performance is measured by AUC-ROC and robust handling of class imbalance.
