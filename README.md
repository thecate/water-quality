# Water Quality Classificafion
In this project the water quality is analyzed and implemented machine learning models to predict potability water

## Dataset
- Source: Water Potabiliy dataset (Kaggle)
- Feature: pH, Hardness, Total dissolved solids in ppm, Chloramine in ppm, Sulfate in ppm, Coductivity in μS/cm, Organic carbon in ppm, Trihalomethanes in μg/L, Turbidity in NTU
- Target: Potability (Non Potable (0) and Potable (1))

## Methods
### Data Preprocessing
- Handling missing value
- Preprocessing with StandardScaler
- Train-test split

### Model Tested
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Maschine (SVC)
- Linear SVC
- Gradient Boosting
- XGBoost

## Model Selected
The SVC has highest F-score and most stable performance

## Model Evaluation
Cross-validation (5-fold) with F1-score as metric

## Results
- Best Model: SVC
- Accuracy: 0.61
- F1-score: 0.49
- Recall: 0.49
- Cross-validation Mean F1: 0.57

## Deployment/ App
Deployment in streamlit

## How to Run
- Install dependecies uv sync
- Run analysis: waterquality.py
- Run app: uv run streamlit run app_/app_waterquality.py


## Project Structure
water_quality/

├── app/
│   └── app_waterquality.py
├── analysis/
│   └── waterquality.py
├── data/
│   ├── raw/
│   └── water_potability_raw.csv
├── scripts/
│   └── cross_val.py
├── reports/
├── .venv/
├── pyproject.toml
├── uv.lock
├── README.md


Autor
Theresia Cate