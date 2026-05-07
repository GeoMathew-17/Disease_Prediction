# Disease Prediction System Using Machine Learning

## Overview

This project is a Machine Learning-based Disease Prediction System developed using Python and various classification algorithms. The main objective of this project is to analyze patient health-related data and predict diseases based on symptoms and medical attributes.

The project includes:

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Feature encoding
* Training multiple machine learning models
* Model comparison
* Disease prediction using new patient data
* Accuracy evaluation and confusion matrix analysis

The notebook demonstrates the complete workflow of a machine learning pipeline from data loading to prediction.

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

# Dataset Information

The dataset contains patient-related medical information used to predict diseases.

## Features Used

* Age
* Gender
* Fever
* Cough
* Headache
* Fatigue
* Blood Pressure
* Sugar Level
* Cholesterol Level
* Other medical indicators

## Target Variable

* Disease

---

# Project Workflow

## 1. Data Collection

The dataset is loaded using Pandas from a CSV file.

```python
import pandas as pd

df = pd.read_csv('disease_prediction_dataset.csv')
```

---

## 2. Data Preprocessing

The preprocessing stage includes:

* Handling missing values
* Forward filling missing data
* Feature selection
* Converting categorical data into numerical format using one-hot encoding

```python
df.ffill(inplace=True)
X = pd.get_dummies(X)
```

---

## 3. Exploratory Data Analysis (EDA)

Several visualizations are created to understand the dataset.

### Visualizations Included

* Disease distribution
* Age distribution histogram
* Correlation heatmap

Libraries used:

```python
import matplotlib.pyplot as plt
import seaborn as sns
```

---

## 4. Machine Learning Models Used

The following machine learning algorithms are implemented and compared:

### Logistic Regression

Used for linear classification problems.

### Decision Tree Classifier

Used to create a tree-based prediction model.

### Random Forest Classifier

An ensemble learning method that improves prediction accuracy.

### Naive Bayes

A probabilistic classification algorithm.

### Support Vector Machine (SVM)

Used for high-dimensional classification problems.

---

# Model Training

The dataset is divided into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

# Model Evaluation

The models are evaluated using:

* Accuracy Score
* Confusion Matrix

Example:

```python
from sklearn.metrics import accuracy_score

print("Accuracy:", accuracy_score(y_test, y_pred))
```

---

# Best Performing Model

Random Forest Classifier is used as the primary prediction model because of its better performance and robustness compared to other algorithms.

---

# Disease Prediction

The trained model can predict diseases for new patient data.

Example:

```python
new_data = pd.DataFrame([
    [63, 'Male', 0, 1, 1, 0, 'High', 'Normal', 'Normal', 'None']
], columns=[
    'Age','Gender','Fever','Cough','Headache','Fatigue',
    'Blood_Pressure','Sugar_Level','Cholesterol_Level','Allergy'
])
```

---

# Results

The project successfully:

* Processes medical datasets
* Trains multiple ML models
* Compares model performances
* Predicts diseases using patient information
* Visualizes important dataset insights

---

# Project Structure

```bash
Disease-Prediction/
│
├── Disease_Prediction.ipynb
├── disease_prediction_dataset.csv
├── README.md
└── requirements.txt
```

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/your-username/Disease-Prediction.git
```

## Navigate to Project Folder

```bash
cd Disease-Prediction
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Requirements

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

# How to Run

1. Open Jupyter Notebook
2. Run all cells in `Disease_Prediction.ipynb`
3. Train the models
4. Test predictions using new patient data

---

# Future Improvements

* Add Deep Learning models
* Improve dataset quality
* Deploy using Flask or Streamlit
* Create a web-based disease prediction system
* Add real-time prediction support
* Improve model accuracy using hyperparameter tuning

---

# Applications

* Healthcare analytics
* Disease diagnosis assistance
* Medical research
* Predictive healthcare systems
* Hospital management systems

---

# Conclusion

This project demonstrates how machine learning can be applied in healthcare to predict diseases efficiently using patient medical data. Multiple classification algorithms are implemented and compared to identify the best-performing model.

The project also highlights the importance of preprocessing, visualization, and evaluation in building accurate predictive systems.

---

# Author

Geo Mathew

---

# License

This project is created for educational and learning purposes.
