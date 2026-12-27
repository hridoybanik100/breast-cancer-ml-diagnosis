# Predicting breast tumour diagnosis with machine learning

Course assignments from the Data Science certificate course on Ostad (2023).

## Data
Breast Cancer Wisconsin (Diagnostic) dataset, UCI Machine Learning Repository.
569 tumour samples, 10 measurements of cell nuclei each (size, texture, shape, etc.),
labelled benign (B) or malignant (M).

## Notebooks
**01_KNN_breast_cancer.ipynb**
- Checked for missing values and scaled the features with StandardScaler
- Trained a k-nearest neighbours model (k=1), tested on 33% of the data
- Accuracy 93%. Confusion matrix showed 6 of 67 malignant tumours predicted as benign

**02_SVM_vs_KNN_breast_cancer.ipynb**
- Based on the course SVM notebook. I tried different SVM settings
- Linear SVM (C=30): 95.9% accuracy
- KNN (k=7) on the same test set: 91.8% accuracy

## What I learned
Accuracy alone is not enough in diagnosis. The type of error matters,
because a missed malignant tumour is far more serious than a false alarm.

## Tools
Python, pandas, NumPy, scikit-learn, Jupyter
