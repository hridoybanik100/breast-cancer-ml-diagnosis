# Predicting breast tumor diagnosis with machine learning

Coursework from the Data Science certificate program on Ostad (2023).

## Data
Breast Cancer Wisconsin (Diagnostic) dataset, UCI Machine Learning Repository.
569 tumor samples, labelled benign (B) or malignant (M).
- `Breast_Cancer_Diagnostic.csv`: full dataset (used in my KNN assignment)
- `Breast_Cancer_Diagnostic2.csv`: the same samples with only the 10 mean measurements (used in the class SVM notebook)

## Notebooks
**KNN Assignment.ipynb** (my assignment)
- The teacher provided the file and questions. I wrote the code to answer each one.
- Kept the 10 mean measurements, checked for missing values, and scaled the features with StandardScaler
- Trained a k-nearest neighbors model (k=1), tested on 33% of the data
- Accuracy 93%. The confusion matrix showed 6 of 67 malignant tumors predicted as benign

**Cancer_prediction_using_SVMs.ipynb** (class demonstration by the teacher)
- Shown in the next class to compare models on the same data
- Linear SVM: 95.9% accuracy. KNN (k=7) on the same 171 test samples: 91.8%

## What I learned
Accuracy alone is not enough in diagnosis. The type of error matters,
because a missed malignant tumor is far more serious than a false alarm.
Models must be tested on the same data to compare them fairly.

## Tools
Python, pandas, NumPy, scikit-learn, Jupyter
