# Breast Cancer Diagnosis with Machine Learning (KNN)

This is my K-nearest neighbors (KNN) assignment from the Ostad Data Science course (2023). The model predicts whether a breast tumor is benign or malignant based on cell measurements.

The repo also has the teacher's class demo, which compared KNN with a support vector machine (SVM) on the same data. I kept it here because it shaped what I learned. It is clearly labelled as the teacher's work.

## The data

- **Source:** [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository
- **Size:** 569 tumor samples, each labelled benign (B) or malignant (M)

| File | What it is | Used in |
|---|---|---|
| `Breast_Cancer_Diagnostic.csv` | The full dataset | My KNN assignment |
| `Breast_Cancer_Diagnostic2.csv` | The same samples with only the 10 mean measurements | The teacher's demo |

## Notebooks

### 1. `KNN_assignment_breast_cancer.ipynb` (my assignment)

The teacher provided the data file and the questions. I wrote the code to answer each one.

**What I did**
1. Kept the 10 mean measurements and checked for missing values
2. Scaled the features with `StandardScaler`, because KNN works with distances
3. Split the data, keeping 33% (188 samples) for testing
4. Trained a KNN model with k = 1 and tested it

**Result: 93% accuracy**

| | Predicted benign | Predicted malignant |
|---|---|---|
| **Actually benign (121)** | 114 | 7 |
| **Actually malignant (67)** | 6 | 61 |

The model missed 6 of the 67 malignant tumors, calling them benign.

### 2. `Class_demo_SVM_vs_KNN.ipynb` (the teacher's class demo)

The teacher showed this in the next class to compare two models on the same 171 test samples.

| Model | Accuracy |
|---|---|
| Linear SVM | 95.9% |
| KNN (k = 7) | 91.8% |

## What I learned

- **Accuracy alone is not enough in diagnosis.** The type of mistake matters. A missed malignant tumor is far more serious than a false alarm, so the confusion matrix tells you more than one accuracy number.

- **Compare models on the same test data.** My 93% and the demo's 91.8% for KNN came from different splits and settings, so you can't compare them directly.

- **Scaling matters** for distance-based models like KNN.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter
