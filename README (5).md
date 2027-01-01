# Feature Selection on the Breast Cancer Wisconsin Dataset

Comparing feature selection methods to see whether a Random Forest can classify tumours as malignant or benign with fewer features.

## Objective
Reduce the number of input features while keeping classification performance.

## Dataset
Breast Cancer Wisconsin (Diagnostic), loaded with `sklearn.datasets.load_breast_cancer`: 569 samples, 30 numeric features, 2 classes. The split is 80/20, stratified, with `random_state=1234` (455 train, 114 test).

## Methods
1. Baseline: Random Forest on all features
2. `SelectFromModel` with a Random Forest
3. Recursive Feature Elimination (RFE) with a Random Forest
4. RFE with Gradient Boosting, then a Random Forest classifier
5. Search over 1 to 30 features using RFE with Gradient Boosting

## Results

| Method | Features | Accuracy | Precision | Recall |
|---|---|---|---|---|
| Baseline | 30 | 96.49% | 94.74% | 100.00% |
| SelectFromModel | 10 | 96.49% | 95.95% | 98.61% |
| RFE (Random Forest) | 21 | 97.37% | 96.00% | 100.00% |
| RFE (Gradient Boosting) | 15 | 97.37% | 96.00% | 100.00% |
| Best from search* | 18 | 97.37% | 97.47% | 97.37% |

Precision and recall are for the benign class (label 1), except in the last row, which uses weighted averages.

## Key Takeaways
- SelectFromModel matched the baseline accuracy with one third of the features.
- The RFE models classified one more test sample correctly than the baseline. This is too small a difference to show a real improvement.

## Limitations
\*The best feature count was chosen using the test set, so that score is optimistic. Cross-validation on the training data would give a fairer estimate.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Feature_Engineering.ipynb
```

## Tech Stack
Python, pandas, scikit-learn, Jupyter Notebook
