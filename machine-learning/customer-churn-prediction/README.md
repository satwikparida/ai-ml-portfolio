# Customer Churn Prediction

Predicting which accounts of a direct-to-home (DTH) TV provider are likely to leave, so that the retention team can act first.

**Result:** the best of 9 models, K-nearest neighbours, identified 78% of churners in the test set, and 97% of the accounts it flagged did churn.

[Open the notebook](notebooks/customer-churn-prediction.ipynb)

## Data

11,260 accounts with 19 columns covering tenure, payment method, service scores, complaints, customer care contact, revenue and cashback. About 17% of accounts churned. The dataset is not included in this repository.

## Approach

1. **Cleaning:** replaced invalid symbols, merged inconsistent labels (such as "F" and "Female"), filled missing values with the median or mode, and removed 318 duplicate rows.
2. **Outliers:** capped values outside 1.5 times the interquartile range.
3. **Modelling:** trained 9 classifiers on a 70/30 train/test split, with grid search for the decision tree and random forest.
4. **Evaluation:** compared recall, precision, F1 and AUC as well as accuracy. Predicting "no churn" for everyone would already be 84% accurate.

## Test results

Recall, precision and F1 are for the churn class.

| Model | Accuracy | Recall | Precision | F1 | AUC |
|---|---|---|---|---|---|
| **KNN (k=2)** | **0.96** | **0.78** | **0.97** | **0.86** | 0.96 |
| Neural network | 0.94 | 0.75 | 0.88 | 0.81 | **0.97** |
| Gradient boosting | 0.91 | 0.61 | 0.79 | 0.68 | 0.93 |
| Random forest | 0.91 | 0.55 | 0.81 | 0.66 | 0.94 |
| AdaBoost | 0.90 | 0.58 | 0.74 | 0.65 | 0.91 |
| Decision tree | 0.89 | 0.61 | 0.66 | 0.63 | 0.89 |
| Logistic regression | 0.89 | 0.48 | 0.75 | 0.58 | 0.88 |
| LDA | 0.89 | 0.46 | 0.75 | 0.57 | 0.87 |
| Naive Bayes | 0.78 | 0.72 | 0.41 | 0.52 | 0.83 |

These figures come from each model's own evaluation output. The notebook's combined summary table repeats an earlier accuracy score for some models.

## What is linked to churn

- **Short tenure:** the strongest predictor in the decision tree. Churned accounts had an average tenure of 3.5, against 11.5 for those that stayed.
- **Complaints:** 52% of churned accounts had complained in the last year, against 23% of the others.
- **Recent customer care contact:** the third most important feature in the decision tree.

This suggests focusing retention on newer accounts and on following up complaints quickly. These are associations, not proof of cause.

## Limitations and next steps

- The number of neighbours for KNN was chosen using the test set, and some preprocessing was done before the split, so the scores may be optimistic. A pipeline with cross-validation would fix both.
- KNN performing best at k=2 may mean the data contains near-duplicate accounts, which should be checked.
- The next version should choose a decision threshold based on the cost of an offer and the value of a retained customer.

## Running it

The notebook uses functions that newer library versions have removed, so [requirements.txt](requirements.txt) limits the versions. You will need your own copy of the dataset, saved as `Customer Churn Data.xlsx` in the `notebooks` folder.
