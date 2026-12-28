# Bank Customer Segmentation and Insurance Claim Prediction

Two business problems in one notebook: grouping credit card customers for targeted offers, and predicting which travel insurance policies will lead to a claim.

**Result:** three customer segments, and a random forest that predicts claims with a test AUC of 0.80.

[Open the notebook](notebooks/bank-segmentation-and-insurance-claims.ipynb)

## Part 1: Customer segmentation

**Data:** 210 customers and 7 measures of credit card use, with no missing values. All features were standardized before clustering.

**Approach:** hierarchical clustering (Ward linkage) and K-means, compared using the elbow method and silhouette scores.

The final profiles use three clusters. Two clusters scored higher on silhouette (0.47 against 0.40), so the three groups overlap more, but they separate out a middle segment.

| Segment | Customers | Average spending | Average credit limit | Possible use |
|---|---|---|---|---|
| High spenders | 67 | 18.5 | 3.70 | Premium rewards and higher limits |
| Medium spenders | 71 | 14.4 | 3.26 | Offers that encourage more card use |
| Low spenders | 72 | 11.9 | 2.85 | Basic offers and spending incentives |

Values are in the dataset's own scaled units.

## Part 2: Insurance claim prediction

**Data:** 3,000 travel insurance policies, or 2,861 after removing duplicates. About 32% had a claim.

**Approach:** decision tree and random forest tuned with grid search, plus a neural network, on a 70/30 train/test split.

Test results, with recall, precision and F1 for the claim class:

| Model | Accuracy | Recall | Precision | F1 | AUC |
|---|---|---|---|---|---|
| **Random forest** | **0.77** | 0.58 | **0.69** | **0.63** | **0.80** |
| Decision tree | 0.76 | **0.61** | 0.66 | **0.63** | 0.78 |
| Neural network | 0.75 | 0.53 | 0.65 | 0.59 | See below |

The agency that sold the policy was the most important feature in both tree models, followed by the sales value. The insurer could start by reviewing claim patterns by agency.

## Limitations and next steps

- The neural network's AUC in the notebook (0.71) was calculated on unscaled data, although the model was trained on scaled data. It is left out here because it is not a valid comparison.
- Even the best model misses about 4 in 10 claims. Adjusting the decision threshold or class weights could improve recall.
- The segmentation uses a small sample and should be checked on more customers.

## Running it

Install the packages in [requirements.txt](requirements.txt). The datasets are not included. The notebook expects `bank_marketing_part1_Data-1.csv` and `insurance_part2_data-2.csv` in the `notebooks` folder.
