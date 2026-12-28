# AI & ML Portfolio

I'm Satwik Parida, a data and analytics professional with 12+ years of experience in business intelligence at Oracle Cerner, Amazon and Autodesk. I'm pursuing a Master's in Computer Science specializing in AI and ML, and I'm focused on senior data science, ML and AI roles.

This repository collects my machine learning and statistics projects.

## Projects

| Project | Business question | Result | Methods |
|---|---|---|---|
| [Email uplift targeting](machine-learning/email-uplift-targeting/) | Who should get a marketing email when the budget is limited? | Both emails increased purchases in a 64,000-customer experiment, but uplift targeting did not clearly beat simpler policies. | Randomized experiment, confidence intervals, uplift modelling, cross-fitting |
| [Customer churn prediction](machine-learning/customer-churn-prediction/) | Which accounts are likely to leave? | Compared 9 models. The best (KNN) caught 78% of churners in the test set with 97% precision. | Classification, ensembles, neural network |
| [Bank segmentation and insurance claims](machine-learning/bank-segmentation-and-insurance-claims/) | Which customer segments should get which offers? Which policies will lead to a claim? | Found 3 spending segments. Random forest predicted claims with a test AUC of 0.80. | K-means, hierarchical clustering, decision tree, random forest |
| [Business statistics analysis](statistics/business-statistics-analysis/) | Do products meet the moisture limit? How does spending vary by region and channel? | Evidence that shingle B is under the limit, but not enough to say the same for shingle A. | Hypothesis testing, probability, descriptive statistics |

## Tools

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Jupyter

## About these projects

The churn, segmentation and business statistics projects are from my postgraduate data science coursework. Each project's README covers the approach, the results and the limitations. The datasets are not included.
