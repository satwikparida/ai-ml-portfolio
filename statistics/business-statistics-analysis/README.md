# Business Statistics Analysis

Three short analyses that use statistics to answer business questions in wholesale, education and manufacturing.

[Open the notebook](notebooks/business-statistics-analysis.ipynb) | [Read the business report (PDF)](reports/business-report.pdf)

## 1. Wholesale customer spending

**Question:** how does annual spending by 440 large retailers vary by region, channel and product?

- The Hotel channel spent more in total (8.0M against 6.6M for Retail), but it has about twice as many customers. The average Retail customer spent more (46,619 against 26,844).
- Delicatessen spending varied the most relative to its average (coefficient of variation 1.85), and Fresh varied the least (1.05).
- Every product category is strongly right-skewed, so a few very large buyers pull the averages up.

## 2. University student survey

**Question:** what do 62 survey responses show about students' majors, employment and plans?

- Leaving out undecided students, 17 of 20 men answered "Yes" to graduate intention, against 11 of 20 women.
- 27% of students had a GPA below 3.0.

## 3. Asphalt shingle quality

**Question:** is the average moisture content below the limit of 0.35 pounds per 100 square feet?

| Test | p-value | Conclusion at the 5% level |
|---|---|---|
| Shingle A is below 0.35 | 0.075 | Not enough evidence |
| Shingle B is below 0.35 | 0.002 | Evidence that it is below the limit |
| A and B have different averages | 0.202 | No significant difference found |

**In practice:** B meets the limit on this evidence. A needs more samples before the company can make the same claim.

## Limitations

- The notebook checks for normality by comparing the mean, median and mode. A Shapiro-Wilk test or Q-Q plot would be more reliable.
- Finding no significant difference between A and B does not prove that their averages are equal.

## Running it

Install the packages in [requirements.txt](requirements.txt). The datasets are not included. The notebook expects `Wholesale Customer.csv`, `Survey.csv` and `A & B shingles.csv`, and the folder path near the top needs changing to match your computer.
