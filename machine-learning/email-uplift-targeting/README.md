# Email Uplift Targeting

Testing whether a retailer should email the customers whose behaviour the email is most likely to *change*, instead of a random group or the likeliest buyers.

**Result:** uplift targeting did not clearly win. Both emails increased purchases, but with a budget of 30% of customers, choosing them by predicted uplift did not reliably cause more purchases than the simpler policies.

[Open the notebook](notebooks/email-uplift-targeting.ipynb)

## Data

Kevin Hillstrom's public [MineThatData email experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html): 64,000 past customers, split at random into a menswear email, a womenswear email or no email, and tracked for two weeks. Each row has the customer's purchase history, area and channel, plus visits, purchases and spend.

The dataset is not included in this repository. The loader downloads it (about 4 MB) on first use, checks that the file is the expected one, and saves it to `data/`.

## Approach

1. **Balance:** checked group sizes and compared customer features across the three groups.
2. **Average effects:** compared each email with no email, using 95% confidence intervals.
3. **Policies:** compared emailing nobody, a random group, the likeliest buyers, and those with the highest predicted uplift. The last three each email 30% of customers.
4. **Fair scoring:** each customer was scored by models that never saw them. Only purchases *caused* by the email count, which the random assignment lets us estimate.

The main outcome, budget, model and definition of a clear win were set before any policy results were calculated. To win, uplift targeting had to beat both the random group and the likeliest buyers, with 95% intervals entirely above zero.

## Results

**The groups are balanced.** The largest difference in any feature is 0.014 standard deviations.

**Both emails work.** Effects are against no email, with 95% confidence intervals.

| Email | Visits (points) | Purchases (points) | Spend per customer |
|---|---|---|---|
| Menswear | +7.66 (7.00 to 8.32) | +0.68 (0.50 to 0.86) | +$0.77 (0.49 to 1.05) |
| Womenswear | +4.52 (3.89 to 5.16) | +0.31 (0.15 to 0.47) | +$0.42 (0.17 to 0.68) |

**No targeting policy stands out.** Extra purchases per 1,000 customers on the list, at a 30% budget:

| Policy | Menswear email | Womenswear email |
|---|---|---|
| Nobody | 0 | 0 |
| Random group | 2.04 (1.50 to 2.58) | 0.93 (0.45 to 1.42) |
| Likeliest buyers | 2.52 (1.33 to 3.71) | 1.21 (0.19 to 2.22) |
| Highest predicted uplift | 2.05 (1.08 to 3.01) | 1.53 (0.64 to 2.41) |
| *Uplift minus random* | 0.00 (-0.71 to 0.71) | +0.59 (-0.09 to 1.27) |
| *Uplift minus likeliest buyers* | -0.48 (-1.29 to 0.34) | +0.32 (-0.42 to 1.06) |

Other checks:

- **Visits:** uplift targeting beats a random group for both emails, but not the likeliest visitors.
- **Womenswear at larger budgets:** uplift targeting beats random at 40% and 50%, but not the likeliest buyers. This is worth testing again.
- **Different model or definition of likeliest buyers:** the verdict does not change.

## What this means

The evidence does not justify building an uplift model over a simpler ranking here. "Not clearly better" is not the same as "no better", though. Only 578 customers bought anything, so uplift targeting would have needed to beat random by about 50% (menswear) or 100% (womenswear) to be detected reliably.

## Limitations and next steps

- The intervals do not fully include the uncertainty from training the models on different customers.
- The extra checks involve many comparisons without a correction, so they are leads, not findings.
- This is one retailer in 2008, over two weeks, with no data on costs, margins or unsubscribes.
- Next: choose the best email for each customer, and work out how large a new experiment would need to be.

## Running it

```
pip install -r requirements.txt
jupyter notebook notebooks/email-uplift-targeting.ipynb
```

The notebook takes a few minutes to run. To run the tests, which check the method on simulated data where the right answer is known, use `python -m pytest`.

| File | Contents |
|---|---|
| [src/hillstrom.py](src/hillstrom.py) | Data loader |
| [src/policies.py](src/policies.py) | Balance checks, effects and policy comparison |
| [notebooks/](notebooks/email-uplift-targeting.ipynb) | The analysis |
| [tests/](tests/) | Tests |
