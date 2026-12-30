# Does personalizing marketing emails increase revenue?

**Sending an email increased revenue. The extra gain from personalization remains uncertain.** In Hillstrom's randomized experiment, sending everyone the same email increased estimated two-week revenue by USD 0.703 per customer compared with sending no email. Personalizing the choice of email added an estimated USD 0.042 per customer.

[Notebook with results](research.ipynb) · [Policy estimates](results/policies.csv) · [Policy comparisons](results/contrasts.csv) · [Kaggle dataset](https://www.kaggle.com/datasets/bofulee/kevin-hillstrom-minethatdata-e-mailanalytics)

![Estimated revenue per customer and 95% confidence intervals for three differences between email policies](results/comparison.png)

## Which email would I send?

If I had to choose one email for everyone in this experiment, I would use the men's merchandise offer. It produced the highest average revenue in the training sample. The labels "men's" and "women's" describe the products in each email. The personalized policy needs further testing before it can justify replacing this fixed policy.

| Comparison on 32,000 held-out customers | Two-week revenue difference per customer (USD) | 95% confidence interval (USD) |
|---|---:|---:|
| Personalized policy minus fixed policy | +0.042 | −0.157 to +0.241 |
| Personalized policy minus no email | +0.745 | +0.313 to +1.177 |
| Fixed policy minus no email | +0.703 | +0.274 to +1.132 |

The first row is the primary comparison. I calculated each customer's estimated contribution under both policies and used the paired differences to compute the standard error. Inverse probability weighting gave a similar estimate of +0.050 USD per customer, with a 95% interval of −0.149 to +0.249. Both intervals allow for a loss or a gain.

## Study design

1. **Random assignment.** Each of 64,000 customers had a one-third chance of receiving no email, the men's offer, or the women's offer. The outcome was spending over the next two weeks. The [full-sample group averages](results/arms.csv) describe observed spending by assignment. The table above estimates policy differences on a separate evaluation sample.
2. **Training and evaluation.** I split customers equally between training and evaluation with random seed `20261230`. The models used purchase recency, prior spending, product categories, area type, new customer status, and channel. I excluded visits, conversions, and spending after the campaign from the targeting inputs.
3. **Policy selection.** For each group, I fit a logistic regression for purchase probability and a gamma regression for spending conditional on purchase. Their product estimates expected revenue. The fixed policy chose the action with the highest average training revenue. The personalized policy chose the action with the highest predicted revenue for each customer. Both policies could choose no email.
4. **Policy evaluation.** The doubly robust estimator starts with each customer's predicted revenue for the action the policy selects. When the randomized assignment matches that action, it adds the observed prediction error divided by the assignment probability. Averaging these contributions estimates revenue per customer. Each 95% confidence interval uses a normal approximation, treats the trained policies as fixed, and assumes independent evaluation customers.

## Sensitivity and limitations

The personalized policy sent email to 99.53% of customers. Most of the personalization involved choosing which offer to send. At [assumed costs of USD 0.01, 0.05, 0.10, and 0.25 per email](results/sensitivity.csv), every confidence interval for the primary comparison included zero. Estimating net profit would require data on margins and the long-term effects of unsubscribing.

Purchases were rare, and the analysis used a single training split. The results of this 2008 campaign may differ for today's customers. A follow-up experiment could randomly assign a new sample to the fixed or personalized policy and measure both contribution margin and unsubscribe rates.

## Reproduce the results

On December 30, 2026, I cleared the saved outputs and ran [the notebook](research.ipynb) on a Kaggle CPU with Hillstrom v1. The estimated revenue difference between the personalized and fixed policies was +0.0421 USD per customer, with a 95% confidence interval of −0.1566 to +0.2408. All three values matched the local run to four decimal places.

### Run locally

Install Python 3.12 and `curl`. Run these commands from the [repository root](https://github.com/sunlee334/kaggle-hillstrom-email-policy).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -W error
python reproduce.py
python build_notebook.py
```

- [inputs.py](inputs.py) reads only the required files from the public Kaggle archive `bofulee/kevin-hillstrom-minethatdata-e-mailanalytics` v1 and verifies their SHA-256 checksums. If you already have the original ZIP, place it at `data/raw.zip`. Git excludes the raw archive and individual records.
- [study.py](study.py) defines the analysis and policy comparisons. [reproduce.py](reproduce.py) regenerates the aggregate CSV files and chart. [build_notebook.py](build_notebook.py) combines the code and commentary in one notebook and runs every cell. The last digits may vary across operating systems and numerical libraries.

### Run on Kaggle

Use **Add Input** to attach the original dataset, import [research.ipynb](research.ipynb), and select **Run All**. The notebook runs on a CPU with internet access disabled.

## Sources

Kevin Hillstrom, [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/), 2008. The [Kaggle dataset](https://www.kaggle.com/datasets/bofulee/kevin-hillstrom-minethatdata-e-mailanalytics) comes from bofulee. [Hillstrom's analysis](https://blog.minethatdata.com/2008/05/best-answer-e-mail-analytics-challenge.html) explains the original experiment.
