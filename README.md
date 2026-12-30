# Does personalizing marketing emails increase revenue?

**With 8,000 emails to send, I would keep past spending as the benchmark.** Ranking by predicted gain and personalizing offers produced lower estimated revenue in nine of ten overlapping splits of Hillstrom's randomized experiment.

[Notebook with results](research.ipynb) · [Past spending vs. predicted gain](results/history.csv) · [Policy estimates](results/policies.csv) · [Policy comparisons](results/contrasts.csv) · [Kaggle dataset](https://www.kaggle.com/datasets/bofulee/kevin-hillstrom-minethatdata-e-mailanalytics)

## Can a model beat mailing the top spenders?

At 25% reach, the policy that ranked customers by predicted gain and chose their offers earned an estimated **0.247 USD less per eligible customer** than mailing the top past spenders one common offer. The paired 95% interval was −0.469 to −0.025 USD. A second estimator, inverse probability weighting, gave −0.240 USD.

![At the same reach, the personalized campaign earned an estimated 0.935 USD per eligible customer versus 1.182 for the past-spending rule. Both estimators favored the simpler rule in nine splits.](results/history.png)

| Who receives one of the 8,000 emails? | Common offer | Personalized offer |
|---|---:|---:|
| Highest spending before the campaign | 1.182 | 1.207 |
| Highest predicted gain over no email | 0.871 | 0.935 |

Each cell is a doubly robust estimate in USD across all 32,000 eligible customers. Both rankings keep the evaluation roster order for ties. The common offer is the best email in training. The two mailing lists shared 4,034 recipients. The two policies would change the contact decision for 7,932 customers and switch offers for 81 others.

**Which decision mattered?** Averaging the change down each column gives −0.292 USD for the ranking. Averaging across each row gives +0.044 USD for the offer. The two contributions sum to the joint change before rounding. These are descriptive components. The interval applies to the joint change and conditions on the fitted rules and roster.

The [paired results](results/history.csv) favor the past-spending benchmark in nine of ten overlapping splits. This follow-up reuses the same holdout, and its pointwise interval omits the uncertainty of training a new ranking. I would retain past spending as the benchmark for a fresh randomized comparison. The [study plan](openspec/changes/archive/2026-12-30-compare-spend-targeting/design.md) records the comparison and decision criterion.

## What happens without a contact limit?

Sending everyone the same email increased estimated two-week revenue by 0.703 USD per customer compared with sending no email. Personalizing the choice of email added an estimated 0.042 USD per customer.

![Estimated revenue per customer and 95% confidence intervals for three differences between email policies](results/comparison.png)

### Which email would I send?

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

## What if only 8,000 customers can receive an email?

The original policy emails 99.53% of the evaluation sample. A limited campaign needs a different comparison. At 25% reach, the personalized campaign earned an estimated **0.013 USD less per eligible customer** than sending the best training offer to 8,000 randomly selected customers. The adjusted interval includes both a loss and a gain.

![The estimated revenue differences at five equal send counts all have intervals that cross zero. Recipient selection and offer choice nearly cancel at 25% reach.](results/budgets.png)

| Reach | Emails | Recipient selection | Offer choice | Total change | Adjusted 95% interval |
|---:|---:|---:|---:|---:|---:|
| 10% | 3,200 | +0.062 | −0.005 | +0.057 | −0.175 to +0.289 |
| 25% | 8,000 | −0.076 | +0.063 | −0.013 | −0.290 to +0.264 |
| 50% | 16,000 | −0.016 | +0.069 | +0.053 | −0.264 to +0.370 |
| 75% | 24,000 | −0.067 | +0.002 | −0.065 | −0.396 to +0.266 |
| 100% | 32,000 | 0.000 | +0.031 | +0.031 | −0.225 to +0.287 |

All amounts are differences in two-week revenue in USD per **eligible** customer. The comparison holds the mailing list size fixed within each row. Discounts, margins, and unsubscribe costs are unavailable.

1. **Random recipients.** Use the best email offer in training. Average over uniform random lists by weighting the offer and no-contact scores by the contact fraction and its complement.
2. **Ranked recipients.** Keep that offer. Select the customers with the largest predicted gain from their better offer over no email. Ties retain the input order. The difference from the first step measures recipient selection.
3. **Personalized offers.** Keep the same recipients and use their better predicted offer. The difference from the second step measures offer choice. At full reach the policy sends everyone an email, even if both offers look worse than no contact.

The [paired estimates](results/budgets.csv) use the [doubly robust estimator](https://arxiv.org/abs/1103.4601) and report IPW as a check. The approximate 95% simultaneous intervals apply a Bonferroni adjustment to the five total differences within each estimator. They condition on the fitted ranking and evaluation roster. The component columns give point estimates. The [capacity checks](checks/README.md) cover rounding and roster bounds.

In [ten overlapping training splits](results/splits.csv), the unrestricted difference ranged from −0.155 to +0.096 USD. The 25% difference ranged from −0.093 to +0.156 USD. Each was positive in five splits. These are descriptive sensitivity checks on the same customers. A new randomized evaluation would be needed to choose a budget on this evidence.

## Sensitivity and limitations

The personalized policy sent email to 99.53% of customers. Most of the personalization involved choosing which offer to send. At [assumed costs of USD 0.01, 0.05, 0.10, and 0.25 per email](results/sensitivity.csv), every confidence interval for the primary comparison included zero. Estimating net profit would require data on margins and the long-term effects of unsubscribing.

Purchases were rare. The primary estimate uses one training split, and the ten sensitivity checks reuse customers. The results of this 2008 campaign may differ for today's customers. A follow-up experiment could randomly assign a new sample to the fixed or personalized policy and measure both contribution margin and unsubscribe rates.

## Reproduce the results

On December 30, 2026, I cleared the saved outputs and ran [the notebook](research.ipynb) on a Kaggle CPU with Hillstrom v1. The estimated revenue difference between the personalized and fixed policies was +0.0421 USD per customer, with a 95% confidence interval of −0.1566 to +0.2408. All three values matched the local run to four decimal places.

I ran the expanded notebook on a Kaggle CPU with the same data. At 25% reach, recipient selection contributed −0.07634 USD and offer choice contributed +0.06329 USD per eligible customer. The total was −0.01305 USD, with an adjusted interval of −0.28978 to +0.26368. All five values matched the local [budget estimates](results/budgets.csv) to five decimal places.

The third Kaggle CPU run reproduced the comparison with past spending. The paired change was −0.24725 USD per eligible customer, with a pointwise 95% interval of −0.46934 to −0.02517. The inverse probability estimate was −0.23986 USD, with an interval of −0.46273 to −0.01699. Both estimates and all four bounds matched [the local run](results/history.csv) to five decimal places.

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
- [study.py](study.py) defines the analysis and policy comparisons. [reproduce.py](reproduce.py) regenerates the aggregate CSV files and all three charts. [build_notebook.py](build_notebook.py) combines the code and commentary in one notebook and runs every cell. The last digits may vary across operating systems and numerical libraries.

### Run on Kaggle

Use **Add Input** to attach the original dataset, import [research.ipynb](research.ipynb), and select **Run All**. The notebook runs on a CPU with internet access disabled.

## Sources

Kevin Hillstrom, [MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/), 2008. The [Kaggle dataset](https://www.kaggle.com/datasets/bofulee/kevin-hillstrom-minethatdata-e-mailanalytics) comes from bofulee. [Hillstrom's analysis](https://blog.minethatdata.com/2008/05/best-answer-e-mail-analytics-challenge.html) explains the original experiment.
