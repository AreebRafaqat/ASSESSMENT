# Northstar Connect — 90-Day Revenue, Churn Risk and Customer Segmentation

**gen ai first assignment**
Submitted by: Areeb Rafaqat 

---

## 1. Executive Summary

Northstar Connect supplied a 1,000,000-row customer snapshot assembled from several operational systems and
asked three connected questions: can 90-day revenue be forecast, can customers at risk of leaving be
identified and contacted economically, and do useful customer segments exist.

**Revenue can be forecast well enough for planning.** A Random Forest predicts 90-day revenue with a mean
absolute error of £11.33 against a mean of £113.49 — about 10% — and a 63% improvement on predicting the
average. The forecast is suitable for portfolio planning rather than for individual customer decisions.

**Churn can be ranked, and a retention campaign is profitable.** A tuned Random Forest operating at a
probability threshold of 0.70 was evaluated once on a held-out test set of 100,000 customers. It contacts
5.57% of the base, reaches 2,359 genuine churners, and returns an expected net value of **£19,651** — about
**£197,000 per 90-day cycle** across the full customer base, at £3.53 per contact.

**Churn is a service problem, not a pricing problem.** This conclusion is reached twice by independent
routes. In the supervised model, `satisfaction_score` is the strongest feature and three of the four leading
features measure service experience. In the unsupervised segmentation, the only segment with elevated churn
(23.01%, against an overall rate of 9.92%) is defined by service problems and low satisfaction rather than by
what customers pay or use. The three commercially distinct segments all churn within a 1.4-percentage-point
band.

The largest single risk to the recommendation is that the 30% retention success rate is a business
assumption that cannot be verified from this data. At a 15% save rate the campaign would lose money at every
threshold tested.

---

## 2. Business Problem and Success Criteria

Northstar Connect is a UK residential connectivity provider. Retention contacts cost £6 each, a successful
save is worth £75, an estimated 30% of contacted would-be churners are retained, and the team can contact at
most 10% of customers. The deliverable is therefore not a churn prediction in the abstract but a ranked list
with a defensible cut-off and a value in pounds.

| Business question | ML problem | Target |
|---|---|---|
| 90-day revenue per customer | Supervised regression | `revenue_next_90d_gbp` |
| Risk of leaving within 90 days | Supervised binary classification | `churned_next_90d` |
| Which customer segments exist | Unsupervised clustering | none |

**Success metrics.** For regression, MAE as the headline (an error in pounds that a manager can act on), with
RMSE to expose large errors and R² for explained variation.

For classification, accuracy was explicitly rejected. Only 9.92% of customers churn, so predicting that
nobody churns scores 90.08% accuracy while identifying nobody. The model is judged on recall, precision, F1
and ROC-AUC, and ultimately on expected net campaign value.

**Stakeholders.** Head of Customer Retention (risk ranking and threshold), Commercial Planning Manager
(revenue estimate with an error range), Customer Experience Director (evidence linking service to
behaviour), CRM Campaign Team (interpretable segments), Data / AI Team (a reproducible workflow).

---

## 3. Data Understanding and Quality Findings

All counts below are from the complete 1,000,000-row dataset.

| Issue | Where | Count |
|---|---|---:|
| Exact duplicate rows | whole table | 5,000 |
| Inconsistent labels | `region` (15 labels for 11 regions) | ~4,006 rows |
| Inconsistent labels | `plan_tier` (6 labels for 3 tiers) | ~4,991 rows |
| Inconsistent labels | `payment_method` (8 labels for 4 methods) | ~2,993 rows |
| Impossible ages | `age` — 114 under 18, 131 over 100 | 245 |
| Missing values | 6 columns, worst `satisfaction_score` at 2.51% | — |
| Missing with a business rule | `contract_remaining_months` | 6,981 |

Three findings shaped later decisions.

**The impossible ages are placeholders, not typing errors.** The ten lowest ages are all exactly 0 and the
ten highest all exactly 149. Genuine mistakes would be scattered. They were therefore treated as unknown
values and imputed rather than capped as outliers.

**The duplicate count is identical across three measures** — whole rows, `record_id` and `customer_id` all
show exactly 5,000. Combined with the finding that every customer appears on exactly one snapshot date, this
confirms they are copy-paste duplicates rather than legitimate repeated observations.

**Time is not a factor.** Across the 18 month-end snapshots from January 2025 to June 2026, churn varies only
between 9.71% and 10.26% and mean revenue between £113.08 and £113.84. `tenure_months` agrees with
`snapshot_date − join_date` to within 0.52 months on average.

Both targets are complete. Churn is present in 99,174 of 1,000,000 customers (9.92%). Revenue averages
£113.49 with a range of £0.00 to £265.87.

---

## 4. Cleaning and Preprocessing Decisions

Corrections were separated into two kinds, applied at different points.

**Target-independent corrections, applied before the split** — these learn nothing from the data:

- 5,000 exact duplicate rows removed, leaving 995,000
- Whitespace and capitalisation standardised in the four affected category columns
- Ages of 0 and 149 set to missing
- Monthly contracts with a missing `contract_remaining_months` set to 0, since every monthly contract in the
  data carries 0 remaining months — a business rule, not a statistic

**Learned preprocessing, applied after the split** — median imputation, standardisation and one-hot encoding
are contained in a `Pipeline` with a `ColumnTransformer` and fitted on training data only. Computing an
imputation median across all 1,000,000 rows before splitting would have let the training data see the test
data.

**Extreme values were retained.** A customer using 41,325 GB is unusual but possible, and deleting such
customers would remove genuine heavy users and bias the model. Only impossible values were corrected. This
distinction between *extreme* and *impossible* governed every outlier decision.

**Split.** 60% training / 20% validation / 20% test, stratified on churn, seed 42. All three parts carry a
9.92% churn rate. A stratified random split was chosen over a time-based one because no time trend exists
across the snapshots and each customer appears only once, so no customer can fall on both sides of the split.

---

## 5. Exploratory Data Analysis — Key Insights

**Contract type is the strongest categorical driver of churn.** Monthly contracts churn at roughly 14.5%,
12-month at 7.8% and 24-month at 4.8%, against 9.9% overall.

**Plan tier and sales channel show no effect at all.** Every group sits on the 9.9% baseline. This is a
finding in its own right and explains why those features contribute little to the model.

**Satisfaction is a steep signal, not a gradual one.** Churn by satisfaction band: 1–4 at 59.5%, 4–6 at
29.6%, 6–8 at 11%, 8–10 at 4.4%.

**But the unhappy group is too small to target directly.** The 1–4 band holds only about 0.5% of customers,
while the campaign has 10% capacity. Satisfaction is therefore valuable inside a ranking model but unusable
as a standalone targeting rule. Most churners come from the large 6–8 band, which churns at only 11% but
holds around 41% of customers.

**Download speed is effectively a plan-tier label.** Mean speeds are 63.6 Mbps for Essential, 194.5 for Plus
and 388.8 for Ultra, with almost no overlap. The relationship between speed and revenue is therefore stepped
rather than linear, which favours tree-based models over linear ones.

---

## 6. Feature Engineering

Twelve features were created, each computed from values within a single row so that no information is
learned across customers and no leakage is possible. Where a source value is missing the derived feature is
left missing rather than defaulting to zero, so that a customer with an unrecorded satisfaction score is not
silently treated as satisfied.

The most productive were `service_problem_score` (interruptions + complaints + billing disputes + support
calls), which has the highest churn correlation of any engineered feature at 0.248; `low_satisfaction`
(satisfaction below 5), where flagged customers churn at 46.0% against 8.9%; and `effective_fee_gbp` (fee
after discount), correlating 0.63 with revenue. `is_new_customer` proved weak — 11.1% churn against 9.7% —
and is reported as such rather than claimed as a finding.

Five fields were deliberately excluded:

| Excluded | Reason |
|---|---|
| `record_id`, `customer_id` | Identifiers with no behavioural meaning |
| `snapshot_date`, `join_date` | Already contained in `tenure_months`; no time trend exists |
| `retention_case_status` | Target leakage — see below |
| `revenue_next_90d_gbp` (churn model) | Describes the future window being predicted |
| `churned_next_90d` (revenue model) | Describes the future window being predicted |

**The leakage case.** `retention_case_status` is the strongest single predictor in the dataset: 76.0% of
customers marked `closure_confirmed` churned, against 9.92% overall. That strength is precisely what made it
suspect. A CRM status of "closure confirmed" is recorded as part of the cancellation process, not before it,
and an `open` retention case (23.9% churn) means somebody had already flagged that customer. Both describe
information arriving at or after the moment being predicted. The model exists to give early warning, so a
feature that only becomes informative once the customer has gone would produce excellent notebook metrics
and no business value. The data dictionary does not state when the field is written, so the conservative
option was taken: excluding a legitimate feature costs a little accuracy, whereas including a leaking one
invalidates the model and every campaign estimate built on it.

---

## 7. Regression Results

**Target:** `revenue_next_90d_gbp`. Trained on 100,000 rows, evaluated on the validation set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline (predict the mean) | £30.74 | £37.68 | 0.0000 |
| Linear Regression | £12.15 | £19.09 | 0.7433 |
| **Random Forest** | **£11.33** | **£18.40** | **0.7614** |

**Overfitting.** Linear Regression scores almost identically on training and validation (MAE £12.17 against
£12.15), so it is not memorising. Random Forest scores £7.12 on training against £11.33 on validation — a
£4.21 gap that is genuine overfitting. It still generalises better than the linear model and is selected on
that basis, but the gap is acknowledged rather than concealed.

**Business interpretation.** RMSE is 62% larger than MAE for both models, indicating that a minority of
customers are predicted considerably worse than the typical one. The forecast is well suited to aggregate
planning, where over- and under-predictions offset, and should carry a stated margin of error if applied to
an individual customer.

`monthly_fee_gbp` alone accounts for 81% of the Random Forest's feature importance, with every other feature
below 3%. Ninety-day revenue is close to three months of the monthly fee. This is worth stating plainly: much
of the model's accuracy reproduces arithmetic the business could already do, and the genuine modelling value
lies in the remaining 24% of unexplained variance, driven by usage, satisfaction and cost per device.

---

## 8. Classification Results

**Target:** `churned_next_90d` (9.92% positive).

**Cross-validation** (3-fold stratified, ROC-AUC): Baseline 0.5000 · K-Nearest Neighbours 0.6967 (sd 0.0021)
· **Random Forest 0.7533** (sd 0.0062).

**Validation performance at the default 0.5 threshold:**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (majority class) | 0.9021 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| K-Nearest Neighbours | 0.9068 | 0.7287 | 0.0768 | 0.1390 | 0.7159 |
| Random Forest | 0.8959 | 0.4414 | 0.2386 | 0.3097 | 0.7587 |

This table justifies the metric choice made at the outset. The baseline reaches 90.21% accuracy while
identifying nobody. K-Nearest Neighbours records the **highest** accuracy of the three and is the weaker
candidate: it flags so few customers that it misses more than twelve of every thirteen who leave. Random
Forest records the **lowest** accuracy, below the do-nothing baseline, because it accepts false positives in
order to find churners. Ranking on accuracy would have selected the worst model.

Random Forest wins on every cross-validation fold by a margin an order of magnitude larger than the
fold-to-fold variation, so the difference is real. The likely reason is structural: after encoding the
feature space has roughly seventy dimensions, where distance-based separation degrades, while a forest
partitions one feature at a time.

**Class imbalance** was handled with `class_weight="balanced_subsample"`. K-Nearest Neighbours has no
equivalent parameter, which contributes to its collapse towards the majority class.

**Tuning.** `RandomizedSearchCV` over 12 combinations, 3-fold, scored on ROC-AUC, selected 200 trees, maximum
depth 12, minimum leaf size 20, `sqrt` feature sampling and `balanced_subsample`. ROC-AUC improved from
0.7587 to 0.7637 and F1 from 0.3097 to 0.3394. Accuracy fell to 0.7878 because the tuned model pushes more
customers above 0.5, more than doubling recall — which is why accuracy was not the selection criterion. The
training-validation ROC-AUC gap is 0.0922: some overfitting remains, contained by the depth and leaf
constraints.

### Threshold selection on validation data

| Threshold | Contacted | % of base | Precision | Recall | Net value | Within capacity |
|---:|---:|---:|---:|---:|---:|---|
| 0.50 | 22,382 | 22.38% | 0.2480 | 0.5558 | −£9,417 | No |
| 0.55 | 16,864 | 16.86% | 0.2831 | 0.4781 | £6,231 | No |
| 0.60 | 12,223 | 12.22% | 0.3230 | 0.3954 | £15,492 | No |
| 0.65 | 8,265 | 8.27% | 0.3802 | 0.3146 | £21,105 | Yes |
| **0.70** | **5,471** | **5.47%** | **0.4383** | **0.2401** | **£21,129** | **Yes** |

The selection rule, fixed before the results were examined, was: the highest expected net value among
thresholds contacting no more than 10% of the base. **The chosen threshold is 0.70.**

A capacity-based alternative — contacting the highest-risk 10% regardless of threshold — corresponds to a
cut-off of 0.6262 and yields £18,705. The threshold rule beats it by £2,424 while using barely half the
contact budget.

The economics are dominated by false-positive cost. At £6 per contact and £22.50 of expected value per
genuine churner reached, a list breaks even at a precision of 0.08. Low thresholds flood the list with
non-churners and the £6 charges accumulate faster than the retention value.

### Final untouched-test evaluation

Model and threshold fixed beforehand; the test set was evaluated once and not revisited.

| Metric | Validation | Test |
|---|---:|---:|
| Precision | 0.4383 | 0.4234 |
| Recall | 0.2401 | 0.2386 |
| F1 | — | 0.3052 |
| ROC-AUC | 0.7637 | 0.7539 |
| Contacts | 5,471 (5.47%) | 5,571 (5.57%) |
| Campaign cost | £32,826 | £33,426 |
| Retention value | £53,955 | £53,077 |
| **Net value** | **£21,129** | **£19,651** |

Confusion matrix on 100,000 test customers: 2,359 true positives, 3,212 false positives, 7,528 false
negatives, 86,901 true negatives.

Test performance sits slightly below validation, as expected when a threshold has been optimised on
validation, but the shortfall is 7% — the validation estimate was not materially optimistic.

---

## 9. Cross-Validation and Model Comparison

Cross-validation was used rather than a single split so that model comparison rests on an average across
folds together with its variability. The 0.0566 gap between Random Forest and K-Nearest Neighbours is nearly
ten times the fold-to-fold standard deviation of 0.0062, which is what makes the comparison trustworthy
rather than a product of one favourable partition.

Overfitting was checked for both tasks. In regression, Linear Regression showed none and Random Forest showed
a £4.21 MAE gap. In classification, the tuned Random Forest shows a 0.0922 ROC-AUC gap, reduced by the depth
and leaf-size constraints selected during tuning.

ROC-AUC was the tuning and comparison metric because it measures ranking quality independently of any
threshold, and ranking is what a campaign limited to 10% capacity depends on. Threshold-dependent metrics
were used afterwards, once a business threshold had been chosen.

The test set played no part in feature selection, preprocessing, model choice, hyperparameter tuning or
threshold selection.

---

## 10. Customer Segmentation

K-Means on ten scaled business-relevant features — spend, discount, usage, speed, tenure, devices, household
size, satisfaction, service problems and support calls — fitted on 20,000 training customers. Identifiers and
both targets were excluded, since including an outcome would recover that outcome rather than reveal
structure.

**Choice of k.** The inertia curve declines smoothly with no sharp elbow. Silhouette peaks at 0.1982 for k=2
and sits between 0.1744 and 0.1772 for k=3 to k=6 — a range narrower than run-to-run variation — before
dropping sharply at k=7. The statistical criteria therefore do not discriminate within that range, and all
scores are low, indicating overlapping rather than well-separated groups. **k=4 was selected on
interpretability**: k=2 scores marginally higher but yields only a broad split with nothing actionable, while
at k=4 every segment can be described in a sentence, holds a meaningful share of the base, and has a distinct
churn and revenue profile.

| | Premium Power Users | Steady Essentials | Service-Affected | Connected Families |
|---|---:|---:|---:|---:|
| Share of base | 17.4% | 43.3% | 17.4% | 21.9% |
| Monthly fee | £54.99 | £32.26 | £34.98 | £33.13 |
| Data usage (GB) | 554.0 | 254.1 | 296.8 | 313.1 |
| Devices | 4.7 | 2.9 | 3.7 | 5.8 |
| Household size | 2.5 | 1.9 | 2.4 | 4.1 |
| Satisfaction | 8.09 | 8.30 | **6.23** | 8.24 |
| Service problems | 1.28 | 0.97 | **4.24** | 1.09 |
| **Churn rate** | 7.82% | 6.46% | **23.01%** | 7.16% |
| **90-day revenue** | **£164.70** | £99.74 | £101.67 | £109.08 |

**Premium Power Users** spend most and use more than double the data of any other group, generating £164.70
per 90 days — 65% above the next segment. **Steady Essentials** are the largest and least demanding group,
happiest and lowest-churning. **Service-Affected** are commercially unremarkable but record four times the
service problems and five times the support calls of any other segment. **Connected Families** have the
largest households and most devices at mid-range spend.

**The central finding.** Segments 0, 1 and 3 differ substantially in spend, usage and household size, yet all
churn within a 1.4-percentage-point band. The only elevated segment is defined by service experience, not by
commercial characteristics. This independently confirms the supervised model, in which satisfaction was the
strongest feature and three of the four leaders measured service quality.

**Business uses.** Service-Affected is the priority for proactive fault resolution and outage follow-up.
Premium Power Users warrant protective service treatment, since one loss costs the equivalent of 1.65
customers elsewhere. Connected Families suit multi-device propositions. Steady Essentials need efficient
service and selective upgrade offers rather than retention spend.

**Limitations.** The low silhouette scores mean these are overlapping tendencies rather than sharply separated
groups; customers near a boundary could reasonably belong to either side, so the segments should shape
campaign strategy rather than decide individual cases. The segmentation describes association, not causation:
that Service-Affected customers churn more does not establish that fixing their service would reduce churn to
the level of the others. K-Means depends on initialisation, and the segmentation should be re-fitted
periodically rather than treated as permanent.

---

## 11. Final Recommendations

**1. Run the retention campaign at a 0.70 threshold.** Contact approximately 5.6% of customers per cycle.
Measured on held-out data this returns £19,651 per 100,000 customers, or roughly **£197,000 per 90-day cycle**
across the full base at £3.53 per contact. This uses barely half the available capacity; the remainder is
better spent on the service interventions below than on extending the churn list, since contacting the top
10% by risk was tested and produced less value from nearly twice the contacts.

**2. Prioritise service recovery in the Service-Affected segment.** It holds 17.4% of customers and churns at
23.01%. The driver is operational rather than commercial, so fault resolution, outage follow-up and response
to repeat support calls address the cause. A retention call treats one customer; service improvement treats
the segment.

**3. Test contract migration for monthly customers.** The gap between 14.5% churn on monthly terms and 4.8% on
24-month terms is the largest single effect in the data. This is an observed association — customers who
choose long contracts may differ from those who do not — so it should be trialled rather than assumed.

**4. Protect the Premium Power Users segment.** At £164.70 per 90 days, one loss is worth 1.65 customers
elsewhere. Service-level priority is justified even though their churn rate is unremarkable.

**5. Validate the 30% save-rate assumption before scaling.** Contacting a random half of the flagged list and
comparing outcomes would establish the true rate at low cost relative to the campaign.

---

## 12. Risks, Limitations and Next Steps

**The 30% retention success rate is assumed, not measured.** The entire business case depends on it; at 15%
the campaign loses money at every threshold tested. This is the largest single uncertainty.

**Recall is 23.86%**, so roughly three-quarters of churners are not contacted. This is an economic outcome:
reaching more of them costs more in wasted £6 contacts than it returns. A cheaper channel such as email or
in-app messaging would change that arithmetic and should be evaluated.

**The threshold sweep was bounded at 0.70**, where net value was still rising marginally (£21,105 at 0.65
against £21,129 at 0.70). A slightly higher threshold might have performed marginally better. It has not been
revised, because the test set has been evaluated and re-optimising afterwards would invalidate the result.

**The revenue model is largely arithmetic.** With 81% of importance on the monthly fee, a simple
fee-based rule would capture most of the signal. The improvement over that is modest and should be presented
as such.

**Monthly snapshots limit the model.** Each customer is observed at one moment rather than tracked over time.
Features describing change would likely improve prediction.

**The 90-day window is arbitrary.** A customer leaving on day 95 counts as a non-churner.

**All findings are associations, not causes.** Unhappy customers leave more often; it does not follow that
raising satisfaction scores would prevent those departures.

**The model will drift** as prices, competitors and products change, and should be monitored each cycle and
retrained on recent snapshots, with the threshold re-derived whenever the cost or value assumptions change.

**Next steps:** (1) run a controlled trial to establish the true save rate; (2) evaluate cheaper contact
channels, which would justify a lower threshold and wider coverage; (3) investigate the operational causes of
the service problems concentrated in one segment; (4) trial contract migration incentives; (5) capture
customer history across snapshots so trend features can be built; (6) re-fit and re-evaluate quarterly,
treating the threshold as a business parameter rather than a fixed setting.

---

## 13. AI Assistance Declaration

Tool used: Claude (Anthropic), used extensively throughout the assessment. ChatGPT was also used briefly to help understand some general concepts.

Purpose and scope: Claude was used to help build the analysis notebook step by step — including the data cleaning, feature engineering, model building (KNN, Random Forest), threshold selection, and clustering — and to help write this report and the README. ChatGPT was used separately to help me understand a few concepts e.g. "what precision and recall mean" or "how K-Means works", also how are charts working like brief explainiation for gpt to understand the concepts, not for writing assignment code. Being honest, Code was exclusily generated from Claude (meanwhile i tried to understand the code and the whole framework and how it was working)

Confirmation: I have reviewed the notebook and this report in full, and I can explain the charts, the metrics, the threshold chosen, and the modelling decisions. Where I did not fully understand something, I asked for it to be explained until I did.

---

## 14. Reproducibility Notes

`RANDOM_STATE = 42` is defined once and used for the split, all subsampling, the Random Forest,
`RandomizedSearchCV`, the cross-validation folds and K-Means.

Data-quality counts come from the complete 1,000,000-row dataset. Modelling uses reproducible 100,000-row
subsets of each split, plus 30,000 rows for cross-validation and hyperparameter search, 25,000 for
model-comparison scoring and 20,000 for clustering — all drawn with seed 42. The subsets preserve the churn
rate of their parent splits (9.90%, 9.99% and 9.89% against 9.92% overall). The reduction was necessary to
keep peak memory within the capacity of the machine used.

Learned preprocessing is fitted on training data only, inside a `Pipeline` with a `ColumnTransformer`.
Engineered features use only within-row values. Model, hyperparameter and threshold selection used training
and validation data exclusively; the test set was evaluated once, after all choices were fixed, and no
revisions were made afterwards.

Environment: Python 3.13.9, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2, seaborn 0.13.2, matplotlib 3.10.6.
These are minor point-release differences from the classroom reference build and do not affect any API used.

The notebook runs from raw data to final results in 15–20 minutes with `Restart Kernel and Run All Cells`.
