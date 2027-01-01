# Early Prediction of Student Dropout and Academic Success

**StudentDropoutPredictML**: a machine learning project on predicting which
students in higher education are likely to drop out.

Student dropout is often noticed too late for support. If at-risk students can be
identified early, advisors can offer tutoring, financial help or counselling.

## Objectives

1. Investigate factors associated with dropout and academic success.
2. Clean, explore and prepare the dataset.
3. Develop and compare classification models for Dropout, Enrolled and Graduate.
4. Test how early dropout can be predicted: 1st-semester data vs. 1st and
   2nd-semester data.
5. Identify the most influential features and check performance across student
   groups.

The full plan is in
[the project proposal](ML_StudentDropoutPredictML_Proposal.pdf).

## Dataset

The public UCI dataset *Predict Students' Dropout and Academic Success*: 4,424
students and 36 features from a Portuguese higher-education institution. The
features cover demographics, socioeconomic factors, enrolment data, 1st and
2nd-semester results, and economic indicators.

| Outcome | Students | Share |
|---|---:|---:|
| Graduate | 2,209 | 49.9% |
| Dropout | 1,421 | 32.1% |
| Enrolled | 794 | 17.9% |

There are no missing values or duplicate rows.

## What the notebook does

`Student_Dropout.ipynb` runs in four stages:

1. **Data checks:** types, missing values, duplicates and feature groups.
2. **Exploration:** outcome balance, age, gender, scholarship, tuition status,
   semester results, correlations and courses.
3. **Feature engineering:** approval rates, evaluation ratios, unit totals and
   the grade change between semesters.
4. **Modelling:** Logistic Regression, K-Nearest Neighbours, Decision Tree,
   Random Forest and gradient boosting, compared with 5-fold stratified
   cross-validation.

## Some findings

These are associations in the data. They do not show cause.

| Group | Dropout share |
|---|---:|
| Tuition fees not up to date vs. up to date | 86.6% vs. 24.7% |
| Debtor vs. not a debtor | 62.0% vs. 28.3% |
| No scholarship vs. scholarship | 38.7% vs. 12.2% |

Students who dropped out were typically older at enrolment (median 23) than
graduates (median 19).

## Current model results

The notebook predicts **Dropout, Enrolled or Graduate** for all 4,424 students.
A 20% test set (885 students) is split off first. Models are compared and chosen
by cross-validation on the other 3,539.
Category codes such as `Course` are one-hot encoded.

| Model (all features) | CV accuracy | CV macro F1 | CV ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression (scaled) | 77.68% | 0.7022 | 0.8883 |
| Random Forest | 76.86% | 0.6717 | 0.8847 |
| KNN, k = 7 (scaled) | 71.07% | 0.6181 | 0.8141 |

ROC-AUC is the one-vs-rest average. The selected model is the Logistic
Regression, only slightly ahead of the Random Forest.

### Early prediction

The same models are compared without 2nd-semester results, so a prediction can
be made after the 1st semester. Random Forest is selected here, almost tied with
Logistic Regression. Both are tested on the same 885 students.

| Test score | Both semesters | 1st semester only |
|---|---:|---:|
| Accuracy | 76.72% | 72.66% |
| Macro F1 | 0.693 | 0.601 |
| ROC-AUC | 0.881 | 0.854 |
| Dropout recall | 75% | 73% |
| Enrolled recall | 39% | 16% |
| Graduate recall | 91% | 93% |

With enrolment-only features (no semester results), the best cross-validation
accuracy is 65.10% (Random Forest).

### Class weights

To miss fewer dropouts, class weights were compared on the training data. A
weight was accepted only if macro F1 stayed within 0.01 of the best.

| Cross-validation, both semesters | Macro F1 | Dropout recall |
|---|---:|---:|
| No weights | 0.7022 | 77% |
| Balanced | 0.7093 | 74% |
| Dropout counted twice | 0.6625 | 85% |

Counting dropouts twice finds more of them, but raises more false alarms and
lowers macro F1 too much for this rule. It remains an option if missing a
dropout matters much more than a false alarm. For the 1st-semester model,
balanced weights were chosen: test macro F1 rises to 0.661 and Enrolled recall
to 42%, while Dropout recall falls to 70%.

### Tuning and boosting

Logistic Regression, Decision Tree, Random Forest and gradient boosting were
tuned by cross-validated macro F1. Gradient boosting with balanced weights was
selected for both feature sets.

| Test score | Both semesters: before | tuned | 1st semester: before | tuned |
|---|---:|---:|---:|---:|
| Accuracy | 76.7% | 72.5% | 72.4% | 70.2% |
| Macro F1 | 0.693 | 0.690 | 0.661 | 0.662 |
| Dropout recall | 75% | 68% | 70% | 65% |
| Enrolled recall | 39% | 65% | 42% | 59% |

"Before" is the model from the sections above. Tuning finds more `Enrolled`
students and fewer dropouts. **For early warning of dropouts, the untuned
Logistic Regression is the better choice for both semesters.**

### Effect of feature scaling

Logistic Regression and KNN use a `Pipeline` with `StandardScaler`, fitted only
on the training folds. Random Forest does not need scaling. KNN gains the most:
with enrolment-only features its accuracy rises from 52.64% to 59.73%. Scaling
also removes the convergence warning in Logistic Regression.

## Limitations

- `Enrolled` students are hard to predict. Finding more of them costs dropouts.
- The earliest useful predictions need 1st-semester results. Enrolment data alone
  is much weaker.
- Some enrolment-only features, such as `Debtor` and `Scholarship holder`, may
  have been recorded after enrolment.
- The test set was also looked at while earlier changes were made, so its scores
  may be slightly optimistic.

## Next steps

- Decide how many false alarms are acceptable, and set class weights to match.
- Add feature importance (SHAP) and performance by student group.

## Running the project

```bash
jupyter notebook Student_Dropout.ipynb
```

Run all cells. Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn` and
`scikit-learn`.

## Team

| Member | Role |
|---|---|
| Madhab Acharya | Project lead, contact person |
| Nigel Johnson | Research lead |
| Mohammed Faizan Ansari | Modelling lead |
| Roshan Nyaupane | Data lead |

## Reference

V. Realinho, J. Machado, L. Baptista and M. V. Martins, "Predicting student
dropout and academic success," *Data*, vol. 7, no. 11, art. 146, 2022.
[doi:10.3390/data7110146](https://doi.org/10.3390/data7110146)
