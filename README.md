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

## Final model

A **Logistic Regression** that predicts Dropout, Enrolled or Graduate from
enrolment data and both semesters' results.

- Category codes such as `Course` are one-hot encoded.
- Other columns are standardised.
- No class weights are used.
- A 20% test set (885 students) was split off before models were compared.

| Test score | Value |
|---|---:|
| Accuracy | 76.7% |
| Macro F1 | 0.693 |
| ROC-AUC (one-vs-rest) | 0.881 |

| Outcome | Precision | Recall |
|---|---:|---:|
| Dropout | 78% | 75% |
| Enrolled | 54% | 39% |
| Graduate | 81% | 91% |

It was chosen over Random Forest and K-Nearest Neighbours by cross-validation.
Tuned models, including gradient boosting, found fewer dropouts.

### Earlier prediction

After the 1st semester, a Random Forest with balanced class weights reaches
72.4% accuracy and 0.661 macro F1. It finds 70% of dropouts.

## Limitations

- `Enrolled` students are hard to predict.
- The final model needs 2nd-semester results, so it cannot warn early.
- Some enrolment data, such as `Debtor` and `Scholarship holder`, may have been
  recorded after enrolment.
- The test set was looked at while the model was being improved, so the scores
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
