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
4. **Modelling:** Logistic Regression, K-Nearest Neighbours and Random Forest,
   compared with 5-fold stratified cross-validation.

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

| Model (all features) | CV accuracy | CV macro F1 | CV ROC-AUC |
|---|---:|---:|---:|
| Random Forest | 77.42% | 0.6930 | 0.8871 |
| Logistic Regression (scaled) | 76.18% | 0.6698 | 0.8803 |
| KNN, k = 7 (scaled) | 70.41% | 0.6059 | 0.7956 |

ROC-AUC is the one-vs-rest average. The selected model is the Random Forest. On a
20% test set (885 students) it reaches 76.84% accuracy, 0.6853 macro F1 and
0.886 ROC-AUC.

| Outcome | Precision | Recall |
|---|---:|---:|
| Dropout | 80% | 76% |
| Enrolled | 57% | 34% |
| Graduate | 79% | 93% |

### Early prediction

The same three models are compared without 2nd-semester results, so a prediction
can be made after the 1st semester. Random Forest is again selected. Both are
tested on the same 885 students.

| Test score | Both semesters | 1st semester only |
|---|---:|---:|
| Accuracy | 76.84% | 73.56% |
| Macro F1 | 0.6853 | 0.6311 |
| ROC-AUC | 0.886 | 0.862 |
| Dropout recall | 76% | 73% |
| Enrolled recall | 34% | 24% |
| Graduate recall | 93% | 92% |

With enrolment-only features (no semester results, `Course` or `Application
mode`), the best cross-validation accuracy is 62.93% (Random Forest).

### Effect of feature scaling

Logistic Regression and KNN use a `Pipeline` with `StandardScaler`, fitted only
on the training folds. Random Forest does not need scaling. KNN gains the most:
its accuracy rises from 61.23% to 70.41% with all features. Scaling also removes
the convergence warning in Logistic Regression.

## Limitations

- `Enrolled` students are hard to predict: only 34% are found.
- The earliest useful predictions need 1st-semester results. Enrolment data alone
  is much weaker.
- Category codes such as `Course` are treated as numbers.
- Some enrolment-only features, such as `Debtor` and `Scholarship holder`, may
  have been recorded after enrolment.
- The model is selected using data that includes the test set.

## Next steps

- One-hot encode the category features.
- Split the test set before choosing the model.
- Add a Decision Tree, hyperparameter tuning, macro F1, feature importance (SHAP)
  and performance by student group.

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
