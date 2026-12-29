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

The notebook predicts **Graduate vs. Dropout** on
3,630 students. Students still enrolled are excluded.

| Model (all features) | CV accuracy | CV ROC-AUC |
|---|---:|---:|
| Logistic Regression (scaled) | 91.13% | 0.9534 |
| Random Forest | 90.55% | 0.9517 |
| KNN, k = 7 (scaled) | 85.26% | 0.9023 |

The selected model is the scaled Logistic Regression. On a 20% test set (726
students) it reaches 91.46% accuracy and 0.9515 ROC-AUC. It finds 84% of
dropouts and 96% of graduates.

With enrolment-only features (no semester results, `Course` or `Application
mode`), the best cross-validation accuracy is 76.64% (Random Forest).

### Effect of feature scaling

Logistic Regression and KNN use a `Pipeline` with `StandardScaler`, fitted only
on the training folds. Random Forest does not need scaling. KNN gains the most:
its accuracy rises from 76.28% to 85.26% with all features. Scaling also removes
the convergence warning in Logistic Regression.

## Limitations

- The model predicts two classes, while the proposal has three.
- The selected model uses 2nd-semester results, so it is not an early predictor.
- Category codes such as `Course` are treated as numbers.
- Some enrolment-only features, such as `Debtor` and `Scholarship holder`, may
  have been recorded after enrolment.
- The model is selected using data that includes the test set.

## Next steps

- Predict all three classes.
- Compare 1st-semester results with both semesters.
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
