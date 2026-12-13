# Student Dropout Prediction — Version 1 (Baseline)

Initial, **non-scaled** baseline for the student dropout project, using the
`students_dropout_academic_success` dataset (4,424 records).

- Original 3-class task: `Dropout`, `Enrolled`, `Graduate`
- Models: Logistic Regression, Decision Tree, Random Forest, KNN
- No feature scaling
- Feature engineering: semester approval/evaluation rates and totals

## Files

| File | Description |
|---|---|
| `Student_Dropout.ipynb` | Baseline analysis and models |
| `students_dropout_academic_success.csv` | Source dataset |
| `ML_StudentDropoutPredictML_Proposal.pdf` | Project proposal |

## Reproducing

```bash
jupyter notebook Student_Dropout.ipynb
```

Run all cells. Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`,
`scikit-learn`.
