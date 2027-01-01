# Notes on issue fixes

Changes made to `Student_Dropout.ipynb`, with the reason for each.

## Issue 1: predict all three outcomes

**Problem.** The modelling section kept only `Dropout` and `Graduate` students.
It removed 794 `Enrolled` students (18%).

**Why it matters.**
- The project proposal asks for three classes.
- In real use, we cannot know beforehand who will still be enrolled.

### Code changes

**1. Data preparation.** Before:

```python
df_binary = df[df['target'].isin(['Dropout', 'Graduate'])].copy()
y_bin = df_binary['target'].map({'Dropout': 0, 'Graduate': 1})
X_all = df_binary.drop(columns=['target'])
```

After:

```python
class_names = ['Dropout', 'Enrolled', 'Graduate']
y_model = df['target'].map({name: code for code, name in enumerate(class_names)})
X_all = df.drop(columns=['target'])
```

Reason: keep all 4,424 students and give each outcome its own code.

**2. Cross-validation scores.** Before:

```python
scoring=['accuracy', 'roc_auc']
```

After:

```python
scoring=['accuracy', 'f1_macro', 'roc_auc_ovr']
```

Reason: macro F1 counts each class equally, so the small `Enrolled` class is not
hidden by accuracy. `roc_auc_ovr` compares each class against the others, which
is needed for three classes.

**3. Test split.** `stratify=y_model` keeps the share of all three classes in the
test set.

**4. Test scores.**

| Score | Change | Reason |
|---|---|---|
| Precision, recall, F1 | `average='macro'` | The default works for two classes only |
| ROC-AUC | All class probabilities, `multi_class='ovr'` | Needed for three classes |
| Report and confusion matrix | Three class names | Show each class |

**5. Tables, chart and text.** The summary table includes macro F1. The chart's
axis range is lower. The explanation cell describes three classes.

### Results

The selected model changed from Logistic Regression to Random Forest, because it
now has the highest cross-validation ROC-AUC.

Both approaches below were tested on the same 885 students, including
`Enrolled` ones. The old model was trained on the `Dropout` and `Graduate`
students of the training set. This comparison was run separately and is not part
of the notebook.

| | Old (2 classes) | New (3 classes) |
|---|---:|---:|
| Accuracy | 74.8% | 76.8% |
| Macro F1 | 0.542 | 0.685 |
| Dropout recall | 83.8% | 75.7% |
| Dropout precision | 72.1% | 79.6% |
| Dropout F1 | 0.775 | 0.776 |
| Enrolled recall | 0.0% | 34.0% |
| Graduate recall | 95.9% | 93.0% |

**Conclusion.** The new model matches the task and is better overall. It raises
fewer false dropout alarms but finds 23 fewer of the 284 dropouts. `Enrolled`
is still hard to predict. The figures come from one test split, so small
differences may change with another split.

## Remaining issues

2. Results use 2nd-semester data, so the model cannot warn early.
3. Category codes such as `Course` are treated as numbers.
4. The model is chosen using data that includes the test set.
5. Some dropouts and most enrolled students are missed.
6. No tuning.
