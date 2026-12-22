# California Housing ML Pipeline

End-to-end machine learning pipeline predicting California median house values, built to practise leakage-safe methodology: everything inside a scikit-learn `Pipeline`, model selection on cross-validation, test set touched once.

## Approach

1. **Exploration.** Median income is the strongest single correlate of house value (r ≈ 0.69). Found the target capped at $500,000 (808 training rows at the cap) and heavy outliers in rooms and occupancy.
2. **Baseline.** StandardScaler + Linear Regression pipeline, 5-fold CV: R² 0.611, RMSE 0.721 ($72,100).
3. **Feature engineering.** Four features built inside a custom transformer, so they are refitted in every CV fold: rooms per person, bedrooms per room, log median income, income per room. Same linear model improved to R² 0.654.
4. **Model comparison.** Five models through the identical pipeline: K-Nearest Neighbours won (CV R² 0.719), ahead of Ridge, Linear Regression, Lasso, and a single Decision Tree (0.590). Location drives house value, and KNN uses that local structure.
5. **Tuning.** GridSearchCV over the full pipeline, three parameters each for KNN and the decision tree. Tuned KNN reached CV R² 0.743; tuning lifted the tree from 0.590 to 0.717.
6. **Final test.** Best pipeline refitted on all training data, evaluated once on the held-out test set.

## Results

| Metric | Value |
|---|---|
| Test R² | 0.736 |
| Test RMSE | 0.588 ($58,800) |
| Test MAE | 0.395 ($39,500) |
| CV R² (tuned KNN) | 0.743 |

The small CV-to-test gap (0.007) says the cross-validation estimate was honest.

## What I learned

Feature engineering moved the score more than model choice did at the linear stage. The pipeline structure is what makes the comparison fair: same preprocessing, same folds, only the model changes.

Next steps I would try: handle the capped target and extreme outliers directly, and test tree ensembles, which in a side experiment reached CV R² 0.81–0.83 on the same pipeline.

## Tools

Python, scikit-learn, pandas, Plotly, Jupyter
