Complete M5 Week B Stretch: Grid Search and Nested Cross-Validation

## PR Description

This PR completes the Module 5 Week B stretch challenge on hyperparameter tuning with GridSearchCV and honest evaluation with nested cross-validation.

## What I implemented
Created a standalone Python workflow for the stretch task.
Ran GridSearchCV on a balanced Random Forest model using:
n_estimators = [50, 100, 200]
max_depth = [3, 5, 10, 20, None]
min_samples_split = [2, 5, 10]
Used 5-fold StratifiedKFold with scoring='f1'.
Generated a heatmap of F1 scores across max_depth × n_estimators, fixing min_samples_split at the best-performing value.
Ran nested cross-validation for:
RandomForestClassifier(class_weight='balanced')
DecisionTreeClassifier(class_weight='balanced')
Compared:
mean inner best_score_
mean outer nested CV score
gap (inner - outer)
Part 1 — Grid Search Results
Best Random Forest parameters:
max_depth = 5
min_samples_split = 10
n_estimators = 200
Best cross-validated F1 score:
0.5017
The heatmap showed that max_depth had the strongest effect on performance.
The best performance appeared at moderate depth, while deeper trees (max_depth = 20) performed worse.
This suggests a clear sweet spot around max_depth = 5 rather than a need for higher model complexity.
## Part 2 — Nested CV Results
Random Forest
Inner best score: 0.4936
Outer nested CV score: 0.4801
Gap: 0.0136
Decision Tree
Inner best score: 0.4689
Outer nested CV score: 0.4697
Gap: -0.0008
## Interpretation
The Random Forest showed a small optimistic bias, meaning the inner GridSearchCV score was slightly higher than the more honest outer nested score.
The Decision Tree showed almost no gap in this experiment.
This means the Part 1 GridSearch result for Random Forest is still fairly trustworthy, but nested CV provides the more honest estimate.
The results also reinforce the same principle from Week A:
data used to make a tuning decision should not also be used to evaluate that decision
In this setup, the outer fold acts like a held-out test set for hyperparameter tuning.
Files produced
results_stretch/rf_grid_heatmap.png
results_stretch/rf_gridsearch_results.csv
results_stretch/nested_cv_comparison.csv
Key takeaway

This stretch task helped me move beyond basic tuning and understand that GridSearchCV.best_score_ can be slightly optimistic. The nested CV results showed that the Random Forest remained the stronger tuned model overall, while also demonstrating why outer-loop evaluation is important for honest model assessment.
