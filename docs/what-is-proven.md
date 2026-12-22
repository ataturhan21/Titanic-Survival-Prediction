# What is proven

Each claim this project makes, with its proof. `T` is [`tests/test_notebook_workflow.py`](https://github.com/ataturhan21/Titanic-Survival-Prediction/blob/main/tests/test_notebook_workflow.py), which [GitHub Actions](https://github.com/ataturhan21/Titanic-Survival-Prediction/actions/workflows/checks.yml) runs on Ubuntu and Windows. "Start run" is `./start.sh`, whose output is on the [demo page](index.md).

| Claim | Proof | State |
| --- | --- | --- |
| A fresh clone runs with 1 command | Start run; the `start` job in GitHub Actions repeats it | proven |
| Logistic regression reaches 0.8626 validation accuracy on the 1,309-passenger list | Start run: 226 of 262 validation passengers correct, `random_state=42` | proven |
| Random forest reaches 0.7672 on the same split | Start run: 201 of 262 correct, `random_state=42` | proven |
| Both beat always guessing the larger class (0.6183) | Start run; the command fails when this is not true | proven |
| Validation rows cannot change training medians or fare bins | T: `test_validation_values_cannot_change_training_statistics_or_bin_edges` | proven |
| Features do not use the survival label | T: `test_features_do_not_depend_on_survival_targets` | proven |
| Other rows in the test file do not change a passenger's features | T: `test_test_batch_distribution_does_not_change_a_passengers_features` | proven |
| Missing values, unknown categories and extreme ages are handled | T: `test_unknown_categories_missing_values_and_extreme_ages_are_handled` | proven |
| Constant fares do not break the fare bins | T: `test_constant_fares_do_not_break_quantile_binning` | proven |
| Baseline, tuned and saved models are not mixed up | T: `test_fresh_run_uses_fitted_baseline_models`, `test_tuned_models_are_not_replaced_by_baselines` | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| The saved notebook scores (0.7933 to 0.8268 on 179 rows) | They come from an older version that used a feature derived from the answer. They do not describe the current code, so the README no longer lists them | not proven |
| Accuracy of the multilayer perceptron, XGBoost and the stacking model | No run of the current code is recorded | not proven |
| Grid search improves the models | No run is recorded, and preprocessing sits outside its inner folds | not proven |
| The SHAP and permutation-importance explanations describe the current models | The saved plots come from the older version | not proven |
| A Kaggle leaderboard score | No submission of the current code is recorded | not proven |
