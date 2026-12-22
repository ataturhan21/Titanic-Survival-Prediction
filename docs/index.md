# Titanic survival prediction: recorded run

This is the real output of 1 command, `./start.sh`, run on the current code. It executes the notebook's own preprocessing and 2 baseline model cells on the public list of 1,309 passengers ([OpenML dataset 40945](https://www.openml.org/d/40945)).

| Model | Validation accuracy (262 passengers the model never saw) |
| --- | --- |
| Always guess "did not survive" | 0.6183 |
| Random forest | 0.7672 |
| Logistic regression | **0.8626** |

These numbers are for this passenger list and this 1 split. They are not a Kaggle score: Kaggle uses a smaller training file and a hidden test set.

## Run it yourself

```bash
git clone https://github.com/ataturhan21/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and an internet connection.

## Output

```text
Passengers: 1309 from OpenML dataset 40945
Split before preprocessing: 1047 training rows, 262 validation rows

--- Logistic Regression ---
Accuracy: 0.8626
Confusion Matrix:
[[145  17]
 [ 19  81]]

--- RandomForest Classifier ---
Accuracy: 0.7672
Confusion Matrix:
[[133  29]
 [ 32  68]]

Validation accuracy of the current notebook code
  always guess the larger class  0.6183
  logistic regression            0.8626
  random forest                  0.7672
OK: both baselines beat guessing
```

The per-class reports are left out here for length; the command prints them.

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/Titanic-Survival-Prediction) · [Notebook](https://github.com/ataturhan21/Titanic-Survival-Prediction/blob/main/titanic.ipynb)
