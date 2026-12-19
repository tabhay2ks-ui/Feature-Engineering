# Feature Discretization with Scikit-learn

This notebook explores **feature discretization (binning)** on the `Age` and `Fare` columns of a dataset containing a `Survived` target. It compares a baseline Decision Tree Classifier with a model trained on discretized features, and visualizes how different binning strategies transform the feature distributions.

## Project Overview

Discretization converts continuous numerical features into a finite number of intervals (bins). Instead of using the original values directly, a model receives a bin identifier for each value.

The notebook uses:

- **Age** and **Fare** as input features.
- **Survived** as the target variable.
- **DecisionTreeClassifier** for classification.
- **KBinsDiscretizer** to convert continuous values into ordinal bin labels.
- **ColumnTransformer** to apply separate discretizers to the two columns.

## Binning Strategies

The notebook explores three strategies supported by `KBinsDiscretizer`:

| Strategy | Description |
|---|---|
| `uniform` | Creates bins with equal widths across the feature's value range. |
| `quantile` | Chooses bin boundaries so that each bin contains approximately the same number of samples. |
| `kmeans` | Uses clustering to determine bin boundaries based on the distribution of values. |

The notebook first demonstrates K-Means discretization with 15 bins for both features, then visualizes examples using 10 uniform bins, 10 quantile bins, and 20 K-Means bins.

## Notebook Workflow

1. **Import libraries** — Load Pandas, NumPy, Matplotlib, and the required Scikit-learn classes.
2. **Load the data** — Read `Age`, `Fare`, and `Survived` from `train.csv`.
3. **Clean the data** — Remove rows with missing values in the selected columns.
4. **Prepare features and target** — Use `Age` and `Fare` as `X`, and `Survived` as `y`.
5. **Create a baseline model** — Split the data into training and testing sets, train a Decision Tree, and calculate accuracy.
6. **Discretize the features** — Fit separate `KBinsDiscretizer` transformers for `Age` and `Fare` through a `ColumnTransformer`.
7. **Inspect the transformed data** — Examine bin counts, bin edges, and a sample table containing original values, transformed bin IDs, and interval labels.
8. **Evaluate a model on transformed features** — Train another Decision Tree using the discretized training features and calculate test accuracy.
9. **Visualize binning strategies** — Compare the original feature distributions with their discretized versions.

## Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- pandas
- numpy
- matplotlib
- scikit-learn

Install the dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

## Dataset

Place a file named `train.csv` in the notebook's working directory. It must contain these columns:

- `Age`
- `Fare`
- `Survived`

The notebook selects only these columns and drops rows containing missing values in them. The dataset itself is not included in this repository by the notebook.

## Run the Notebook

1. Clone or download this repository.
2. Put `train.csv` in the same directory as the notebook.
3. Install the dependencies listed above.
4. Open Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `discretization.ipynb` and run the cells from top to bottom.

## Important Evaluation Note

The notebook's train/test experiment correctly fits the discretizer on `X_train` and applies the fitted transformation to `X_test`.

However, the cross-validation expressions in the later cells currently pass the **original `X`** to `cross_val_score`, even after creating `X_trf`. Therefore, those printed cross-validation scores evaluate the raw features, not the discretized features. To compare discretization strategies fairly, put the discretizer and classifier together in a Scikit-learn `Pipeline` and cross-validate the complete pipeline. This also ensures that bin boundaries are learned separately inside each training fold and helps prevent data leakage.

Example evaluation pattern:

```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

def evaluate_discretization(X, y, bins, strategy):
    preprocessor = ColumnTransformer([
        ("age", KBinsDiscretizer(
            n_bins=bins, encode="ordinal", strategy=strategy
        ), ["Age"]),
        ("fare", KBinsDiscretizer(
            n_bins=bins, encode="ordinal", strategy=strategy
        ), ["Fare"]),
    ])

    model = Pipeline([
        ("discretizer", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42)),
    ])

    scores = cross_val_score(
        model, X, y, cv=10, scoring="accuracy"
    )
    return scores.mean()
```

This example assumes `X` is a DataFrame with the `Age` and `Fare` column names, as in the notebook.

## Key Learning Outcomes

After working through this notebook, you should be able to:

- Explain why continuous features may be discretized.
- Distinguish uniform, quantile, and K-Means binning.
- Apply `KBinsDiscretizer` to selected columns with `ColumnTransformer`.
- Inspect bin boundaries and map transformed values to intervals.
- Compare model accuracy before and after feature transformation.
- Visualize feature distributions before and after discretization.

## Tools & Technologies

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Scikit-learn` · `Jupyter Notebook`
