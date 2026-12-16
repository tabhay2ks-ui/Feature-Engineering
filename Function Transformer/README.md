# Function Transformer: Exploring Feature Transformations

This project explores how mathematical transformations can change the distribution of numerical features and affect the performance of machine-learning classification models.

The work is implemented in the Jupyter Notebook `function_transformer.ipynb` and uses the Titanic training dataset.

## Project Overview

The notebook focuses on two numerical features:

- **Age**
- **Fare**

The target variable is **Survived**.

It compares Logistic Regression and Decision Tree classifiers before and after applying transformations, with particular attention to logarithmic transformation.

## Objectives

- Inspect missing values and handle missing `Age` values.
- Explore feature distributions using Probability Density Function (PDF) plots and Q-Q plots.
- Establish baseline classification performance.
- Apply `log1p` transformations and compare model performance.
- Explore applying a transformation to only the `Fare` column using `ColumnTransformer`.
- Experiment with custom transformations through `FunctionTransformer`.

## Tools and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- SciPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure

```text
.
├── function_transformer.ipynb   # Main notebook
├── train.csv                    # Titanic dataset (provide separately)
└── README.md
```

> `train.csv` is required to run the notebook. Make sure it is in the same directory as the notebook, or update the file path in the data-loading cell. The dataset is not included in this repository.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/tabhay2ks-ui/Feature-Engineering
```

### 2. Install dependencies

```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn jupyter
```

### 3. Add the dataset

Place the Titanic dataset file named `train.csv` in the project directory.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `function_transformer.ipynb` and run the cells from top to bottom.

## Workflow

1. **Load and select data** — Read `train.csv` and select `Age`, `Fare`, and `Survived`.
2. **Handle missing data** — Fill missing `Age` values using the mean of the `Age` column.
3. **Split features and target** — Use `Age` and `Fare` as input features and `Survived` as the target.
4. **Train/test split** — Split the data into training and testing sets.
5. **Explore distributions** — Plot feature distributions and Q-Q plots.
6. **Baseline models** — Train Logistic Regression and Decision Tree classifiers on the original features.
7. **Apply transformations** — Use `FunctionTransformer` with NumPy's `log1p` function.
8. **Transform selected columns** — Use `ColumnTransformer` to apply a transformation to `Fare` while passing the remaining feature through unchanged.
9. **Evaluate** — Compare accuracy and use cross-validation experiments.

## Key Concepts

| Concept | Purpose |
|---|---|
| `FunctionTransformer` | Wraps a function so it can be used as a scikit-learn transformer. |
| `np.log1p` | Applies `log(1 + x)`, which can reduce right skew in suitable non-negative features. |
| `ColumnTransformer` | Applies different preprocessing steps to selected columns. |
| PDF plot | Helps inspect the shape of a feature distribution. |
| Q-Q plot | Compares a feature's quantiles with those of a theoretical normal distribution. |
| Cross-validation | Evaluates a model across multiple data splits. |

## Notes

- A logarithmic transformation is not guaranteed to improve model accuracy; its effect depends on the data and model.
- `np.log1p` requires values greater than `-1`. Check the feature values before applying it.
- Decision Trees are generally less sensitive to monotonic feature transformations than models such as Logistic Regression.
- The notebook is an educational experiment. Review the evaluation cells before interpreting their results: the final custom-transformation function and one cross-validation section should be checked to ensure they evaluate the transformed data intended.
- For a more reliable evaluation workflow, fit preprocessing steps separately within each cross-validation fold (for example, by using a scikit-learn `Pipeline`) to avoid data leakage.

## Future Improvements

- Use a scikit-learn `Pipeline` to combine preprocessing and model training.
- Compare additional transformations, such as square root, reciprocal, and Yeo-Johnson transformations where appropriate.
- Evaluate models with precision, recall, F1-score, and a confusion matrix in addition to accuracy.
- Add reproducible experiment results and visual comparisons to the notebook.
- Add a `requirements.txt` file for dependency management.

## Author

**Abhay Tiwari**

Feel free to explore, improve, and build on this project.
