# Power Transformer: Feature Transformation for Regression

This project explores how **PowerTransformer** from Scikit-learn can change the distributions of input features and how those transformations affect a Linear Regression model's performance.

The notebook uses the Concrete Compressive Strength dataset (`concrete_data.csv`) and compares three approaches:

1. Linear Regression on the original features.
2. Linear Regression after a **Box-Cox transformation**.
3. Linear Regression after a **Yeo-Johnson transformation**.

## Project Objectives

- Inspect and understand the dataset.
- Check the dataset's dimensions, missing values, and descriptive statistics.
- Visualize feature distributions and compare them with normal distributions.
- Apply Box-Cox and Yeo-Johnson transformations to the input features.
- Compare model performance using the R² score and cross-validation.
- Visualize feature distributions before and after transformation.

## Dataset

The notebook loads the dataset from:

```text
concrete_data.csv
```

Place this CSV file in the same directory as the notebook before running it.

The notebook uses `Strength` as the target variable. All remaining columns are used as input features.

## Tools and Libraries

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

## Project Workflow

### 1. Data loading and inspection

The notebook loads the CSV file into a Pandas DataFrame and inspects:

- The first few rows with `head()`
- Dataset dimensions with `shape`
- Missing values with `isnull().sum()`
- Summary statistics with `describe()`

### 2. Feature and target separation

- **X:** all columns except `Strength`
- **y:** the `Strength` column

The data is split into training and testing sets using an 80:20 ratio and `random_state=42`.

### 3. Baseline Linear Regression

A Linear Regression model is trained using the original features. Its performance is evaluated on the test set with the R² score and with mean cross-validation R².

### 4. Distribution visualization

For each feature, the notebook plots its distribution and a normal probability (Q–Q) plot using Seaborn and SciPy.

### 5. Box-Cox transformation

The notebook applies:

```python
PowerTransformer(method="box-cox")
```

A small constant (`0.000001`) is added to the feature values before transformation so that the inputs are positive. The transformer is fitted on the training data and then applied to the test data. The notebook evaluates Linear Regression on the transformed features and plots before-and-after distributions.

**Note:** Box-Cox requires strictly positive input values.

### 6. Yeo-Johnson transformation

The notebook applies:

```python
PowerTransformer(method="yeo-johnson")
```

Yeo-Johnson is the default method in Scikit-learn's `PowerTransformer`. Unlike Box-Cox, it can handle zero and negative values. The notebook evaluates Linear Regression using the transformed features and compares the feature distributions before and after transformation.

## Evaluation

The notebook uses:

- **R² score:** evaluates the model on the held-out test set.
- **Mean cross-validation R²:** estimates performance across cross-validation folds.

Run the notebook to obtain the actual scores for the dataset. The README does not report numerical results because they depend on the CSV data and execution environment.

## Installation and Usage

1. Clone or download this repository.
2. Put `concrete_data.csv` in the same folder as the notebook.
3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

4. Start Jupyter:

```bash
jupyter notebook
```

5. Open the notebook and run the cells from top to bottom.

## Important Implementation Notes

- Fit preprocessing transformations on training data only, then use the fitted transformer to transform the test data. The notebook follows this pattern for the train/test comparison.
- For an unbiased cross-validation estimate, put `PowerTransformer` and `LinearRegression` in a Scikit-learn `Pipeline` and cross-validate the pipeline. Fitting a transformer on the complete feature dataset before cross-validation can leak information from validation folds into preprocessing.
- Run all cells in order. The final notebook cell currently contains an unfinished Yeo-Johnson lambda comparison expression and may need to be completed before the entire notebook runs without error.

## Key Learning Outcomes

After completing this notebook, you will understand:

- Why feature distributions are inspected before modeling.
- How power transformations can make feature distributions more Gaussian-like.
- The differences between Box-Cox and Yeo-Johnson transformations.
- How to apply transformations without fitting them on the test set.
- How to compare regression performance using R² and cross-validation.

## Repository Structure

```text
.
├── power_transformer.ipynb
├── concrete_data.csv
└── README.md
```

## Author

Add your name and relevant links here.
