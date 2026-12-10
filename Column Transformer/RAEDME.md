# Column Transformer – Data Preprocessing

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

## Overview

This project demonstrates different approaches to preprocessing numerical and categorical data using Python and Scikit-learn.

The main objective is to understand how different preprocessing techniques work individually and how Scikit-learn's `ColumnTransformer` simplifies the overall preprocessing workflow.

The project implements two approaches:

1. Manual Feature Transformation
2. Feature Transformation using ColumnTransformer

## Dataset Description

The project uses a sample dataset named `covid_toy.csv`.

It contains the following features:

| Feature | Description | Data Type |
|---|---|---|
| age | Age of an individual | Numerical |
| gender | Gender category | Categorical |
| fever | Fever temperature | Numerical |
| cough | Cough severity | Ordinal |
| city | City category | Categorical |
| has_covid | Target variable | Categorical |

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Jupyter Notebook

## Preprocessing Techniques

### 1. Simple Imputation

Used to handle missing numerical values in the `fever` column.

```python
SimpleImputer()
```

The default strategy replaces missing values with the mean.

### 2. Ordinal Encoding

Used to convert the `cough` column into numerical values.

Categories:

- Mild → 0
- Strong → 1

```python
OrdinalEncoder(categories=[['Mild', 'Strong']])
```

### 3. One-Hot Encoding

Used to transform the `gender` and `city` columns into binary numerical features.

```python
OneHotEncoder(drop='first')
```

### 4. Manual Feature Transformation

Each column is transformed individually, and the resulting arrays are combined using NumPy's `concatenate()` function.

### 5. ColumnTransformer

Scikit-learn's `ColumnTransformer` applies different transformations to different columns within a single preprocessing object.

```python
ColumnTransformer(
    transformers=[
        ('tnf1', SimpleImputer(), ['fever']),
        ('tnf2', OrdinalEncoder(
            categories=[['Mild', 'Strong']]
        ), ['cough']),
        ('tnf3', OneHotEncoder(
            sparse_output=False,
            drop='first'
        ), ['gender', 'city'])
    ],
    remainder='passthrough'
)
```

## Project Structure

```text
Column-Transformer/
│
├── Column_Transformer.ipynb
├── covid_toy.csv
├── README.md
└── requirements.txt
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Column-Transformer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Open `Column_Transformer.ipynb` and run the cells.

## Key Learnings

Through this project, I explored:

- Handling missing values using SimpleImputer.
- Converting ordinal categorical features using OrdinalEncoder.
- Applying OneHotEncoder to nominal categorical features.
- Performing manual feature transformation.
- Combining multiple preprocessing operations using ColumnTransformer.
- Understanding the importance of fitting transformations on training data and applying them to testing data.

## Conclusion

This project helped me understand how different feature preprocessing techniques work and how Scikit-learn's ColumnTransformer makes the preprocessing workflow more organized, reusable, and efficient.

**Note:** This is an educational data preprocessing project. It does not train or evaluate a COVID prediction model.