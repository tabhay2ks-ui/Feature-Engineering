# Feature Scaling Using Normalization

A hands-on Machine Learning project exploring feature scaling techniques using Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

## 📌 Overview

Feature scaling is an important preprocessing technique in Machine Learning. It transforms numerical features into a similar scale so that features with larger values do not dominate those with smaller values.

In this project, I explore normalization using the Wine dataset and demonstrate how **MinMaxScaler** transforms numerical features while preserving their relative distributions.

## 🎯 Objectives

- Understand the importance of feature scaling in Machine Learning.
- Explore and visualize numerical features.
- Perform train-test splitting.
- Implement Min-Max Scaling using Scikit-learn.
- Compare feature distributions before and after scaling.
- Understand different normalization techniques.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 📂 Project Structure

```text
Feature-Scaling-Using-Normalization/
│
├── feature_Scaling_using_Normalization.ipynb
├── wine_data.csv
├── README.md
└── requirements.txt
```

## 📊 Dataset

This project uses the Wine dataset.

The notebook selects three columns from the dataset:

| Feature | Description |
|---|---|
| Class label | Wine category |
| Alcohol | Alcohol content |
| Malic acid | Malic acid content |

The two numerical features, Alcohol and Malic acid, are used for scaling and visualization.

## 📚 Concepts Covered

### 1. Min-Max Scaling

Min-Max Scaling transforms numerical values into a specified range, usually between 0 and 1.

**Formula:**

\[
X' = \frac{X-X_{min}}{X_{max}-X_{min}}
\]

Implementation:

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The scaler is fitted only on the training dataset to prevent data leakage.

### 2. Mean Normalization

Mean Normalization centers values around their mean and scales them using the feature range.

**Formula:**

\[
X' = \frac{X-X_{mean}}{X_{max}-X_{min}}
\]

### 3. MaxAbs Scaling

MaxAbs Scaling divides each feature by its maximum absolute value.

**Formula:**

\[
X' = \frac{X}{|X|_{max}}
\]

It is particularly useful for sparse datasets because it preserves zero values.

### 4. Robust Scaling

Robust Scaling uses the median and interquartile range (IQR) to scale numerical features.

**Formula:**

\[
X' = \frac{X-X_{median}}{Q_3-Q_1}
\]

It is useful when working with datasets containing outliers.

*Note: Min-Max Scaling is implemented in the notebook. The other three techniques are introduced conceptually.*

## 📈 Visualization

The notebook includes visualizations to understand the effect of feature scaling:

- KDE plots to examine feature distributions.
- Scatter plots to compare features before and after scaling.
- Distribution comparisons using statistical visualizations.

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone <your-repository-url>
```

**2. Navigate to the project directory**

```bash
cd Feature-Scaling-Using-Normalization
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Jupyter Notebook**

```bash
jupyter notebook
```

Open `feature_Scaling_using_Normalization.ipynb` and execute the cells.

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

## 💡 Key Learnings

Through this project, I explored:

- Why feature scaling matters in Machine Learning.
- How MinMaxScaler works.
- Why training and testing data must be scaled correctly.
- How scaling changes feature distributions and numerical ranges.
- Different approaches to handling numerical features.

## 🚀 Future Improvements

- Implement Mean Normalization.
- Implement MaxAbs Scaling.
- Implement Robust Scaling.
- Compare all scaling techniques using visualizations.
- Explore the impact of scaling on Machine Learning algorithms.

## 👨‍💻 Author

**Abhay**

Computer Science Student | Aspiring Data Scientist

---

⭐ If you find this project useful, consider giving the repository a star!

