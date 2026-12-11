Pipelines in Machine Learning (Titanic Survival Prediction)

This repository demonstrates the difference between building and deploying a machine learning model with and without scikit-learn Pipelines using the Titanic dataset (train.csv).

Project Overview

In traditional machine learning workflows, preprocessing steps (such as imputing missing values, encoding categorical variables, and scaling features) are applied manually to training and testing data, requiring separate serialized files for every transformer during production.
Using scikit-learn Pipelines streamlines this workflow by chaining preprocessing steps and the final estimator into a single, reproducible object.

Repository Structure

Show Code
Download diagram SVG

Key Workflow Comparison


Aspect	Without Pipeline	With Pipeline
Preprocessing
	Manual step-by-step transformations (SimpleImputer, OneHotEncoder, etc.)	Automated via ColumnTransformer and Pipeline
Saved Artifacts
	Multiple .pkl files (clf.pkl, ohe_sex.pkl, ohe_embarked.pkl)	Single .pkl file (pipe.pkl1)
Inference Code
	Must replicate exact preprocessing order and encoding manually	Pass raw input directly to pipe.predict()
Data Leakage Risk
	Higher if transformations are fit improperly	Prevented by encapsulating fit and transform


Getting Started


Prerequisites

Ensure you have Python 3.8+ installed along with the required libraries:
bash
pip install numpy pandas scikit-learn jupyter
Use code with caution.

Usage

1. Clone the repository:bash
git clone <your-repository-url>
cd "Pipelines in Machine Larning"
Use code with caution.
2. Explore the notebooks:
	• Run without_using_pipeline.ipynb followed by predict_without_pipeline.ipynb to see the manual workflow.
	• Run using_pipeline.ipynb followed by predict_using_pipeline.ipynb to see the streamlined pipeline workflow.

Technologies Used

• Python
• Pandas & NumPy (Data manipulation)
• Scikit-Learn (Pipeline, ColumnTransformer, SimpleImputer, OneHotEncoder, DecisionTreeClassifier / estimator)
• Pickle (Model serialization)
• Jupyter Notebook