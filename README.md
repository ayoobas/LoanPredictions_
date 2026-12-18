# 💰 Machine Learning-Based Loan Prediction System

A Machine Learning-based Loan Prediction System developed using Python and Google Colab to analyze loan application data and predict loan approval outcomes based on applicants' financial and demographic information.

The project implements Synthetic Minority Over-sampling Technique (SMOTE) to address class imbalance and reduce majority-class bias during model training.

Multiple machine learning classification algorithms, including ExtraTreesClassifier, RandomTreeClassifier, DecisionTreeClassifier, and LogisticRegression, were trained and evaluated, with ExtraTreesClassifier selected as the final model for loan approval prediction.

The project demonstrates the practical application of machine learning, exploratory data analysis, data preprocessing, class imbalance handling, model comparison, and predictive analytics in the financial sector.

## 🚀 Features

- Loan approval prediction using machine learning
- Exploratory Data Analysis (EDA)
- Financial and demographic data analysis
- Data cleaning and preprocessing
- Categorical feature encoding
- Class imbalance handling using SMOTE
- Multiple machine learning model training
- Classification model comparison
- ExtraTreesClassifier model development
- Model performance evaluation
- Financial predictive analytics
- Google Colab development environment

## 🎯 Project Objectives

- Develop a machine learning model for loan approval prediction.
- Analyze financial attributes associated with loan approval.
- Identify relationships between applicant characteristics and loan outcomes.
- Address class imbalance using SMOTE.
- Train and evaluate multiple classification algorithms.
- Compare machine learning model performance.
- Develop the final prediction model using ExtraTreesClassifier.
- Demonstrate the application of machine learning in financial decision-support research.

## 🏗️ Technologies Used

| Technology             | Purpose                                |
| ---------------------- | -------------------------------------- |
| Python                 | Machine learning and data analysis     |
| Google Colab           | Cloud-based development environment    |
| Pandas                 | Data manipulation and preprocessing    |
| NumPy                  | Numerical and statistical computations |
| Scikit-learn           | Machine learning model development     |
| Imbalanced-learn       | Handling imbalanced datasets           |
| SMOTE                  | Synthetic minority-class oversampling  |
| Matplotlib             | Data visualization                     |
| Seaborn                | Statistical data visualization         |
| ExtraTreesClassifier   | Final classification model             |
| RandomTreeClassifier   | Classification model comparison        |
| DecisionTreeClassifier | Decision tree classification           |
| LogisticRegression     | Statistical binary classification      |
| GitHub                 | Source code management                 |

## 📂 Dataset Description

The project utilizes loan application data containing financial, demographic, and employment-related information to predict loan approval outcomes.

A typical loan prediction dataset contains the following attributes:

| Feature           | Description                            |
| ----------------- | -------------------------------------- |
| Loan_ID           | Unique loan application identifier     |
| Gender            | Applicant's gender                     |
| Married           | Applicant's marital status             |
| Dependents        | Number of dependents                   |
| Education         | Applicant's educational qualification  |
| Self_Employed     | Employment status                      |
| ApplicantIncome   | Applicant's income                     |
| CoapplicantIncome | Co-applicant's income                  |
| LoanAmount        | Requested loan amount                  |
| Loan_Amount_Term  | Loan repayment duration                |
| Credit_History    | Applicant's credit history indicator   |
| Property_Area     | Applicant's property location category |
| Loan_Status       | Loan approval outcome                  |

### Target Variable

| Loan Status | Encoded Value | Description       |
| ----------- | ------------: | ----------------- |
| Y           |             1 | Loan approved     |
| N           |             0 | Loan not approved |

## 🔍 Exploratory Data Analysis (EDA)

Exploratory data analysis helps identify patterns, relationships, distributions, and potential factors associated with historical loan approval outcomes.

### Applicant Analysis

- Applicant income distribution
- Employment status analysis
- Educational qualification analysis
- Number of dependents
- Co-applicant income analysis

### Financial Analysis

- Loan amount distribution
- Credit history analysis
- Loan repayment duration
- Relationship between income and loan amount
- Historical loan approval and rejection rates

### Statistical Analysis

- Dataset summary statistics
- Missing value analysis
- Feature correlation analysis
- Target variable distribution
- Outlier identification
- Class imbalance identification

### Example Exploratory Data Analysis

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("loan_prediction.csv")

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

print(df["Loan_Status"].value_counts())

sns.countplot(
    data=df,
    x="Loan_Status"
)

plt.title("Loan Approval Distribution")
plt.show()
```

## 🧹 Data Cleaning and Preprocessing

Data preprocessing prepares the dataset for machine learning model development.

Typical preprocessing activities include:

- Identifying and handling missing values
- Removing unnecessary columns
- Identifying duplicate records
- Converting categorical variables into numerical representations
- Examining numerical feature distributions
- Separating independent and dependent variables
- Splitting the dataset into training and testing sets
- Handling class imbalance using SMOTE
- Preparing data for machine learning classification

### Example Dataset Preparation

```python
df = df.drop(columns=["Loan_ID"], errors="ignore")

df = df.dropna(subset=["Loan_Status"])

X = df.drop(columns=["Loan_Status"])

y = df["Loan_Status"].map({
    "Y": 1,
    "N": 0
})
```

### Training and Testing Dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The training dataset is used for model development, while the testing dataset is reserved for evaluating model performance on unseen observations.

## ⚖️ Handling Class Imbalance Using SMOTE

Synthetic Minority Over-sampling Technique (SMOTE) is a resampling technique provided by the Imbalanced-learn library.

Loan application datasets may contain significantly more approved applications than rejected applications, or vice versa. This imbalance can cause machine learning models to favor the majority class.

SMOTE addresses this challenge by generating synthetic minority-class observations based on neighboring minority-class samples rather than simply duplicating existing records.

### Benefits of SMOTE

- Balances the training dataset.
- Increases minority-class representation.
- Reduces majority-class dominance during model training.
- Supports improved learning of minority-class patterns.
- May improve minority-class recall.
- Supports more comprehensive classification model evaluation.

### Example SMOTE Implementation

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

# X_train_processed must contain numerical,
# preprocessed training features.

X_resampled, y_resampled = smote.fit_resample(
    X_train_processed,
    y_train
)

print("Before SMOTE:")
print(y_train.value_counts())

print("After SMOTE:")
print(y_resampled.value_counts())
```

SMOTE is applied exclusively to the training dataset to prevent data leakage and maintain the integrity of model evaluation.

For datasets containing both numerical and categorical features, SMOTENC can be considered to avoid generating invalid intermediate categorical values.

SMOTE addresses class imbalance but does not automatically eliminate demographic bias or guarantee fairness in lending decisions.

## 🤖 Machine Learning Models

Multiple supervised machine learning algorithms were trained and evaluated to identify a suitable model for loan approval prediction.

### 1. ExtraTreesClassifier

ExtraTreesClassifier, also known as Extremely Randomized Trees, is an ensemble machine learning algorithm that combines multiple randomized decision trees to generate classification predictions.

The algorithm introduces randomness into feature selection and splitting thresholds, helping reduce variance and improve generalization.

**Advantages:**

- Supports complex nonlinear relationships.
- Combines predictions from multiple decision trees.
- Helps reduce model variance.
- Supports feature importance analysis.
- Suitable for classification involving structured financial data.

### 2. RandomTreeClassifier

A randomized tree-based classification approach introduces randomness during decision tree construction to generate classification predictions.

**Advantages:**

- Supports nonlinear classification.
- Introduces randomness during model development.
- Captures relationships between financial attributes.
- Provides an alternative tree-based classification approach.

### 3. DecisionTreeClassifier

DecisionTreeClassifier is a supervised machine learning algorithm that uses a tree-like structure to classify observations based on feature values and decision rules.

**Advantages:**

- Easy to understand and interpret.
- Supports nonlinear relationships.
- Requires relatively little feature scaling.
- Provides interpretable decision rules.
- Supports feature importance analysis.

### 4. LogisticRegression

LogisticRegression is a statistical machine learning algorithm commonly used for binary classification problems.

The algorithm estimates the probability that an observation belongs to a particular target class.

**Advantages:**

- Simple and computationally efficient.
- Suitable for binary classification.
- Provides interpretable model coefficients.
- Supports probability-based predictions.
- Provides a useful baseline for model comparison.

## 📊 Machine Learning Model Comparison

| Model                  | Algorithm Type                 | Project Status        |
| ---------------------- | ------------------------------ | --------------------- |
| ExtraTreesClassifier   | Ensemble learning              | Selected final model  |
| RandomTreeClassifier   | Randomized tree classification | Trained and evaluated |
| DecisionTreeClassifier | Decision tree learning         | Trained and evaluated |
| LogisticRegression     | Statistical classification     | Trained and evaluated |

## 🔄 Machine Learning Pipeline

The following example demonstrates how numerical and categorical preprocessing, class imbalance handling, and machine learning classification can be combined into a structured workflow.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

numerical_features = X_train.select_dtypes(
    include="number"
).columns

categorical_features = X_train.select_dtypes(
    exclude="number"
).columns

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

models = {
    "ExtraTreesClassifier": ExtraTreesClassifier(
        n_estimators=100,
        random_state=42
    ),

    "DecisionTreeClassifier": DecisionTreeClassifier(
        random_state=42
    ),

    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}
```

### Model Training and Evaluation

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.base import clone

results = []
trained_models = {}

for name, model in models.items():

    pipeline = ImbPipeline([
        ("preprocessor", clone(preprocessor)),
        ("smote", SMOTE(random_state=42)),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1-Score": f1_score(
            y_test, y_pred, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

print(results_df.sort_values(
    by="F1-Score",
    ascending=False
))
```

This illustrative pipeline includes the three classifiers available under the specified Scikit-learn class names. RandomTreeClassifier requires the appropriate library or custom implementation used in the original project.

For mixed categorical and numerical datasets, a SMOTENC-based pipeline is preferable to applying ordinary SMOTE after one-hot encoding.

## 🏆 Final Model: ExtraTreesClassifier

ExtraTreesClassifier was selected as the final machine learning model for loan approval prediction following the training and evaluation of multiple classification algorithms.

### Example Final Model Development

```python
final_model = ImbPipeline([
    ("preprocessor", clone(preprocessor)),
    ("smote", SMOTE(random_state=42)),
    ("classifier", ExtraTreesClassifier(
        n_estimators=100,
        random_state=42
    ))
])

final_model.fit(X_train, y_train)

y_pred = final_model.predict(X_test)
```

### Reasons for Considering ExtraTreesClassifier

- Ensemble-based classification approach
- Ability to capture complex feature relationships
- Support for multidimensional financial datasets
- Reduced variance through randomized tree construction
- Feature importance analysis capabilities
- Support for binary classification problems

## 📈 Model Performance Evaluation

The classification models can be evaluated using the following performance metrics:

| Metric            | Description                                                   |
| ----------------- | ------------------------------------------------------------- |
| Accuracy          | Proportion of correctly classified loan applications          |
| Precision         | Proportion of predicted approvals that were actually approved |
| Recall            | Proportion of actual approvals correctly identified           |
| F1-Score          | Harmonic mean of precision and recall                         |
| Balanced Accuracy | Average recall across both target classes                     |
| Confusion Matrix  | Distribution of correct and incorrect predictions             |
| ROC-AUC           | Ability to distinguish between approval and rejection classes |

### Example Final Model Evaluation

```python
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    roc_auc_score
)

print("Accuracy:")
print(accuracy_score(y_test, y_pred))

print("Balanced Accuracy:")
print(balanced_accuracy_score(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

y_probability = final_model.predict_proba(X_test)[:, 1]

print("ROC-AUC:")
print(roc_auc_score(y_test, y_probability))
```

## 📉 Confusion Matrix Visualization

The confusion matrix provides a detailed representation of correct and incorrect loan classification outcomes.

```python
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Rejected", "Approved"],
    yticklabels=["Rejected", "Approved"]
)

plt.xlabel("Predicted Outcome")
plt.ylabel("Actual Outcome")
plt.title("ExtraTreesClassifier Confusion Matrix")

plt.show()
```

| Classification | Description                                     |
| -------------- | ----------------------------------------------- |
| True Positive  | Approved loan correctly predicted as approved   |
| True Negative  | Rejected loan correctly predicted as rejected   |
| False Positive | Rejected loan incorrectly predicted as approved |
| False Negative | Approved loan incorrectly predicted as rejected |

## 📊 Feature Importance Analysis

ExtraTreesClassifier provides feature importance scores that can help identify which variables contribute most to the model's predictions.

### Example Feature Importance Visualization

```python
feature_names = final_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = final_model.named_steps[
    "classifier"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("ExtraTreesClassifier Feature Importance")
plt.show()
```

Feature importance scores describe model behavior and should not be interpreted as proof that particular applicant characteristics cause loan approval or rejection.

## 💾 Model Serialization

The trained machine learning pipeline can be serialized using Joblib for subsequent prediction and integration into other applications.

### Save the Model

```python
import joblib

joblib.dump(
    final_model,
    "loan_prediction_model.pkl"
)
```

### Load the Model

```python
loaded_model = joblib.load(
    "loan_prediction_model.pkl"
)
```

Saving the complete pipeline preserves both the preprocessing configuration and the trained classification model.

Only load serialized model files from trusted sources.

## 🏛️ System Architecture

```text
             Loan Application Dataset
                        │
                        ▼
                 Data Collection
                        │
                        ▼
           Exploratory Data Analysis
                        │
                        ▼
             Initial Data Cleaning
                        │
                        ▼
              Train-Test Splitting
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
         Training Data       Testing Data
              │                   │
              ▼                   │
      Feature Preprocessing       │
              │                   │
              ▼                   │
        SMOTE Resampling          │
              │                   │
              ▼                   │
       Machine Learning           │
         Model Training           │
              │                   │
              ├── ExtraTrees      │
              ├── RandomTree      │
              ├── DecisionTree    │
              └── LogisticRegression
              │                   │
              ▼                   ▼
       Model Comparison and Evaluation
                        │
                        ▼
          ExtraTreesClassifier Selection
                        │
                        ▼
              Final Prediction Model
                        │
                        ▼
            Loan Approval Prediction
```

## 📁 Project Structure

Illustrative project structure:

```text
loan_prediction/
│
├── data/
│   └── loan_prediction.csv
│
├── notebooks/
│   └── loan_prediction.ipynb
│
├── models/
│   └── loan_prediction_model.pkl
│
├── reports/
│   └── model_comparison.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ☁️ Running the Project Using Google Colab

Google Colab provides a cloud-based environment for Python programming, data analysis, machine learning model development, and experimentation.

### 1. Open Google Colab

Visit:

[https://colab.research.google.com/](https://colab.research.google.com/)

### 2. Upload the Notebook

Upload the `loan_prediction.ipynb` notebook or open it directly from the GitHub repository.

### 3. Install Required Libraries

```python
!pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib
```

### 4. Upload the Dataset

```python
from google.colab import files

uploaded = files.upload()
```

### 5. Load the Dataset

```python
import pandas as pd

df = pd.read_csv("loan_prediction.csv")

df.head()
```

### 6. Execute the Notebook

Run the notebook cells sequentially to perform:

- Data analysis
- Data cleaning
- Feature preprocessing
- SMOTE resampling
- Machine learning model training
- Model comparison
- Performance evaluation
- Final model development

## ⚙️ Local Installation and Configuration

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/loan_prediction.git

cd loan_prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv env
```

Activate the environment on Windows:

```bash
env\Scripts\activate
```

On Linux/macOS:

```bash
source env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib notebook
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the loan prediction notebook and execute the cells sequentially.

## 🔄 Project Workflow

1. Collect and load historical loan application data.
2. Examine dataset structure and statistical properties.
3. Perform exploratory data analysis.
4. Clean and prepare the dataset.
5. Separate independent features and the target variable.
6. Split the dataset into training and testing sets.
7. Perform feature preprocessing using training data.
8. Apply SMOTE to address training class imbalance.
9. Train multiple machine learning classification algorithms.
10. Evaluate model performance.
11. Compare classification results.
12. Select ExtraTreesClassifier as the final model.
13. Generate loan approval predictions.
14. Analyze model performance and feature importance.

## 🏆 Project Achievements

- Developed a machine learning-based Loan Prediction System using Google Colab.
- Conducted exploratory analysis of loan application data.
- Implemented SMOTE to address class imbalance.
- Trained and evaluated ExtraTreesClassifier, RandomTreeClassifier, DecisionTreeClassifier, and LogisticRegression.
- Selected ExtraTreesClassifier as the final prediction model.
- Demonstrated practical data preprocessing and classification techniques.
- Applied ensemble learning to financial predictive analytics.
- Demonstrated machine learning model comparison and evaluation.
- Established a foundation for intelligent financial decision-support research.

## 🛡️ Responsible AI and Fair Lending

Machine learning models used in financial services require careful evaluation to prevent discriminatory or unfair lending outcomes.

Important considerations include:

- Evaluating model performance across relevant demographic groups.
- Protecting confidential applicant information.
- Assessing historical and demographic bias.
- Reviewing the appropriateness of sensitive applicant attributes.
- Maintaining transparency and explainability.
- Conducting independent model validation.
- Ensuring compliance with applicable lending and data protection regulations.
- Maintaining appropriate human oversight.

The project is intended for educational and financial predictive analytics research and is not a validated system for autonomous lending decisions.

## 👨‍💻 Author

**AI/ML Engineer & Django Developer**

Specializing in Python, Data Analysis, Machine Learning, Deep Learning, Django, Django REST Framework, FastAPI, Agentic AI, intelligent automation, Docker, and AWS cloud deployment.

**GitHub:** https://github.com/ayoobas

## 📌 Conclusion

The Machine Learning-Based Loan Prediction System demonstrates the practical application of data analysis, SMOTE resampling, supervised machine learning, and ensemble classification in financial predictive analytics.

By training and evaluating ExtraTreesClassifier, RandomTreeClassifier, DecisionTreeClassifier, and LogisticRegression, the project demonstrates a comparative approach to machine learning model development.

The selection of ExtraTreesClassifier as the final prediction model establishes a foundation for intelligent loan approval prediction, financial data analysis, and data-driven financial decision-support research.

