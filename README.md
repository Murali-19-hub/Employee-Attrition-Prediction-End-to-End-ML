# Employee-Attrition-Prediction-End-to-End-M

An end-to-end Machine Learning project that predicts whether an employee is likely to **Leave** or **Stay** using employee-related information. The project includes data analysis, feature engineering, feature selection, model optimization, an interactive Streamlit application, and prediction logging.

## 1. Problem Statement

Employee attrition is a significant challenge for organizations because employee turnover can affect productivity, recruitment costs, team performance, and organizational stability.

The objective of this project is to develop a Machine Learning classification system that predicts employee attrition based on employee-related attributes.

The target variable is **Attrition**, which contains two classes:

- **Left** – The employee has left the organization.
- **Stayed** – The employee has stayed with the organization.

The goal is to build a model that can identify employees who are more likely to leave, helping organizations better understand potential attrition patterns.

## 2. Approach

The project was developed through four sprints.

### Sprint 1 – Data Collection, Cleaning and Exploratory Data Analysis

- Loaded and inspected the employee attrition dataset.
- Examined dataset structure, data types, missing values, and duplicate records.
- Performed univariate, bivariate, and multivariate analysis.
- Studied numerical and categorical feature distributions.
- Conducted correlation analysis and outlier detection.
- Applied categorical encoding and numerical feature scaling.

### Sprint 2 – Model Building and Evaluation

Implemented and evaluated multiple classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- Naive Bayes

Compared the models using accuracy, precision, recall, and F1-score.

Random Forest was selected for further optimization based on its overall performance.

### Sprint 3 – Feature Engineering and Model Optimization

- Created a new feature called **Promotion Rate**, calculated using the number of promotions divided by years at the company. Zero-tenure cases were handled to avoid division by zero.
- Performed feature selection using correlation analysis, feature importance, and Recursive Feature Elimination (RFE).
- Reduced the transformed feature set from 34 to 15 features.
- Applied GridSearchCV and RandomizedSearchCV for Random Forest hyperparameter tuning.
- Evaluated the final optimized model on unseen test data.
- Saved the trained preprocessing, feature-selection, and classification pipeline using Pickle.

### Sprint 4 – Streamlit Application and MLOps

- Integrated preprocessing, feature selection, and the trained Random Forest model into a single Scikit-learn pipeline.
- Developed an interactive Streamlit application for employee information input and attrition prediction.
- Automatically calculated Promotion Rate from the entered employee information.
- Displayed the predicted class and probability of leaving or staying.
- Implemented prediction logging using CSV.
- Developed a monitoring dashboard displaying prediction counts, percentages, and prediction history.
- Managed project files and large model storage using Git, GitHub, and Git LFS.

## 3. Results

The final optimized Random Forest Classifier was evaluated on unseen test data.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 74.68% |
| Precision (Left) | 73.89% |
| Recall (Left) | 72.30% |
| F1-Score (Left) | 73.09% |

**Final Model:** Random Forest Classifier

**Feature Selection:** Recursive Feature Elimination (15 selected transformed features)

**Hyperparameter Tuning:** GridSearchCV and RandomizedSearchCV

The final model provides a classification-based prediction of whether an employee is likely to leave or stay. The Streamlit application also displays prediction probabilities to help interpret individual predictions.

*Note: Model predictions are estimates and do not guarantee actual employee behavior. The monitoring dashboard summarizes generated predictions; it does not measure prediction accuracy against actual employee outcomes.*

## 4. How to Run the Project

### Prerequisites

- Python installed
- Git installed
- Git LFS installed
- Basic knowledge of Python and Machine Learning

### Step 1 – Clone the Repository

```bash
git clone https://github.com/Murali-19-hub/Employee-Attrition-Prediction-End-to-End-ML.git
```

### Step 2 – Navigate to the Project Directory

```bash
cd Employee-Attrition-Prediction-End-to-End-ML
```

### Step 3 – Download the Machine Learning Model Using Git LFS

```bash
git lfs install
git lfs pull
```

### Step 4 – Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 5 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6 – Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser. If it does not open automatically, visit:

```text
http://localhost:8501
```

## 5. Project Structure

```text
Employee-Attrition-Prediction-End-to-End-ML/
│
├── app.py
├── employee_attrition_model.pkl
├── Employee Attrition.csv
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
└── notebooks/
    └── Employment_Attritioin.ipynb
```

## 6. Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model:** Random Forest Classifier
- **Model Optimization:** GridSearchCV, RandomizedSearchCV
- **Feature Selection:** RFE
- **Web Application:** Streamlit
- **Model Serialization:** Pickle
- **Version Control:** Git and GitHub
- **Large File Storage:** Git LFS

## 7. Future Improvements

- Deploy the application to a cloud platform.
- Integrate actual employee outcomes to evaluate prediction performance.
- Introduce model performance monitoring and drift detection.
- Improve model performance through further experimentation.

---

**Project:** Employee Attrition Prediction System  
**Type:** End-to-End Machine Learning Classification Project
