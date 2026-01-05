# 1.1 Data Preprocessing (5 marks)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("dementia.csv")

# Replace Yes/No with 1/0 before any processing
df = df.replace({'Yes': 1, 'No': 0})

# Handle missing values
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

imputer_num = SimpleImputer(strategy='mean')
imputer_cat = SimpleImputer(strategy='most_frequent')

df[num_cols] = imputer_num.fit_transform(df[num_cols])
df[cat_cols] = imputer_cat.fit_transform(df[cat_cols])

# Encode categorical variables
df = pd.get_dummies(df, columns=['Gender', 'Ethnicity', 'EducationLevel', 'DoctorInCharge'], drop_first=True)

# Define features and target
X = df.drop(['PatientID', 'Diagnosis'], axis=1)
y = df['Diagnosis']

# Ensure target variable is numeric
y = y.replace({'Yes': 1, 'No': 0})

# Scale features — MinMaxScaler for chi2
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 1.2 Feature Selection (10 marks)
# (a) Filter-based — SelectKBest (Chi-Squared)
selector_kbest = SelectKBest(score_func=chi2, k=10)
X_new = selector_kbest.fit_transform(X_scaled, y)
selected_features_kbest = X.columns[selector_kbest.get_support()]
print("SelectKBest Features:", selected_features_kbest)

# (b) Wrapper-based — Recursive Feature Elimination (RFE)
model = LogisticRegression(max_iter=1000)
rfe = RFE(model, n_features_to_select=10)
X_rfe = rfe.fit_transform(X_scaled, y)
selected_features_rfe = X.columns[rfe.support_]
print("RFE Features:", selected_features_rfe)
