# 2.1 Implement Models
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

# -----------------------------
# Load and preprocess data
# -----------------------------
df = pd.read_csv("dementia.csv")

# Convert 'Yes'/'No' to 1/0
df = df.replace({'Yes': 1, 'No': 0})

# One-hot encode categorical columns
df = pd.get_dummies(df, columns=['Gender', 'Ethnicity', 'EducationLevel', 'DoctorInCharge'], drop_first=True)

# Separate features and target
X = df.drop(['PatientID', 'Diagnosis'], axis=1)
y = df['Diagnosis']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data into train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# -----------------------------
# (a) Logistic Regression
# -----------------------------
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# -----------------------------
# (b) Decision Tree
# -----------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

# -----------------------------
# 2.2 Evaluation (15 marks)
# -----------------------------
print("=== Logistic Regression ===")
print(classification_report(y_test, y_pred_lr))
print("\n=== Decision Tree ===")
print(classification_report(y_test, y_pred_dt))
