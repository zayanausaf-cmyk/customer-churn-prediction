
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# load the data
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("original shape:", df.shape)
print(df.head())

# clean up the data
# customerID is unique to each customer so it won't help with prediction
df = df.drop('customerID', axis=1)

# convert TotalCharges into numbers
# some entries contain blank spaces
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)

print("\nmissing values:")
print(df.isnull().sum())

# remove rows with missing values
df = df.dropna()

print("\nshape after cleaning:", df.shape)


# 1. looking at churn patterns

# churn rate across different contract types
contract_churn = df.groupby('Contract')['Churn'].apply(
    lambda x: (x == 'Yes').mean()
)

print("\nchurn rate by contract:")
print(contract_churn)

plt.figure(figsize=(8, 5))
contract_churn.plot(kind='bar', color='skyblue')
plt.title('churn rate by contract type')
plt.ylabel('churn rate')
plt.xlabel('contract type')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# checking how tenure relates to churn
plt.figure(figsize=(8, 5))
sns.histplot(
    data=df,
    x='tenure',
    hue='Churn',
    bins=30,
    element='step',
    stat='density',
    common_norm=False
)
plt.title('customer tenure by churn status')
plt.xlabel('tenure (months)')
plt.tight_layout()
plt.show()


# 2. preparing the data

X = df.drop('Churn', axis=1)
y = df['Churn'].map({'Yes': 1, 'No': 0})

# separate numerical and categorical columns
numeric_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(
    include=['object', 'category']
).columns

# scale numerical data and encode categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ]
)

# split the data while keeping the churn proportions similar
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. training the model

model = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)


# 4. checking how well it performs

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\naccuracy:", round(accuracy_score(y_test, predictions), 3))

print("\nclassification report:")
print(classification_report(y_test, predictions))

print("\nroc-auc score:", round(
    roc_auc_score(y_test, probabilities), 3
))


# confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title('confusion matrix')
plt.xlabel('predicted')
plt.ylabel('actual')
plt.tight_layout()
plt.show()
