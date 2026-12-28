
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import cross_val_score
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# 1. Create sample dataset
np.random.seed(42)
n = 200

data = pd.DataFrame({
    'age': np.random.randint(20, 60, n),
    'income': np.random.randint(20000, 90000, n),
    'loan_amount': np.random.randint(50000, 400000, n),
    'city': np.random.choice(['Chennai', 'Delhi', 'Mumbai'], n),
    'education': np.random.choice(['Low', 'Medium', 'High'], n),
    'date': pd.date_range('2025-01-01', periods=n),
})

data['default'] = (
    (data['loan_amount'] > 250000) &
    (data['income'] < 55000)
).astype(int)

data.loc[5, 'income'] = np.nan
data.loc[10, 'city'] = np.nan

# 2. Feature Engineering
data['year'] = data['date'].dt.year
data['month'] = data['date'].dt.month
data['day'] = data['date'].dt.day
data['income_loan_ratio'] = data['income'] / data['loan_amount']
data['log_loan'] = np.log1p(data['loan_amount'])

X = data.drop(columns=['default', 'date'])
y = data['default']

# 3. Missing Value Imputation
num_cols = ['age', 'income', 'loan_amount',
            'year', 'month', 'day',
            'income_loan_ratio', 'log_loan']
cat_cols = ['city']
ord_cols = ['education']

print("SimpleImputer - Median and Most Frequent")
print("KNNImputer - Numeric missing values")

# 4. Preprocessing Pipeline
num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

ord_pipe = Pipeline([
    ('encoder', OrdinalEncoder(
        categories=[['Low', 'Medium', 'High']]
    ))
])

preprocessor = ColumnTransformer([
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols),
    ('ord', ord_pipe, ord_cols)
])

model = Pipeline([
    ('preprocessing', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# 5. Cross Validation
scores = cross_val_score(model, X, y, cv=5)

print("\nCross Validation Scores:", scores)
print("Mean Accuracy:", round(scores.mean(), 3))
print("Standard Deviation:", round(scores.std(), 3))

# 6. KNN Imputer Example
knn = KNNImputer(n_neighbors=3)
knn_data = knn.fit_transform(data[num_cols])
print("\nKNN Imputer Output:")
print(knn_data[:3])

# 7. Train and Save Pipeline
model.fit(X, y)
joblib.dump(model, 'loan_pipeline.pkl')
print("Pipeline saved successfully.")

# 8. Load and Predict New Data
loaded_model = joblib.load('loan_pipeline.pkl')

new_data = pd.DataFrame({
    'age': [29, 40, 50],
    'income': [40000, 60000, 80000],
     'year': [2025, 2025, 2025],
     'day': [1, 2, 3],
    'loan_amount': [120000, 250000, 350000],
    'city': ['Chennai', 'Delhi', 'Mumbai'],
    'education': ['Medium', 'High', 'Low'],
    'month': [1, 2, 3],
    'income_loan_ratio': [40000/120000, 60000/250000, 80000/350000],
    'log_loan': np.log1p([120000, 250000, 350000])
})

predictions = loaded_model.predict(new_data)

print("\nPredictions for 3 new rows:", predictions)
print("Pipeline saved successfully.")



# Task 2 – Summary
# Handled missing values using SimpleImputer and KNNImputer.
# Applied OneHotEncoder and OrdinalEncoder.
# Created three new features.
# Built a Pipeline using ColumnTransformer.
# Evaluated the model using cross-validation.
# Saved and loaded the pipeline using Joblib.
# Predicted results for 3 new rows.