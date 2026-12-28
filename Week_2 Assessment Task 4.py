
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import *
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# 1. Create dataset
X, y = make_classification(n_samples=1000, n_features=8,
                           random_state=42)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42)

# 2. Create and tune models
lr = make_pipeline(StandardScaler(), LogisticRegression())
dt = DecisionTreeClassifier(max_depth=5, random_state=42)

rf = GridSearchCV(RandomForestClassifier(random_state=42),
    {'n_estimators':[50,100], 'max_depth':[5,10],
     'min_samples_split':[2,5]}, cv=3, scoring='f1')

xgb = RandomizedSearchCV(XGBClassifier(eval_metric='logloss'),
    {'n_estimators':[50,100,150], 'max_depth':[3,5,7],
     'learning_rate':[0.01,0.1,0.2]},
    n_iter=15, cv=3, scoring='f1', random_state=42)

rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)

print("RF Best Parameters:", rf.best_params_)
print("XGB Best Parameters:", xgb.best_params_)

models = {
    "Logistic": lr, "Decision Tree": dt,
    "Random Forest": rf.best_estimator_,
    "XGBoost": xgb.best_estimator_
}

# 3. Classification metrics
scores = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_val)

    scores[name] = f1_score(y_val, pred)

    print("\n", name)
    print("Accuracy:", accuracy_score(y_val, pred))
    print("Precision:", precision_score(y_val, pred))
    print("Recall:", recall_score(y_val, pred))
    print("F1:", f1_score(y_val, pred))
    print("Confusion Matrix:\n", confusion_matrix(y_val, pred))

# 4. ROC curves
plt.figure(figsize=(7,5))

for name in ["Logistic", "Random Forest", "XGBoost"]:
    prob = models[name].predict_proba(X_val)[:,1]
    fpr, tpr, _ = roc_curve(y_val, prob)
    auc = roc_auc_score(y_val, prob)
    plt.plot(fpr, tpr, label=f"{name} AUC={auc:.2f}")

plt.plot([0,1], [0,1], '--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# 5. Decision threshold
best = models[max(scores, key=scores.get)]
prob = best.predict_proba(X_val)[:,1]

for t in np.arange(0.01, 1, 0.01):
    pred = (prob >= t).astype(int)
    if recall_score(y_val, pred) >= 0.75:
        print("Threshold:", round(t,2))
        print("Recall:", recall_score(y_val, pred))
        print("Precision:", precision_score(y_val, pred))
        break

# 6. Final classification test
test_pred = best.predict(X_test)
print("\nBest Model Test Accuracy:", accuracy_score(y_test, test_pred))

# 7. Regression metrics and baseline
Xr, yr = make_regression(n_samples=500, n_features=5,
                         noise=20, random_state=42)

A, B, C, D = train_test_split(Xr, yr, test_size=0.4, random_state=42)

reg = LinearRegression()
reg.fit(A, C)
p = reg.predict(B)
base = np.full(len(D), C.mean())

print("\nRegression MAE:", mean_absolute_error(D, p))
print("Regression RMSE:", np.sqrt(mean_squared_error(D, p)))
print("Regression R2:", r2_score(D, p))
print("Baseline MAE:", mean_absolute_error(D, base))

# Final regression test
print("Test R2:", reg.score(B, D))

# Accuracy can be misleading when one class has more samples.
# A model may predict the majority class and still get high accuracy.
# Precision measures correct positive predictions.
# Recall measures how many actual positive cases are detected.