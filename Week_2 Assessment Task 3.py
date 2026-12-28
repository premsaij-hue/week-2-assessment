
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, silhouette_score

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from xgboost import XGBClassifier

# 1. Create dataset
X, y = make_classification(
    n_samples=1000, n_features=8,
    n_informative=5, random_state=42
)

X = pd.DataFrame(X, columns=[f'Feature_{i}' for i in range(1, 9)])

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5,
    random_state=42, stratify=y_temp
)

# 2. Classification models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, oob_score=True,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, max_depth=3,
        learning_rate=0.05, eval_metric='logloss',
        early_stopping_rounds=10, random_state=42
    )
}

results = {}
trained_models = {}

for name, model in models.items():

    imputer = SimpleImputer()
    scaler = StandardScaler()

    Xtr = pd.DataFrame(
        scaler.fit_transform(imputer.fit_transform(X_train)),
        columns=X.columns
    )
    Xv = pd.DataFrame(
        scaler.transform(imputer.transform(X_val)),
        columns=X.columns
    )

    if name == "XGBoost":
        model.fit(
            Xtr, y_train,
            eval_set=[(Xv, y_val)],
            verbose=False
        )
    else:
        model.fit(Xtr, y_train)

    score = accuracy_score(y_val, model.predict(Xv))
    results[name] = score
    trained_models[name] = model

    print(name, "Validation Accuracy:", round(score, 3))

    if name == "Random Forest":
        print("OOB Score:", round(model.oob_score_, 3))

# 3. Logistic Regression probabilities
log_model = trained_models["Logistic Regression"]

print("\nLogistic Regression Probabilities:")
print(log_model.predict_proba(Xv[:5]))
print("Predictions:", log_model.predict(Xv[:5]))

# 4. Feature importance
for name in ["Random Forest", "XGBoost"]:
    model = trained_models[name]
    importance = model.feature_importances_
    top = np.argsort(importance)[-5:][::-1]

    print("\nTop 5 Features:", name)
    for i in top:
        print(X.columns[i], round(importance[i], 3))

# 5. Regression models
rng = np.random.default_rng(42)
loan_amount = (
    100000 + X["Feature_1"] * 10000
    + X["Feature_2"] * 5000
    + rng.normal(0, 5000, len(X))
)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1),
    "Lasso": Lasso(alpha=100)
}

print("\nRegression Coefficients:")

for name, model in reg_models.items():
    model.fit(X, loan_amount)
    print(name, np.round(model.coef_, 2))

print("Lasso Zero Coefficients:",
      np.sum(reg_models["Lasso"].coef_ == 0))

# 6. K-Means clustering
cluster_data = StandardScaler().fit_transform(
    X[["Feature_1", "Feature_2", "Feature_3"]]
)

inertia = []
silhouette = []

for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(cluster_data)

    inertia.append(km.inertia_)
    silhouette.append(silhouette_score(cluster_data, labels))

    print(f"K={k}, Silhouette Score={silhouette[-1]:.3f}")

# 7. Elbow and silhouette plots
plt.plot(range(2, 9), inertia, marker='o')
plt.title("Elbow Curve")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.savefig("elbow_curve.png")
plt.show()

plt.plot(range(2, 9), silhouette, marker='o')
plt.title("Silhouette Scores")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.savefig("silhouette_plot.png")
plt.show()

# 8. Results table
print("\nClassification Results:")
print(pd.DataFrame(
    results.items(),
    columns=["Model", "Validation Score"]
))

print("\nCustomer segments are groups with similar numeric features.")




# Task 3 - Explanation
# Trained classification and regression models.
# Compared model performance and coefficients.
# Used K-Means for customer segmentation.
# Plotted elbow and silhouette results.
# Selected models based on their performance.