
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

# Create dataset
X, y = make_classification(n_samples=1000, random_state=42)

# Train, validation and test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# Decision Tree - Overfitting
depths = [1, 3, 5, 10, None]
train_acc, val_acc = [], []

for d in depths:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    model.fit(X_train, y_train)

    train_acc.append(accuracy_score(y_train, model.predict(X_train)))
    val_acc.append(accuracy_score(y_val, model.predict(X_val)))

    print("Depth:", d, "Train:", round(train_acc[-1], 3),
          "Validation:", round(val_acc[-1], 3))

plt.plot(range(5), train_acc, marker='o', label="Training")
plt.plot(range(5), val_acc, marker='o', label="Validation")
plt.xticks(range(5), depths)
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting")
plt.legend()
plt.show()

# 5-Fold Cross Validation
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
scores = cross_val_score(lr, X_train, y_train, cv=5)

print("\nCross Validation Scores:", scores)
print("Mean:", round(scores.mean(), 3))
print("Standard Deviation:", round(scores.std(), 3))

# Data Leakage
scaler = StandardScaler()
X_wrong = scaler.fit_transform(X)  # Incorrect: scaling before split

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nIncorrect: Scaled before splitting.")
print("Correct: Fit scaler on training data only.")

# ML Problem Classification
print("\nML Problem Classification")
print("Spam Detection - Supervised")
print("Customer Segmentation - Unsupervised")
print("House Price Prediction - Supervised")
print("Anomaly Detection - Unsupervised")

# ML Workflow
print("\nML Workflow")
steps = ["Problem Definition", "Data Collection",
         "Data Preprocessing", "EDA", "Model Training",
         "Model Evaluation", "Deployment"]

for step in steps:
    print(step)





    # Task 1 completed
# Data splitting and overfitting demonstrated
# Cross-validation and data leakage checked
# ML classification and workflow completed