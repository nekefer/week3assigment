import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Load the Breast Cancer Wisconsin Diagnostic dataset
data = load_breast_cancer()

# Convert features into a DataFrame
X = pd.DataFrame(data.data, columns=data.feature_names)

# Convert target into a Series
y = pd.Series(data.target, name="target")

# Display basic dataset information
print("Dataset shape:", X.shape)
print("Target classes:", data.target_names)
print("\nFirst five rows:")
print(X.head())

# Check dataset information
print("\nDataset information:")
print(X.info())

# Check summary statistics
print("\nSummary statistics:")
print(X.describe())

# Check for missing values
print("\nMissing values:")
print(X.isnull().sum())

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# Create the Gradient Boosting Machine model
gbm_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

# Train the GBM model
gbm_model.fit(X_train, y_train)

print("\nModel training completed.")

# Make predictions on the testing set
y_pred = gbm_model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Evaluation Metrics")
print("------------------------")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

# Print detailed classification report
print("\nClassification Report")
print("---------------------")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print("----------------")
print(cm)

# Visualize confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=data.target_names
)

disp.plot()
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.show()

# Extract feature importance values
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": gbm_model.feature_importances_
})

# Sort by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")
print("-------------------------")
print(feature_importance.head(10))

# Visualize top 10 most important features
top_10_features = feature_importance.head(10)

plt.figure(figsize=(10, 6))
plt.barh(
    top_10_features["Feature"],
    top_10_features["Importance"]
)

plt.gca().invert_yaxis()
plt.title("Top 10 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("feature_importance.png", bbox_inches="tight")
plt.show()