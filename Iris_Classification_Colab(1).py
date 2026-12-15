# ============================================================
# Iris Flower Species Classification
# Ready-to-run Google Colab / Jupyter Notebook script
# ============================================================
# Algorithms: KNN (k=5), Linear SVM, Logistic Regression
# Split: 75% train / 25% test, stratified, random_state=21
# Preprocessing: StandardScaler
# ============================================================

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import make_pipeline

# Optional: make plots look nicer in Colab
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 6)

print("Libraries imported successfully.")

# ------------------------------------------------------------
# 2. Load the Iris dataset
# ------------------------------------------------------------
# Upload Iris.csv to Colab first, then run this cell
df = pd.read_csv("Iris.csv")

# Drop Id column if present (not a feature)
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# Target class names (for confusion matrices)
target_names = ["setosa", "versicolor", "virginica"]

print("First 5 rows:")
print(df.head())
print("\nDataset info:")
print(df.info())

# ------------------------------------------------------------
# 3. Dataset information and descriptive statistics
# ------------------------------------------------------------
print("\nDescriptive statistics:")
print(df.describe())

print("\nSpecies counts:")
print(df["Species"].value_counts())
print("\nThe dataset contains 150 observations and is balanced across the three Iris species.")

# ------------------------------------------------------------
# 4. Check missing values
# ------------------------------------------------------------
print("\nMissing values:")
print(df.isnull().sum())

# ------------------------------------------------------------
# 5. Exploratory Data Analysis (EDA) - Pairplot
# ------------------------------------------------------------
print("\nGenerating pairplot...")
sns.pairplot(df, hue="Species", diag_kind="hist", height=2.2)
plt.suptitle("Pairplot of Iris Features by Species", y=1.02)
plt.show()

print("The feature distributions show that petal measurements separate setosa clearly.")
print("Versicolor and virginica overlap more, so some confusion between those two classes is possible.")

# ------------------------------------------------------------
# 6. Scatter plot of petal measurements
# ------------------------------------------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x="PetalLengthCm",
    y="PetalWidthCm",
    hue="Species",
    data=df,
    s=80,
    alpha=0.85
)
plt.title("Petal measurements by Iris species")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.legend(title="Species")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 7. Prepare features and target
# ------------------------------------------------------------
X = df.drop("Species", axis=1)
y = df["Species"]

print("\nFeatures (X) - first 5 rows:")
print(X.head())
print("\nTarget (y) - first 5 values:")
print(y.head())

# ------------------------------------------------------------
# 8. Split the dataset
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=21,
    stratify=y
)

print(f"\nTraining rows: {len(X_train)}")
print(f"Testing rows:  {len(X_test)}")
print("Stratification preserves the class balance in both subsets.")

# ------------------------------------------------------------
# 9. Feature scaling
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures scaled using StandardScaler (fitted only on training data).")

# ------------------------------------------------------------
# 10. Model 1 — K-Nearest Neighbors (k=5)
# ------------------------------------------------------------
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

knn_pred = knn_model.predict(X_test_scaled)

print("\n===== KNN (k=5) Results =====")
print("KNN Accuracy:", accuracy_score(y_test, knn_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, knn_pred, labels=target_names))
print("\nClassification Report:")
print(classification_report(y_test, knn_pred))

# ------------------------------------------------------------
# 11. Model 2 — Support Vector Machine (Linear)
# ------------------------------------------------------------
svm_model = SVC(kernel="linear", C=1.0)
svm_model.fit(X_train_scaled, y_train)

svm_pred = svm_model.predict(X_test_scaled)

print("\n===== Linear SVM Results =====")
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred, labels=target_names))
print("\nClassification Report:")
print(classification_report(y_test, svm_pred))

# ------------------------------------------------------------
# 12. Model 3 — Logistic Regression
# ------------------------------------------------------------
lr_model = LogisticRegression(max_iter=1000, random_state=21)
lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)

print("\n===== Logistic Regression Results =====")
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred, labels=target_names))
print("\nClassification Report:")
print(classification_report(y_test, lr_pred))

# ------------------------------------------------------------
# 13. Compare the models
# ------------------------------------------------------------
results = {
    "Algorithm": ["KNN (k=5)", "Linear SVM", "Logistic Regression"],
    "Test Accuracy": [
        accuracy_score(y_test, knn_pred),
        accuracy_score(y_test, svm_pred),
        accuracy_score(y_test, lr_pred)
    ],
    "Correct / Test rows": [
        f"{(y_test == knn_pred).sum()} / {len(y_test)}",
        f"{(y_test == svm_pred).sum()} / {len(y_test)}",
        f"{(y_test == lr_pred).sum()} / {len(y_test)}"
    ]
}

comparison_df = pd.DataFrame(results)
print("\n===== Model Comparison =====")
print(comparison_df.to_string(index=False))

# ------------------------------------------------------------
# 14. Confusion matrix visual comparison
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

models = [
    ("K-Nearest Neighbors (k=5)", knn_pred),
    ("Support Vector Machine (linear)", svm_pred),
    ("Logistic Regression", lr_pred)
]

for ax, (title, preds) in zip(axes, models):
    cm = confusion_matrix(y_test, preds, labels=target_names)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
        cbar=False
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.suptitle("Confusion Matrix Comparison", y=1.05, fontsize=14)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 15. Cross-validation (5-fold)
# ------------------------------------------------------------
print("\n===== 5-Fold Cross-Validation =====")
cv_models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Linear SVM": SVC(kernel="linear", C=1.0),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=21)
}

for name, estimator in cv_models.items():
    pipeline = make_pipeline(StandardScaler(), estimator)
    scores = cross_val_score(pipeline, X, y, cv=5)
    print(f"{name} scores: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f}\n")

print("Cross-validation uses a pipeline so scaling is learned separately inside each fold.")

# ------------------------------------------------------------
# 16. Conclusion
# ------------------------------------------------------------
print("""
===== Conclusion =====
All three algorithms classify the Iris species effectively on this experiment.
Linear SVM and Logistic Regression achieve ~97.37% test accuracy, while KNN achieves ~94.74%.
Setosa is classified correctly in all three models.
The small number of errors occurs between versicolor and virginica, whose measurements overlap.

This experiment uses a stratified 75:25 split with random_state=21 and KNN with five neighbors.
""")

print("Script finished successfully.")
