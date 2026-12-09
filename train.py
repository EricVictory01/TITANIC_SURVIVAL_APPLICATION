"""
train.py  -  Titanic Survival Model
Follows the SAME steps as Titanic_Survival_Model.ipynb, then wraps them in one
scikit-learn Pipeline and saves it so the FastAPI app can load it.

Run:  python train.py
"""
import matplotlib
matplotlib.use("Agg")                      # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, ConfusionMatrixDisplay)

# ---------------------------------------------------------------- 1. LOAD DATA
# Read the Titanic CSV file into a pandas DataFrame.
df = pd.read_csv("data/titanic dataset.csv")

# ---------------------------------------------------------------- 2. EXPLORE DATA
# Shape = (rows, columns) so we know how big the dataset is.
print("Shape of dataset:", df.shape)
# First 5 rows to see what the data looks like.
print(df.head())
# Column names, data types and non-null counts.
print(df.info())
# Count of missing values in every column.
print(df.isnull().sum())
# Summary statistics (mean, min, max...) of numeric columns.
print(df.describe())

# ---------------------------------------------------------------- 3. CLEAN DATA
# Fill missing Age values with the median age (median is not affected by outliers).
df["Age"] = df["Age"].fillna(df["Age"].median())
# Fill the missing Embarked values with the most common port (the mode).
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
# Drop Cabin because it has too many missing values to be useful.
df = df.drop(columns=["Cabin"])
# Check the target balance: how many died (0) and survived (1).
print(df["Survived"].value_counts())

# ---------------------------------------------------------------- 4. DATA VISUALIZATION
sns.set()
# Countplot of survival: shows how many passengers died vs survived.
plt.figure(); sns.countplot(x="Survived", data=df, hue="Survived",
                            palette={0: "red", 1: "green"}, legend=False)
plt.savefig("outputs/survival_count.png"); plt.close()
# Countplot of gender: shows how many males and females were on board.
plt.figure(); sns.countplot(x="Sex", data=df, hue="Sex",
                            palette={"male": "blue", "female": "purple"})
plt.savefig("outputs/sex_count.png"); plt.close()
# Countplot of passenger class: shows how many travelled in 1st, 2nd and 3rd class.
plt.figure(); sns.countplot(x="Pclass", data=df)
plt.savefig("outputs/pclass_count.png"); plt.close()
# Class vs survival: shows how survival differed between classes.
plt.figure(); sns.countplot(x="Pclass", hue="Survived", data=df)
plt.savefig("outputs/pclass_vs_survived.png"); plt.close()

# ---------------------------------------------------------------- 5. ENCODE TEXT COLUMNS
# Keep a raw copy (needed later to build the deployable pipeline).
raw = df.copy()
# Convert text to numbers: Sex male=0/female=1, Embarked S=0/C=1/Q=2 (same as the notebook).
df.replace({"Sex": {"male": 0, "female": 1},
            "Embarked": {"S": 0, "C": 1, "Q": 2}}, inplace=True)

# ---------------------------------------------------------------- 6. FEATURES AND TARGET
# X = input features (drop id, name, ticket and the target); Y = what we want to predict.
X = df.drop(columns=["PassengerId", "Name", "Ticket", "Survived"])
Y = df["Survived"]
print(X.head())

# ---------------------------------------------------------------- 7. TRAIN / TEST SPLIT
# 80% for learning, 20% for testing; stratify keeps the died/survived ratio equal in both.
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y)
print(X.shape, X_train.shape, X_test.shape)

# ---------------------------------------------------------------- 8. CREATE + TRAIN MODEL
# Logistic Regression is a classifier that predicts the probability of survival.
model = LogisticRegression(max_iter=1000, random_state=42)
# Fit = the model learns patterns from the training data.
model.fit(X_train, Y_train)

# ---------------------------------------------------------------- 9. PREDICT + ACCURACY
# Predict on training data and check accuracy (how well it learned).
train_pred = model.predict(X_train)
print("Training accuracy:", accuracy_score(Y_train, train_pred))
# Predict on unseen test data and check accuracy (how well it generalises).
test_pred = model.predict(X_test)
test_acc = accuracy_score(Y_test, test_pred)
print("Test accuracy:", test_acc)

# ---------------------------------------------------------------- 10. EVALUATION METRICS
# Precision: when the model says "Survived", how often is it right?
print(f"Precision : {precision_score(Y_test, test_pred):.4f}")
# Recall: of all who really survived, how many did the model find?
print(f"Recall    : {recall_score(Y_test, test_pred):.4f}")
# F1-score: one number balancing precision and recall.
print(f"F1-score  : {f1_score(Y_test, test_pred):.4f}")
# Confusion matrix: table of correct and wrong predictions.
cm = confusion_matrix(Y_test, test_pred)
print("Confusion Matrix:\n", cm)
# Classification report: precision, recall and F1 for both classes.
print(classification_report(Y_test, test_pred, target_names=["Died", "Survived"]))
# Plot the confusion matrix in blue and save it.
ConfusionMatrixDisplay(cm, display_labels=["Died", "Survived"]).plot(cmap="Blues")
plt.title("Titanic dataset - Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png"); plt.close()

# ---------------------------------------------------------------- 11. BUILD DEPLOYABLE PIPELINE
# Same steps as above (impute -> encode -> logistic regression) packed into ONE object,
# so the API can accept raw passenger details and everything happens automatically.
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
preprocess = ColumnTransformer([
    # Age and Fare: fill missing with the median.
    ("num_impute", SimpleImputer(strategy="median"), ["Age", "Fare"]),
    # Sex: male=0, female=1 (same mapping as the notebook).
    ("sex", OrdinalEncoder(categories=[["male", "female"]]), ["Sex"]),
    # Embarked: fill missing with the mode, then S=0, C=1, Q=2.
    ("embarked", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("enc", OrdinalEncoder(categories=[["S", "C", "Q"]]))]), ["Embarked"]),
    # Pclass, SibSp, Parch are already numeric: pass them through.
    ("keep", "passthrough", ["Pclass", "SibSp", "Parch"]),
])
pipeline = Pipeline([("preprocess", preprocess),
                     ("model", LogisticRegression(max_iter=1000, random_state=42))])

# Same split (same rows) as before, but on the raw text columns.
Xr_train, Xr_test, Yr_train, Yr_test = train_test_split(
    raw[FEATURES], raw["Survived"], test_size=0.2, random_state=42, stratify=raw["Survived"])
pipeline.fit(Xr_train, Yr_train)
pipe_acc = accuracy_score(Yr_test, pipeline.predict(Xr_test))
print(f"Pipeline test accuracy: {pipe_acc:.4f}  (notebook-style model: {test_acc:.4f})")

# ---------------------------------------------------------------- 12. SAVE PIPELINE
# Save the trained pipeline to a file; the FastAPI app loads this file.
joblib.dump(pipeline, "api/titanic_pipeline.joblib")
print("Saved -> api/titanic_pipeline.joblib")
