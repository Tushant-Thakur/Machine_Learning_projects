import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../data")
MODEL_DIR = os.path.join(BASE_DIR, "../models")
os.makedirs(MODEL_DIR, exist_ok=True)

# === Academic Performance Model ===
print("📘 Loading academic dataset...")
academic_path = os.path.join(DATA_DIR, "StudentsPerformance.csv")
students = pd.read_csv(academic_path)

students["average_score"] = students[["math score", "reading score", "writing score"]].mean(axis=1)
X_reg = students.drop(columns=["average_score"])
y_reg = students["average_score"]

categorical_cols = X_reg.select_dtypes(include=["object"]).columns
preprocessor = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)],
    remainder="passthrough"
)

regressor = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"✅ Academic model trained successfully (MAE: {mae:.2f}, R²: {r2:.2f})")

academic_model_path = os.path.join(MODEL_DIR, "academic_regression_model.pkl")
joblib.dump(regressor, academic_model_path)
print(f"💾 Saved to {academic_model_path}\n")

# === Placement Model ===
print("📘 Loading placement dataset...")
placement_path = os.path.join(DATA_DIR, "Placement_Data_Full_Class.csv")
placement = pd.read_csv(placement_path)

placement["status"] = placement["status"].map({"Placed": 1, "Not Placed": 0})
placement["salary"].fillna(0, inplace=True)

X_cls = placement.drop(columns=["status"])
y_cls = placement["status"]

categorical_cls = X_cls.select_dtypes(include=["object"]).columns
preprocessor_cls = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cls),
        ("num", StandardScaler(), X_cls.select_dtypes(exclude=["object"]).columns)
    ],
    remainder="drop"
)

classifier = Pipeline([
    ("preprocessor", preprocessor_cls),
    ("model", LogisticRegression(max_iter=1000))
])

X_train, X_test, y_train, y_test = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"✅ Placement model trained successfully (Accuracy: {acc*100:.2f}%)")
print("Classification Report:\n", classification_report(y_test, y_pred))

placement_model_path = os.path.join(MODEL_DIR, "placement_classification_model.pkl")
joblib.dump(classifier, placement_model_path)
print(f"💾 Saved to {placement_model_path}\n")

print(f"🎯 Model training completed!\n📦 Models saved in: {MODEL_DIR}")
