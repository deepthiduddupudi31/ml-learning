# ============================================================
# STUDENT PERFORMANCE - SUPERVISED + UNSUPERVISED LEARNING
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("========== SUPERVISED LEARNING ==========")

# Features:
# X = [Hours Studied, Attendance]
X = [
    [1, 45],
    [2, 50],
    [2, 55],
    [3, 60],
    [3, 65],
    [4, 70],
    [4, 75],
    [5, 80],
    [5, 85],
    [6, 85],
    [6, 90],
    [7, 90],
    [7, 95],
    [8, 95],
    [8, 98]
]

# Labels:
# y = Pass / Fail
y = [
    "Fail",
    "Fail",
    "Fail",
    "Fail",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass",
    "Pass"
]


# Split data into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create Decision Tree
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)


# Train the model
model.fit(X_train, y_train)


# Predict test data
y_pred = model.predict(X_test)


# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


# ============================================================
# Predict NEW students
# ============================================================

new_students = [
    [2, 40],    # Low hours + low attendance
    [5, 80],    # Good hours + good attendance
    [7, 90],    # Very good
    [3, 50],    # Low
    [8, 95]     # Very good
]

predictions = model.predict(new_students)


print("\nSupervised Predictions:")

for student, prediction in zip(new_students, predictions):

    print(
        f"Hours: {student[0]}, "
        f"Attendance: {student[1]}% "
        f"--> {prediction}"
    )
