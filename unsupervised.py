from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ============================================================
# STUDENT DATA
# Only features are given
# [Hours Studied, Attendance]
# ============================================================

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


# ============================================================
# STEP 1: SCALE THE DATA
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ============================================================
# STEP 2: CREATE K-MEANS MODEL
# ============================================================

model = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)


# ============================================================
# STEP 3: TRAIN THE MODEL
# ============================================================

model.fit(X_scaled)


# ============================================================
# STEP 4: GET CLUSTERS
# ============================================================

clusters = model.labels_


# ============================================================
# STEP 5: PRINT EXISTING STUDENT CLUSTERS
# ============================================================

print("========== EXISTING STUDENTS ==========")

for student, cluster in zip(X, clusters):

    print(
        f"Hours Studied: {student[0]}, "
        f"Attendance: {student[1]}% "
        f"--> Cluster {cluster}"
    )


# ============================================================
# STEP 6: NEW STUDENTS
# ============================================================

new_students = [
    [2, 40],
    [5, 80],
    [7, 90],
    [3, 50],
    [8, 95]
]


# Scale new data using the SAME scaler
new_students_scaled = scaler.transform(new_students)


# ============================================================
# STEP 7: PREDICT CLUSTERS FOR NEW STUDENTS
# ============================================================

predictions = model.predict(new_students_scaled)


# ============================================================
# STEP 8: PRINT PREDICTED VALUES
# ============================================================

print("\n========== NEW STUDENT PREDICTIONS ==========")

for student, prediction in zip(new_students, predictions):

    print(
        f"Hours Studied: {student[0]}, "
        f"Attendance: {student[1]}% "
        f"--> Cluster {prediction}"
    )


# ============================================================
# STEP 9: PRINT CENTROIDS
# ============================================================

print("\n========== CLUSTER CENTERS ==========")

centers = scaler.inverse_transform(model.cluster_centers_)

for i, center in enumerate(centers):

    print(
        f"Cluster {i}: "
        f"Hours ≈ {center[0]:.2f}, "
        f"Attendance ≈ {center[1]:.2f}%"
    )
