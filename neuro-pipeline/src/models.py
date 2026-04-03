import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def split_data(X, y, test_size=0.2, random_state=42):
    """Split features and labels into train/test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_logistic_regression(X, y, test_size=0.2, random_state=42, solver="liblinear", max_iter=500):
    """Train a Logistic Regression model (with scaling)."""
    print("[models] Starting Logistic Regression training")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver=solver, max_iter=max_iter))
    ])

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

    stats = {
        "name": "LogisticRegression",
        "model": pipeline,
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, target_names=["open", "closed"]),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "cv_scores": cv_scores,
        "cv_mean": float(np.mean(cv_scores)),
        "cv_std": float(np.std(cv_scores)),
    }

    print(f"[models] Logistic Regression test accuracy = {stats['accuracy']:.4f}")
    return stats


def train_knn(X, y, test_size=0.2, random_state=42, n_neighbors=5):
    """Train a KNN model (with scaling)."""
    print("[models] Starting KNN training")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors))
    ])

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

    stats = {
        "name": "KNN",
        "model": pipeline,
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, target_names=["open", "closed"]),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "cv_scores": cv_scores,
        "cv_mean": float(np.mean(cv_scores)),
        "cv_std": float(np.std(cv_scores)),
    }

    print(f"[models] KNN test accuracy = {stats['accuracy']:.4f}")
    return stats
