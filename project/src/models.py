from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_model_search_spaces(random_state: int = 42) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
	"""Build model candidates and small grid-search spaces.

	Parameters
	----------
	random_state : int, default=42
		Random seed for reproducibility.

	Returns
	-------
	dict[str, tuple[Any, dict[str, list[Any]]]]
		Mapping from model name to estimator and hyperparameter grid.
	"""

	return {
		"logistic_regression": (
			LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
			{"C": [0.1, 1.0, 10.0]},
		),
		"decision_tree": (
			DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
			{"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
		),
		"random_forest": (
			RandomForestClassifier(class_weight="balanced", random_state=random_state),
			{"n_estimators": [100, 200], "max_depth": [None, 10, 20]},
		),
		"adaboost": (
			AdaBoostClassifier(random_state=random_state),
			{"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 1.0]},
		),
		"svm_rbf": (
			SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=random_state),
			{"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
		),
	}


def tune_model(
	estimator: Any,
	param_grid: dict[str, list[Any]],
	X_train: Any,
	y_train: Any,
	scoring: str = "f1_weighted",
	n_splits: int = 5,
) -> GridSearchCV:
	"""Run GridSearchCV with stratified folds for one estimator.

	Parameters
	----------
	estimator : Any
		Model instance to tune.
	param_grid : dict[str, list[Any]]
		Hyperparameter candidates for grid search.
	X_train : Any
		Training features.
	y_train : Any
		Training targets.
	scoring : str, default="f1_weighted"
		Scoring metric for optimization.
	n_splits : int, default=5
		Number of cross-validation folds.

	Returns
	-------
	GridSearchCV
		Fitted grid search object.
	"""

	cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
	grid = GridSearchCV(estimator=estimator, param_grid=param_grid, scoring=scoring, cv=cv, n_jobs=-1)
	grid.fit(X_train, y_train)
	return grid


def evaluate_classifier(model: Any, X_test: Any, y_test: Any) -> pd.Series:
	"""Compute standard classification metrics on test data.

	Parameters
	----------
	model : Any
		Fitted classifier with predict and optionally predict_proba.
	X_test : Any
		Test features.
	y_test : Any
		Test targets.

	Returns
	-------
	pd.Series
		Accuracy, precision, recall, F1, and ROC-AUC (if available).
	"""

	y_pred = model.predict(X_test)
	metrics = {
		"accuracy": accuracy_score(y_test, y_pred),
		"precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
		"recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
		"f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
	}

	if hasattr(model, "predict_proba"):
		y_prob = model.predict_proba(X_test)
		if y_prob.ndim == 2 and y_prob.shape[1] == 2:
			metrics["roc_auc"] = roc_auc_score(y_test, y_prob[:, 1])

	return pd.Series(metrics)

