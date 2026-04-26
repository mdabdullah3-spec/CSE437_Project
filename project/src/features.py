from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression


def apply_pca(
	X_train: Any,
	X_test: Any,
	variance_threshold: float = 0.95,
	random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, PCA]:
	"""Fit PCA on training data and transform both train and test sets.

	Parameters
	----------
	X_train : Any
		Training features.
	X_test : Any
		Test features.
	variance_threshold : float, default=0.95
		Minimum cumulative explained variance to retain.
	random_state : int, default=42
		Random seed for reproducibility.

	Returns
	-------
	tuple[np.ndarray, np.ndarray, PCA]
		Transformed train data, transformed test data, and fitted PCA object.
	"""

	pca = PCA(n_components=variance_threshold, random_state=random_state)
	X_train_pca = pca.fit_transform(X_train)
	X_test_pca = pca.transform(X_test)
	return X_train_pca, X_test_pca, pca


def select_features_rfe(
	X_train: pd.DataFrame,
	y_train: pd.Series,
	n_features_to_select: int,
) -> tuple[pd.DataFrame, np.ndarray, RFE]:
	"""Select top features using recursive feature elimination.

	Parameters
	----------
	X_train : pd.DataFrame
		Training feature dataframe.
	y_train : pd.Series
		Training target series.
	n_features_to_select : int
		Number of features to keep.

	Returns
	-------
	tuple[pd.DataFrame, np.ndarray, RFE]
		Reduced training dataframe, selected feature mask, and fitted RFE object.
	"""

	base_estimator = LogisticRegression(max_iter=1000, random_state=42)
	rfe = RFE(estimator=base_estimator, n_features_to_select=n_features_to_select)
	X_train_rfe = rfe.fit_transform(X_train, y_train)
	return pd.DataFrame(X_train_rfe), rfe.support_, rfe


def compute_mutual_info_scores(
	X: pd.DataFrame,
	y: pd.Series,
	random_state: int = 42,
) -> pd.Series:
	"""Compute mutual information scores for all input features.

	Parameters
	----------
	X : pd.DataFrame
		Feature dataframe.
	y : pd.Series
		Target series.
	random_state : int, default=42
		Random seed for reproducibility.

	Returns
	-------
	pd.Series
		Feature importance scores sorted in descending order.
	"""

	scores = mutual_info_classif(X, y, random_state=random_state)
	return pd.Series(scores, index=X.columns).sort_values(ascending=False)

