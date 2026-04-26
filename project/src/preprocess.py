from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
	"""Load a CSV dataset from disk.

	Parameters
	----------
	csv_path : str | Path
		Path to the input CSV file.

	Returns
	-------
	pd.DataFrame
		Loaded dataset.
	"""

	csv_path = Path(csv_path)
	if not csv_path.exists():
		raise FileNotFoundError(f"Dataset not found: {csv_path}")
	return pd.read_csv(csv_path)


def split_features_target(
	df: pd.DataFrame,
	target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
	"""Split a dataframe into feature matrix and target vector.

	Parameters
	----------
	df : pd.DataFrame
		Input dataset.
	target_column : str
		Name of the target column.

	Returns
	-------
	tuple[pd.DataFrame, pd.Series]
		Feature matrix X and target vector y.
	"""

	if target_column not in df.columns:
		raise ValueError(f"Target column '{target_column}' not found in dataframe")
	X = df.drop(columns=[target_column])
	y = df[target_column]
	return X, y


def build_preprocessing_pipeline(
	numeric_features: Sequence[str],
	categorical_features: Sequence[str],
	scaler: str = "standard",
) -> ColumnTransformer:
	"""Create a train-only preprocessing transformer for tabular data.

	Parameters
	----------
	numeric_features : Sequence[str]
		Numeric feature names.
	categorical_features : Sequence[str]
		Categorical feature names.
	scaler : str, default="standard"
		Scaling strategy. Accepted values are "standard" and "minmax".

	Returns
	-------
	ColumnTransformer
		A preprocessing transformer ready for model pipelines.
	"""

	if scaler == "standard":
		numeric_scaler = StandardScaler()
	elif scaler == "minmax":
		numeric_scaler = MinMaxScaler()
	else:
		raise ValueError("scaler must be one of: 'standard', 'minmax'")

	numeric_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", numeric_scaler),
		]
	)

	categorical_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("encoder", OneHotEncoder(handle_unknown="ignore")),
		]
	)

	return ColumnTransformer(
		transformers=[
			("num", numeric_transformer, list(numeric_features)),
			("cat", categorical_transformer, list(categorical_features)),
		]
	)

