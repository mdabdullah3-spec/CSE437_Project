from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, auc
from sklearn.preprocessing import label_binarize


def save_model_comparison(results: dict[str, pd.Series], output_path: str | Path) -> pd.DataFrame:
	"""Save a model comparison table to CSV.

	Parameters
	----------
	results : dict[str, pd.Series]
		Mapping of model name to metric series.
	output_path : str | Path
		Destination CSV path.

	Returns
	-------
	pd.DataFrame
		Sorted comparison table.
	"""

	comparison_df = pd.DataFrame(results).T.sort_values(by="f1_weighted", ascending=False)
	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	comparison_df.to_csv(output_path, index=True)
	return comparison_df


def plot_confusion_matrix(
	model: Any,
	X_test: Any,
	y_test: Any,
	output_path: str | Path,
) -> None:
	"""Plot and save confusion matrix for a classifier.

	Parameters
	----------
	model : Any
		Fitted classifier.
	X_test : Any
		Test features.
	y_test : Any
		True test labels.
	output_path : str | Path
		Destination image path.
	"""

	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)

	fig, ax = plt.subplots(figsize=(6, 5))
	ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues", ax=ax)
	ax.set_title("Confusion Matrix")
	fig.tight_layout()
	fig.savefig(output_path, dpi=300)
	plt.close(fig)


def plot_roc_pr_curves(
	model: Any,
	X_test: Any,
	y_test: Any,
	roc_output_path: str | Path,
	pr_output_path: str | Path,
) -> None:
	"""Plot and save ROC and precision-recall curves.

	Parameters
	----------
	model : Any
		Fitted classifier.
	X_test : Any
		Test features.
	y_test : Any
		True test labels.
	roc_output_path : str | Path
		Destination path for ROC figure.
	pr_output_path : str | Path
		Destination path for precision-recall figure.
	"""

	roc_output_path = Path(roc_output_path)
	roc_output_path.parent.mkdir(parents=True, exist_ok=True)

	pr_output_path = Path(pr_output_path)
	pr_output_path.parent.mkdir(parents=True, exist_ok=True)

	n_classes = len(np.unique(y_test))

	if n_classes <= 2:
		fig1, ax1 = plt.subplots(figsize=(6, 5))
		RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax1)
		ax1.set_title("ROC Curve")
		fig1.tight_layout()
		fig1.savefig(roc_output_path, dpi=300)
		plt.close(fig1)

		fig2, ax2 = plt.subplots(figsize=(6, 5))
		PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax2)
		ax2.set_title("Precision-Recall Curve")
		fig2.tight_layout()
		fig2.savefig(pr_output_path, dpi=300)
		plt.close(fig2)
		return

	if not hasattr(model, "predict_proba"):
		raise ValueError("Multiclass ROC/PR plotting requires a classifier with predict_proba")

	classes = np.unique(y_test)
	y_bin = label_binarize(y_test, classes=classes)
	y_score = model.predict_proba(X_test)

	fpr, tpr, _ = roc_curve(y_bin.ravel(), y_score.ravel())
	roc_auc = auc(fpr, tpr)

	precision, recall, _ = precision_recall_curve(y_bin.ravel(), y_score.ravel())
	ap_micro = average_precision_score(y_bin, y_score, average="micro")

	fig1, ax1 = plt.subplots(figsize=(6, 5))
	ax1.plot(fpr, tpr, label=f"micro-average ROC (AUC={roc_auc:.3f})")
	ax1.plot([0, 1], [0, 1], linestyle="--", color="gray")
	ax1.set_xlabel("False Positive Rate")
	ax1.set_ylabel("True Positive Rate")
	ax1.set_title("ROC Curve (Micro-Average, Multiclass)")
	ax1.legend(loc="lower right")
	fig1.tight_layout()
	fig1.savefig(roc_output_path, dpi=300)
	plt.close(fig1)

	fig2, ax2 = plt.subplots(figsize=(6, 5))
	ax2.plot(recall, precision, label=f"micro-average PR (AP={ap_micro:.3f})")
	ax2.set_xlabel("Recall")
	ax2.set_ylabel("Precision")
	ax2.set_title("Precision-Recall Curve (Micro-Average, Multiclass)")
	ax2.legend(loc="lower left")
	fig2.tight_layout()
	fig2.savefig(pr_output_path, dpi=300)
	plt.close(fig2)


def plot_metric_heatmap(comparison_df: pd.DataFrame, output_path: str | Path) -> None:
	"""Visualize model metrics as a heatmap and save it.

	Parameters
	----------
	comparison_df : pd.DataFrame
		Model comparison dataframe.
	output_path : str | Path
		Destination image path.
	"""

	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)

	fig, ax = plt.subplots(figsize=(10, 5))
	sns.heatmap(comparison_df, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
	ax.set_title("Model Comparison Heatmap")
	fig.tight_layout()
	fig.savefig(output_path, dpi=300)
	plt.close(fig)

