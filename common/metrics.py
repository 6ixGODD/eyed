from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import numpy.typing as npt
from sklearn.metrics import balanced_accuracy_score
import typing_extensions as te

MetricSpec = t.Literal[
    "MaAUC",
    "MiAUC",
    "AUPRC",
    "BAcc",
    "MaF1",
    "LRAP",
    "Cover",
]


class MetricDict(te.TypedDict):
    MaAUC: float
    """Macro Area Under the Curve."""

    MiAUC: float
    """Micro Area Under the Curve."""

    AUPRC: float
    """Area Under the Precision-Recall Curve."""

    BAcc: float
    """Balanced Accuracy."""

    MaF1: float
    """Macro F1 Score."""

    LRAP: float
    """Label Ranking Average Precision."""

    Cover: float
    """Coverage Error."""


def macro_balanced_accuracy_score(y_true: npt.NDArray[np.int_], y_pred: npt.NDArray[np.int_]) -> float:
    """Compute Macro Balanced Accuracy.

    Args:
        y_true: Ground truth binary labels, shape (n_samples, n_classes).
        y_pred: Predicted probabilities, shape (n_samples, n_classes).

    Returns:
        Macro Balanced Accuracy score.
    """
    score = 0
    for i in range(0, len(y_true[0])):
        y_pred_i = np.zeros(len(y_pred[..., i]), dtype=int)
        for j in range(0, len(y_pred[..., i])):
            if y_pred[..., i][j] >= 0.5:
                y_pred_i[j] = 1
        score += balanced_accuracy_score(y_true[..., i], y_pred_i) / len(y_true[0])

    return score


@dataclasses.dataclass
class Metric:
    MaAUC: float
    """Macro Area Under the Curve."""

    MiAUC: float
    """Micro Area Under the Curve."""

    AUPRC: float
    """Area Under the Precision-Recall Curve."""

    BAcc: float
    """Balanced Accuracy."""

    MaF1: float
    """Macro F1 Score."""

    LRAP: float
    """Label Ranking Average Precision."""

    Cover: float
    """Coverage Error."""

    @classmethod
    def from_preds(
        cls,
        *,
        y_true: npt.NDArray[np.int_],
        y_scores: npt.NDArray[np.floating[t.Any]],
        y_pred: npt.NDArray[np.int_],
    ) -> Metric:
        from sklearn.metrics import average_precision_score
        from sklearn.metrics import coverage_error
        from sklearn.metrics import f1_score
        from sklearn.metrics import label_ranking_average_precision_score
        from sklearn.metrics import roc_auc_score

        maa = roc_auc_score(y_true, y_scores, average="macro")
        mia = roc_auc_score(y_true, y_scores, average="micro")
        auprc = average_precision_score(y_true, y_scores)
        bacc = macro_balanced_accuracy_score(y_true, y_pred)
        maf1 = f1_score(y_true, y_pred, average="macro")
        lrap = label_ranking_average_precision_score(y_true, y_scores)
        cover = coverage_error(y_true, y_scores)

        return cls(
            MaAUC=maa,
            MiAUC=mia,
            AUPRC=auprc,
            BAcc=bacc,
            MaF1=maf1,
            LRAP=lrap,
            Cover=cover,
        )

    def as_dict(self) -> MetricDict:
        return {
            "MaAUC": self.MaAUC,
            "MiAUC": self.MiAUC,
            "AUPRC": self.AUPRC,
            "BAcc": self.BAcc,
            "MaF1": self.MaF1,
            "LRAP": self.LRAP,
            "Cover": self.Cover,
        }
