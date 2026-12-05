import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from typing import Tuple


def compute_metrics(preds: np.ndarray, labels: np.ndarray,
                    average: str = 'macro') -> Tuple[float, float, np.ndarray]:
    acc = float(accuracy_score(labels, preds))
    f1  = float(f1_score(labels, preds, average=average, zero_division=0))
    cm  = confusion_matrix(labels, preds)
    return acc, f1, cm
