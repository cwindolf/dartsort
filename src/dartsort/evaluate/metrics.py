import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..util.data_util import DARTsortSorting


def soft_assignment(
    sorting: DARTsortSorting, labels_only: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if not labels_only and hasattr(sorting, "gmm_candidates"):
        return np.asarray(sorting.gmm_candidates), np.asarray(
            sorting.gmm_responsibilities
        )
    assert sorting.labels is not None
    has_unit = sorting.labels >= 0
    probabilities = np.zeros((sorting.n_spikes, 2), dtype=np.float32)
    probabilities[has_unit, 0] = 1.0
    probabilities[np.logical_not(has_unit), 1] = 1.0
    return sorting.labels[:, None], probabilities


def brier_scores(
    *,
    gt_labels: np.ndarray,
    test2gt: np.ndarray,
    candidates: np.ndarray,
    probabilities: np.ndarray,
    temperature: float = 1.0,
) -> pd.DataFrame:
    n_candidates = candidates.shape[1]
    assert probabilities.shape == (candidates.shape[0], n_candidates + 1)
    assert test2gt.shape == candidates.shape[:1]
    assert gt_labels.min() >= 0
    probabilities = np.power(probabilities, 1.0 / temperature, dtype=np.float64)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    unit_probabilities = probabilities[:, :n_candidates]

    n_gt_units = gt_labels.max() + 1
    n_units = max(candidates.max(), 0) + 1
    valid = candidates >= 0
    sum_sq = np.bincount(
        candidates[valid],
        weights=np.square(unit_probabilities[valid]),
        minlength=n_units,
    )

    matched = test2gt >= 0
    flat = gt_labels[test2gt[matched]][:, None] * n_units + candidates[matched]
    valid_matched = valid[matched]
    flat = flat[valid_matched]
    matched_probabilities = unit_probabilities[matched][valid_matched]
    size = n_gt_units * n_units
    soft_confusion = np.bincount(flat, weights=matched_probabilities, minlength=size)
    soft_confusion = soft_confusion.reshape(n_gt_units, n_units)
    soft_confusion_sq = np.bincount(
        flat, weights=np.square(matched_probabilities), minlength=size
    )
    soft_confusion_sq = soft_confusion_sq.reshape(n_gt_units, n_units)

    n_gt = np.bincount(gt_labels, minlength=n_gt_units)
    gt_detected = np.zeros(gt_labels.shape, dtype=bool)
    gt_detected[test2gt[matched]] = True
    n_detected = np.bincount(gt_labels[gt_detected], minlength=n_gt_units)

    gt_unit_ids = np.flatnonzero(n_gt)
    n_gt = n_gt[gt_unit_ids]
    n_detected = n_detected[gt_unit_ids]
    soft_confusion = soft_confusion[gt_unit_ids]
    soft_confusion_sq = soft_confusion_sq[gt_unit_ids]

    gain = (2 * soft_confusion - sum_sq[None, :]) / n_gt[:, None]
    gt_ix, unit_ix = linear_sum_assignment(np.maximum(gain, 0.0), maximize=True)
    keep = gain[gt_ix, unit_ix] > 0
    matched_unit = np.full(gt_unit_ids.shape, -1)
    matched_unit[gt_ix[keep]] = unit_ix[keep]

    has_unit = matched_unit >= 0
    unit = np.where(has_unit, matched_unit, 0)
    all_gt_ix = np.arange(gt_unit_ids.size)
    s = np.where(has_unit, soft_confusion[all_gt_ix, unit], 0.0)
    s_sq = np.where(has_unit, soft_confusion_sq[all_gt_ix, unit], 0.0)
    q = np.where(has_unit, sum_sq[unit], 0.0)

    missed = (n_gt - n_detected) / n_gt
    detected = (n_detected - 2 * s + s_sq) / n_gt
    false = (q - s_sq) / n_gt
    return pd.DataFrame(
        dict(
            brier=missed + detected + false,
            brier_missed=missed,
            brier_detected=detected,
            brier_false=false,
            matched_unit=matched_unit,
        ),
        index=pd.Index(gt_unit_ids, name="gt_unit"),
    )
