import numpy as np
import pytest

from dartsort.evaluate import brier_scores, trough_align_sorting
from dartsort.evaluate.hybrid_util import greedy_match_counts
from dartsort.templates import TemplateData
from dartsort.util.data_util import DARTsortSorting

FS = 30_000.0
SPIKE_LENGTH = 61
TROUGH_OFFSET = 20
GEOM = np.c_[np.zeros(10), 20.0 * np.arange(10)]
MAIN_CHANNELS = np.array([2, 7])
GT_LAGS = np.array([0, 3])
TESTED_LAGS = np.array([9, -4])


def make_template_data(lags):
    templates = np.zeros((len(lags), SPIKE_LENGTH, GEOM.shape[0]), dtype=np.float32)
    for unit, (lag, channel) in enumerate(zip(lags, MAIN_CHANNELS)):
        templates[unit, TROUGH_OFFSET + lag, channel] = -5.0
        templates[unit, TROUGH_OFFSET + lag + 8, channel] = 2.0
    return TemplateData(
        templates=templates,
        unit_ids=np.arange(len(lags)),
        spike_counts=np.ones(len(lags)),
        registered_geom=GEOM,
        trough_offset_samples=TROUGH_OFFSET,
        sampling_frequency=FS,
    )


def make_sorting(times, labels):
    return DARTsortSorting(
        times_samples=times.astype(np.int64),
        channels=MAIN_CHANNELS[np.maximum(labels, 0)],
        labels=labels.astype(np.int64),
        sampling_frequency=FS,
        ephemeral_features=dict(geom=GEOM),
    )


@pytest.mark.parametrize("temperature", [1.0, 4.0])
def test_brier_scores_trough_aligned(temperature):
    rng = np.random.default_rng(0)
    n_gt = 800
    gt_times = 1000 + 300 * np.arange(n_gt)
    gt_labels = np.arange(n_gt) % 2
    troughs = gt_times + GT_LAGS[gt_labels]

    detected = np.flatnonzero(rng.random(n_gt) < 0.9)
    false_times = gt_times[:100] + 150
    false_labels = rng.integers(0, 2, size=100)
    tested_labels = np.r_[gt_labels[detected], false_labels]
    tested_times = np.r_[
        troughs[detected] - TESTED_LAGS[gt_labels[detected]], false_times
    ]
    true_test2gt = np.r_[detected, np.full(100, -1)]

    probabilities = rng.dirichlet([1.0, 1.0, 1.0], size=tested_times.size)
    big = rng.dirichlet([8.0, 1.0, 1.0], size=detected.size)
    own = gt_labels[detected]
    detected_ix = np.arange(detected.size)
    probabilities[detected_ix, own] = big[:, 0]
    probabilities[detected_ix, 1 - own] = big[:, 1]
    probabilities[detected_ix, 2] = big[:, 2]
    candidates = np.broadcast_to(np.arange(2), (tested_times.size, 2))

    gt_sorting = make_sorting(gt_times, gt_labels)
    tested_sorting = make_sorting(tested_times, tested_labels)
    gt_template_data = make_template_data(GT_LAGS)
    tested_template_data = make_template_data(TESTED_LAGS)

    raw = greedy_match_counts(
        gt_sorting, tested_sorting, radius_frames=6, radius_um=50.0, show_progress=False
    )
    assert (raw["test2gt_spike"][: detected.size] < 0).all()

    aligned = greedy_match_counts(
        trough_align_sorting(gt_sorting, gt_template_data),
        trough_align_sorting(tested_sorting, tested_template_data),
        radius_frames=6,
        radius_um=50.0,
        show_progress=False,
    )
    test2gt = aligned["test2gt_spike"]
    np.testing.assert_array_equal(test2gt, true_test2gt)

    scores = brier_scores(
        gt_labels=gt_labels,
        test2gt=test2gt,
        candidates=candidates,
        probabilities=probabilities,
        temperature=temperature,
    )
    np.testing.assert_array_equal(scores.matched_unit.to_numpy(), [0, 1])

    tempered = probabilities ** (1.0 / temperature)
    tempered /= tempered.sum(axis=1, keepdims=True)
    gt_of_tested = np.where(
        true_test2gt >= 0, gt_labels[np.maximum(true_test2gt, 0)], -1
    )
    for unit in (0, 1):
        f = tempered[:, unit]
        in_unit = np.flatnonzero(gt_labels == unit)
        f_gt = np.zeros(in_unit.size)
        is_detected = np.isin(in_unit, detected)
        f_gt[is_detected] = f[: detected.size][own == unit]
        direct = np.square(1 - f_gt).sum() + np.square(f[gt_of_tested != unit]).sum()
        np.testing.assert_allclose(scores.brier[unit], direct / in_unit.size)
        np.testing.assert_allclose(scores.brier_missed[unit], 1 - is_detected.mean())
