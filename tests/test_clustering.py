import numpy as np
import pytest
from sklearn.metrics import rand_score

from dartsort.clustering import (
    SimpleMatrixFeatures,
    StableWaveformFeatures,
    clustering_strategies,
    get_clusterer,
    refinement_strategies,
)
from dartsort.clustering.refine_util import HAVE_KDEPY
from dartsort.main import cluster
from dartsort.templates.postprocess_util import reorder_templates_by_depth
from dartsort.util.internal_config import (
    ClusteringConfig,
    ClusteringFeaturesConfig,
    FitSamplingConfig,
    RefinementConfig,
)
from dartsort.util.logging_util import get_logger
from dartsort.util.spiketorch import ptp

logger = get_logger(__name__)

clu_sampling_cfg = FitSamplingConfig(
    fit_sampling="random", n_waveforms_fit=500_000, max_waveforms_fit=500_000
)
ref_sampling_cfg = FitSamplingConfig(
    fit_sampling="random", n_waveforms_fit=1000 * 1024, max_waveforms_fit=1000 * 1024
)
clukw = dict(sampling_cfg=clu_sampling_cfg)
refkw = dict(
    sampling_cfg=ref_sampling_cfg,
    distance_metric="cosine",
)

# this is how they are named in simkit...
global_feature_kwargs = dict(
    amplitudes_dataset_name="ptp_amplitudes", localizations_dataset_name="localizations"
)
feature_kwargs = [
    dict(use_amplitude=True, n_main_channel_pcs=0),
    dict(use_amplitude=False, n_main_channel_pcs=1, motion_aware=False),
    dict(use_amplitude=False, n_main_channel_pcs=1, motion_aware=True),
]
feature_kwargs = [global_feature_kwargs | kw for kw in feature_kwargs]

clustering_kwargs = [dict(cluster_strategy=k) for k in clustering_strategies] + [
    dict(cluster_strategy="gmmdpc", hellinger_weak=0.99, mop=True),
    dict(cluster_strategy="gmmdpc", use_hellinger=False),
]
clustering_kwargs = [clukw | ck for ck in clustering_kwargs]
refinement_kwargs = [
    dict(refinement_strategy=k) for k in refinement_strategies if k != "agglomerate"
]
refinement_kwargs = [
    *[
        dict(refinement_strategy=strategy, robust_strategy="huber")
        for strategy in ("tmm", "forward")
    ],
    *[
        rk | dict(refinement_strategy=strategy)
        for strategy in ("tmm", "forward")
        for rk in (
            dict(signal_rank=0),
            dict(fix_responsibilities_in_split=False),
            dict(hold_out_criterion=False, mixture_steps=("split", "merge")),
        )
    ],
    *refinement_kwargs,
]
refinement_kwargs = [refkw | rk for rk in refinement_kwargs]

# refinement runs on the sorting's own labels, except in the last cases, which
# throws them away first so that the gmm has to initialize itself with kmeans++
refinement_cases = [(None, rk) for rk in refinement_kwargs]
for strategy in ("tmm", "forward"):
    refinement_cases.append(
        (
            clukw | dict(cluster_strategy="remove_labels"),
            refkw | dict(refinement_strategy=strategy),
        )
    )

# only some methods are good enough to actually test the outcome
eval_clustering_kwargs = [
    dict(cluster_strategy="none"),  # ground truth
    dict(cluster_strategy="dpc"),
]
eval_initial_refinement_kwargs = [
    dict(refinement_strategy="pcmerge", pc_merge_threshold=0.025),
]
eval_refinement_kwargs = [
    dict(refinement_strategy=strategy, demolish_during_selection=False)
    for strategy in ("tmm", "forward")
]
eval_post_refinement_kwargs = [
    pytest.param(
        (
            dict(refinement_strategy="filter", gmm_isolation_threshold=0.5),
            dict(refinement_strategy="agglomerate", dedup_ms=0.5),
        ),
        marks=pytest.mark.skipif(not HAVE_KDEPY, reason="no KDEpy"),
    )
]

eval_clustering_kwargs = [clukw | ck for ck in eval_clustering_kwargs]
eval_initial_refinement_kwargs = [refkw | ck for ck in eval_initial_refinement_kwargs]
eval_refinement_kwargs = [refkw | ck for ck in eval_refinement_kwargs]


@pytest.mark.parametrize("sim_name", ["driftn_szmini", "drifty_szmini"])
@pytest.mark.parametrize("featkw", feature_kwargs)
@pytest.mark.parametrize("cluskw", clustering_kwargs)
def test_clustering(simulations, sim_name, featkw, cluskw):
    if cluskw["cluster_strategy"] == "density_peaks_uhdversion":
        if not featkw["use_amplitude"]:
            return
        featkw = featkw | {"need_xyza": True}
    sim = simulations[sim_name]
    recording = sim["recording"]
    sorting = sim["sorting"]
    motion = sim["motion"]

    features = SimpleMatrixFeatures.from_config(
        sorting=sorting,
        motion=motion,
        clustering_features_cfg=ClusteringFeaturesConfig(**featkw),
        computation_cfg=None,
    )
    clusterer = get_clusterer(
        clustering_cfg=ClusteringConfig(**cluskw),
        refinement_cfgs=None,
    )
    res = clusterer.cluster(
        recording=recording,
        sorting=sorting,
        features=features,
        stable_features=None,
        motion=motion,
    )
    assert res is not None
    assert res.labels is not None
    # dpcs struggle with this.
    # assert np.unique(res.labels).size > 1
    assert res.labels.shape == sorting.labels.shape


@pytest.mark.parametrize("sim_name", ["drifty_szmini", "driftn_szmini"])
@pytest.mark.parametrize("cluskw,refkw", refinement_cases)
def test_refinement(simulations, sim_name, cluskw, refkw):
    sim = simulations[sim_name]
    recording = sim["recording"]
    sorting = sim["sorting"]
    motion = sim["motion"]

    features = SimpleMatrixFeatures.from_config(
        sorting=sorting,
        motion=motion,
        clustering_features_cfg=ClusteringFeaturesConfig(),
        computation_cfg=None,
    )
    clusterer = get_clusterer(
        clustering_cfg=None if cluskw is None else ClusteringConfig(**cluskw),
        refinement_cfgs=[RefinementConfig(**refkw)],
    )
    if clusterer.needs_stable_features():
        stable_features = StableWaveformFeatures.from_config(
            sorting=sorting,
            motion=motion,
            clustering_features_cfg=ClusteringFeaturesConfig(),
            computation_cfg=None,
            interpolate=clusterer.needs_interpolated_features(),
        )
    else:
        stable_features = None
    res = clusterer.cluster(
        recording=recording,
        sorting=sorting,
        features=features,
        stable_features=stable_features,
        motion=motion,
    )
    assert res is not None
    assert res.labels is not None
    assert res.labels.shape == sorting.labels.shape
    assert np.unique(res.labels).size > 1


def test_interpolated_on_request(simulations):
    sim = simulations["drifty_szmini"]
    stored = StableWaveformFeatures.from_config(
        sorting=sim["sorting"],
        motion=sim["motion"],
        clustering_features_cfg=ClusteringFeaturesConfig(),
        computation_cfg=None,
        interpolate=True,
    )
    on_request = StableWaveformFeatures.from_config(
        sorting=sim["sorting"],
        motion=sim["motion"],
        clustering_features_cfg=ClusteringFeaturesConfig(),
        computation_cfg=None,
        interpolate=False,
    )
    assert on_request.interp_features is None
    n = len(sim["sorting"])
    ixs = np.sort(np.random.default_rng(0).choice(n, size=min(n, 1000), replace=False))
    np.testing.assert_allclose(
        stored.interpolated_features(ixs).numpy(),
        on_request.interpolated_features(ixs).numpy(),
        rtol=1e-5,
        atol=1e-5,
    )


def _nice_unique(x):
    u, c = np.unique(x, return_counts=True)
    return u.tolist(), c.tolist()


@pytest.mark.parametrize("sim_name", ["driftn_szmini", "drifty_szmini"])
@pytest.mark.parametrize("cluskw", eval_clustering_kwargs)
@pytest.mark.parametrize("initrefkw", eval_initial_refinement_kwargs)
@pytest.mark.parametrize("refkw", eval_refinement_kwargs)
@pytest.mark.parametrize("postrefkw", eval_post_refinement_kwargs)
def test_accurate(subtests, simulations, sim_name, cluskw, initrefkw, refkw, postrefkw):
    sim = simulations[sim_name]
    recording = sim["recording"]
    sorting = sim["sorting"]
    motion = sim["motion"]

    res_sorting = cluster(
        recording=recording,
        sorting=sorting,
        motion=motion,
        clustering_cfg=ClusteringConfig(**cluskw),
        refinement_cfgs=[
            RefinementConfig(**initrefkw),
            RefinementConfig(**refkw),
            *[RefinementConfig(**v) for v in postrefkw],
        ],
    )
    assert res_sorting.labels is not None

    logger.warning("Merging view")
    for k in np.unique(res_sorting.labels):
        logger.warning(
            f"clu{k.item()} gtu,c:{_nice_unique(sorting.labels[res_sorting.labels == k])}"
        )

    logger.warning("Splitting view")
    for k in np.unique(sorting.labels):
        logger.warning(
            f"GT{k.item()} cluu,c:{_nice_unique(res_sorting.labels[sorting.labels == k])}"
        )

    with subtests.test(msg="rand score"):
        assert rand_score(sorting.labels, res_sorting.labels) > 0.995
    with subtests.test(msg="unit count"):
        assert sorting.n_units == res_sorting.n_units


@pytest.mark.parametrize("sim_name", ["drifty_szmini", "driftn_szmini"])
def test_reorder_by_depth(simulations, sim_name):
    sim = simulations[sim_name]
    sorting = sim["sorting"]
    template_data = sim["templates"]

    sorting1, template_data1 = reorder_templates_by_depth(sorting, template_data)

    assert np.array_equal(sorting.times_samples, sorting1.times_samples)
    assert np.array_equal(sorting.channels, sorting1.channels)
    assert np.array_equal(sorting.labels >= 0, sorting1.labels >= 0)
    if template_data1.registered_geom is None:
        assert template_data.registered_geom is None
    else:
        assert np.array_equal(
            template_data.registered_geom, template_data1.registered_geom
        )

    u0, ix0, c0 = np.unique(sorting.labels, return_counts=True, return_index=True)
    u1, c1 = np.unique(sorting1.labels, return_counts=True)
    assert np.array_equal(u0, u1)
    assert np.array_equal(u0, np.arange(u0.size))
    assert np.array_equal(np.sort(c0), np.sort(c1))

    old_to_new = np.full_like(u0, -1)
    for old_id in range(len(u0)):
        old_ix = ix0[old_id]
        assert sorting.labels[old_ix] == old_id
        new_id = sorting1.labels[old_ix]
        old_to_new[old_id] = new_id

    for old_id, new_id in enumerate(old_to_new):
        assert np.array_equal(
            np.flatnonzero(sorting.labels == old_id),
            np.flatnonzero(sorting1.labels == new_id),
        )
        assert np.array_equal(
            template_data.templates[old_id], template_data1.templates[new_id]
        )
        assert np.array_equal(
            template_data.spike_counts[old_id], template_data1.spike_counts[new_id]
        )
        if template_data.spike_counts_by_channel is not None:
            assert template_data1.spike_counts_by_channel is not None
            assert np.array_equal(
                template_data.spike_counts_by_channel[old_id],
                template_data1.spike_counts_by_channel[new_id],
            )
        else:
            assert template_data1.spike_counts_by_channel is None
        if template_data.raw_std_dev is not None:
            assert template_data1.raw_std_dev is not None
            assert np.array_equal(
                template_data.raw_std_dev[old_id],
                template_data1.raw_std_dev[new_id],
            )
        else:
            assert template_data1.raw_std_dev is None

    w = ptp(template_data1.templates, dim=1)
    if template_data1.spike_counts_by_channel is not None:
        w *= np.sqrt(template_data1.spike_counts_by_channel)
    w /= w.sum(axis=1, keepdims=True)
    if template_data1.registered_geom is not None:
        meanz = np.sum(template_data1.registered_geom[:, 1] * w, axis=1)
        assert np.array_equal(np.argsort(meanz), np.arange(u1.size))
