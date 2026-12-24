import math
from collections.abc import Sequence
from dataclasses import asdict, fields, replace
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import torch

from .cli_util import argfield, dataclass_from_toml
from .py_util import cfg_dataclass, ensure_path, panic

if TYPE_CHECKING:
    from spikeinterface.core import BaseRecording

    from ..config import DARTsortUserConfig, DeveloperConfig

try:
    from importlib.resources import files
except ImportError:
    try:
        from importlib_resources import files  # type: ignore  # ty: ignore[x]
    except ImportError as e:
        raise ValueError("Need python>=3.10 or pip install importlib_resources.") from e

_default_pretrained_path: Traversable = files("dartsort.pretrained")
_default_pretrained_path = _default_pretrained_path.joinpath("single_chan_denoiser.pt")
default_pretrained_path = str(_default_pretrained_path)


PreprocessingStrategy = Literal["none", "ibllike", "ibllikecmr"] | str


@cfg_dataclass
class WaveformConfig:
    """Waveform snippet length parameters

    Defaults yield 42 sample trough offset and 121 total at 30kHz.
    """

    ms_before: float = 1.4
    ms_after: float = 2.6 + 0.1 / 3

    @classmethod
    def from_samples(
        cls,
        samples_before: int,
        samples_after: int,
        sampling_frequency: float = 30_000.0,
    ) -> Self:
        self = cls(
            ms_before=cls.samples_to_ms(samples_before, sampling_frequency),
            ms_after=cls.samples_to_ms(samples_after, sampling_frequency),
        )
        assert self.trough_offset_samples(sampling_frequency) == samples_before
        samples_total = samples_before + samples_after
        if not samples_total % 2:
            raise ValueError(f"{samples_before=} plus {samples_after=} should be odd.")
        assert self.spike_length_samples(sampling_frequency) == samples_total
        return self

    @staticmethod
    def ms_to_samples(ms, sampling_frequency: float = 30_000.0) -> int:
        n_samples = float(ms) * float(sampling_frequency) / 1000.0
        return math.floor(n_samples + 0.5)

    @staticmethod
    def samples_to_ms(n_samples: int, sampling_frequency: float = 30_000.0) -> float:
        return 1000.0 * n_samples / float(sampling_frequency)

    def length_ms(self):
        return self.ms_before + self.ms_after

    def trough_offset_samples(self, sampling_frequency: float = 30_000.0) -> int:
        return self.ms_to_samples(self.ms_before, sampling_frequency=sampling_frequency)

    def spike_length_samples(self, sampling_frequency: float = 30_000.0) -> int:
        length_ms = self.length_ms()
        length = self.ms_to_samples(length_ms, sampling_frequency=sampling_frequency)
        # odd is better for convolution arithmetic elsewhere
        length = 2 * (length // 2) + 1
        return length

    def relative_slice(
        self, other: Self, sampling_frequency: float = 30_000.0
    ) -> slice:
        """My trough-aligned subset of samples in other, which contains me."""
        assert other.ms_before >= self.ms_before
        assert other.ms_after >= self.ms_after
        my_trough = self.trough_offset_samples(sampling_frequency)
        my_len = self.spike_length_samples(sampling_frequency)
        other_trough = other.trough_offset_samples(sampling_frequency)
        other_len = other.spike_length_samples(sampling_frequency)
        start_offset = other_trough - my_trough
        end_offset = (other_len - other_trough) - (my_len - my_trough)
        if start_offset == end_offset == 0:
            return slice(None)
        return slice(start_offset, other_len - end_offset)

    def relative_cfg(self, sl: slice, sampling_frequency: float) -> Self:
        trough = self.trough_offset_samples(sampling_frequency)
        nbefore = trough - sl.start
        nafter = sl.stop - trough
        return self.__class__.from_samples(nbefore, nafter, sampling_frequency)

    def pad(self, padding_ms: float) -> Self:
        return self.__class__(
            ms_before=self.ms_before + padding_ms,
            ms_after=self.ms_after + padding_ms,
        )


InterpMethod = Literal[
    "kriging",
    "kernel",
    "normalized",
    "krigingnormalized",
    "zero",
    "nearest",
    "nan",
    "clampna",
]
InterpKernel = Literal[
    "zero",
    "nearest",
    "idw",
    "rbf",
    "multiquadric",
    "rq",
    "thinplate",
    "nan",
    "clampna",
    "polyharmonic",
]
_kmethods = {"zero", "nearest", "nan", "clampna"}


@cfg_dataclass
class InterpolationParams:
    """Spatial waveform or feature interpolation parameters"""

    method: InterpMethod = "kriging"
    kernel: InterpKernel = "thinplate"
    extrap_method: InterpMethod | None = None
    extrap_kernel: InterpKernel | None = None
    kriging_poly_degree: int = 1
    sigma: float = 10.0
    rq_alpha: float = 0.5
    smoothing_lambda: float = 0.0
    neighborhood_radius: float = 200.0
    polyharmonic_order: int | float = 2

    @property
    def actual_extrap_method(self):
        if self.extrap_method is None:
            return self.method
        return self.extrap_method

    @property
    def actual_extrap_kernel(self):
        if self.extrap_kernel is None:
            return self.kernel
        return self.extrap_kernel

    def extrap_params(self):
        return self.__class__(
            method=self.actual_extrap_method,
            kernel=self.actual_extrap_kernel,
            kriging_poly_degree=self.kriging_poly_degree,
            sigma=self.sigma,
            rq_alpha=self.rq_alpha,
            smoothing_lambda=self.smoothing_lambda,
            neighborhood_radius=self.neighborhood_radius,
            polyharmonic_order=self.polyharmonic_order,
        )

    def extrap_diff(self):
        if self.actual_extrap_method != self.method:
            return True
        if self.actual_extrap_kernel != self.kernel:
            return True
        return False

    def normalize(self) -> Self:
        method = self.method
        kernel = self.kernel
        if method in _kmethods:
            kernel = method
            method = "kernel"

        extrap_method = self.extrap_method
        extrap_kernel = self.extrap_kernel
        if extrap_method in _kmethods:
            extrap_kernel = extrap_method
            extrap_method = "kernel"

        return self.__class__(
            method=method,
            kernel=kernel,  # type: ignore
            extrap_method=extrap_method,
            extrap_kernel=extrap_kernel,  # type: ignore
            kriging_poly_degree=self.kriging_poly_degree,
            sigma=self.sigma,
            rq_alpha=self.rq_alpha,
            smoothing_lambda=self.smoothing_lambda,
            neighborhood_radius=self.neighborhood_radius,
            polyharmonic_order=self.polyharmonic_order,
        )


tps_interp_params = InterpolationParams()
clampna_interp_params = InterpolationParams(method="clampna")
tps_interp_clampna_extrap_params = InterpolationParams(extrap_method="clampna")
default_extrapolation_params = InterpolationParams(
    method="kernel", kernel="rq", sigma=10.0
)

FitSamplingMethod = Literal["random", "amp_reweighted"]
default_fit_sampling_method = "amp_reweighted"
default_fit_max_reweighting = 4.0


@cfg_dataclass
class FitSamplingConfig:
    """Data sampling parameters for model fitting"""

    max_waveforms_fit: int = 50_000
    n_waveforms_fit: int = 40_000
    more_waveforms_fit: int = 2000 * 1024
    n_residual_snips: int = 2 * 4096
    residual_snip_ms: float | None = None
    residual_sampling_target_density: float = 0.5
    seed: int = 0
    fit_sampling: FitSamplingMethod = "amp_reweighted"
    fit_max_reweighting: float = default_fit_max_reweighting
    n_seconds_fit: int = 100
    bucket_sampling_power: float = 0.0
    bucket_sampling_max_reweighting: float = 10.0


default_peeling_fit_sampling_cfg = FitSamplingConfig()
no_resid_peeling_fit_sampling_cfg = FitSamplingConfig(n_residual_snips=0)
default_clustering_fit_sampling_cfg = FitSamplingConfig(
    max_waveforms_fit=1024 * 1000, n_waveforms_fit=1024 * 1000
)


@cfg_dataclass
class ClusteringFeaturesConfig:
    """Parameters to control which features are used for initial clustering"""

    skip: bool = False

    # simple matrix feature controls
    use_x: bool = True
    use_z: bool = True
    motion_aware: bool = True
    use_amplitude: bool = False
    use_signed_amplitude: bool = True
    log_transform_amplitude: bool = False
    amp_log_c: float = 5.0
    amp_scale: float = 3.0
    amplitude_kind: Literal["peak", "ptp", "rms", "stored"] = "ptp"
    x_scale: float = 1.0
    n_main_channel_pcs: int = 5
    n_multi_channel_pcs: int = 0
    multi_channel_pc_radius: float = 50.0
    pc_scale: float = 2.0
    pc_transform: Literal["log", "sqrt", "none"] | None = "none"
    pc_pre_transform_scale: float = 0.5
    adaptive_feature_scales: bool = False
    need_xyza: bool = False

    # stable feature controls
    feature_rank: int = 8

    # interpolation, drift handling
    interp_params: InterpolationParams = tps_interp_params
    motion_depth_mode: Literal["channel", "localization"] = "channel"

    # attribute name registry
    amplitudes_dataset_name: str = "denoised_ptp_amplitudes"
    voltages_dataset_name: str = "collisioncleaned_voltages"
    amplitude_vectors_dataset_name: str = "denoised_ptp_amplitude_vectors"
    localizations_dataset_name: str = "point_source_localizations"
    pca_dataset_name: str = "collisioncleaned_tpca_features"
    raise_for_numerics: bool = False


@cfg_dataclass
class ClusteringConfig:
    """Initial clustering parameters"""

    cluster_strategy: str = "none"
    sampling_cfg: FitSamplingConfig = default_clustering_fit_sampling_cfg

    # global parameters
    random_seed: int = 0
    min_cluster_size: int = 5

    # density peaks parameters
    knn_k: int | None = None
    sigma_local: float = 5.0
    sigma_regional: float | None = 25.0
    n_neighbors_search: int = 50
    radius_search: float = 25.0
    noise_density: float = 0.0
    outlier_radius: float | None = 25.0
    outlier_neighbor_count: int = 10
    dpc_kmeans_cleanup: bool = False

    # gmm density peaks additional parameters
    kmeanspp_initializations: int = 10
    kmeans_iter: int = 100
    components_per_channel: int = 20
    component_overlap: float = 0.95
    hellinger_strong: float = 0.0
    hellinger_weak: float = 0.0
    use_hellinger: bool = True
    gmmdpc_max_sigma: float = 5.0
    mop: bool = True

    # hdbscan parameters
    min_samples: int = 25
    cluster_selection_epsilon: int = 1
    recursive: bool = False

    # grid snap parameters
    grid_dx: float = 15.0
    grid_dz: float = 15.0

    # sklearn clusterer params
    sklearn_class_name: str = "DBSCAN"
    sklearn_kwargs: dict | None = None


WhiteningStrategy = Literal["none", "prewhiten", "prewhiten_postapply", "postwhiten"]
WhiteningEstimator = Literal["fullzca", "localzca", "sparsechol"]


@cfg_dataclass
class WhiteningConfig:
    """Whitening parameters"""

    strategy: WhiteningStrategy = "none"
    estimator: WhiteningEstimator = "localzca"
    interp_params: InterpolationParams = tps_interp_clampna_extrap_params
    radius: float = 200.0
    temporal_length: int | None = 3


TemplateSVDMethod = Literal[
    "collisioncleaned", "spike_sklearn", "peeler", "raw_template"
]


@cfg_dataclass
class TemplateConfig:
    """Template waveform estimation parameters"""

    spikes_per_unit: int = 1024
    with_raw_std_dev: bool = False
    reduction: Literal["median", "mean", "huber"] = "median"
    algorithm: (
        Literal[
            "unitextract",
            "peelreduce",
            "peelreduce_if_mean",
        ]
        | str
    ) = "peelreduce"
    denoising_method: Literal["none", "exp_weighted", "svd"] = "svd"
    grab_chunk_length_samples: int = 30_000
    units_per_job: int = 8
    whitening: WhiteningConfig = WhiteningConfig()

    # -- template construction parameters
    # registered templates?
    registered_templates: bool = True
    min_fraction_at_shift: float = 0.25
    min_count_at_shift: int = 25
    template_interp_params: InterpolationParams = tps_interp_clampna_extrap_params

    superres: bool = False
    superres_subdivide: bool = True
    superres_max_row_pitch_um: float = 21.0
    superres_fit_radius_um: float = 300.0
    superres_smoothness: float = 1.0
    superres_shrinkage: float = 1e-6
    superres_interp_params: InterpolationParams = tps_interp_clampna_extrap_params
    huber_quantile: float = 0.9
    huber_radius_um: float = 75.0

    # low rank denoising?
    denoising_rank: int = 5
    denoising_fit_radius: float = 75.0
    denoising_fit_sampling_cfg: FitSamplingConfig = replace(
        default_peeling_fit_sampling_cfg, n_residual_snips=0
    )
    template_min_channel_amplitude: float = 1.0
    svd_method: TemplateSVDMethod = "raw_template"
    try_reload_svd: bool = True
    svd_alignment_iterations: int = 0
    svd_alignment_ms: float = 0.75
    svd_min_explained_variance: float = 5e-3

    # exp weight denoising
    exp_weight_snr_threshold: float = 50.0

    # where to find data if needed
    amplitudes_dataset_name: str = "denoised_ptp_amplitudes"
    localizations_dataset_name: str = "point_source_localizations"

    @property
    def use_svd(self) -> bool:
        return self.denoising_method in ("svd", "exp_weighted")

    def actual_algorithm(self) -> str:
        if self.reduction == "huber":
            svd_align = self.svd_alignment_iterations and self.svd_alignment_ms
            if (
                self.denoising_method != "svd"
                or self.svd_method == "peeler"
                or svd_align
            ):
                raise ValueError(
                    "Huber template reduction needs denoising_method='svd', a "
                    "pre-fit svd_method, and no SVD alignment."
                )
        if self.superres or self.reduction == "huber":
            assert self.algorithm in ("peelreduce", "peelreduce_if_mean")
            return "peelreduce"
        if self.algorithm.endswith("_if_mean") and self.reduction == "mean":
            return self.algorithm.removesuffix("_if_mean")
        elif self.algorithm.endswith("_if_mean"):
            return "unitextract"
        else:
            return self.algorithm


raw_template_cfg = TemplateConfig(
    reduction="mean",
    denoising_method="none",
    template_interp_params=clampna_interp_params,
)

RealignStrategy = Literal[
    "mainchan_trough_factor",
    "dredge",
    "snr_weighted_trough_factor",
    "normsq_weighted_trough_factor",
    "ampsq_weighted_trough_factor",
    "mainchan_svd_trough_factor",
    "snr_weighted_svd_trough_factor",
    "normsq_weighted_svd_trough_factor",
    "ampsq_weighted_svd_trough_factor",
]


@cfg_dataclass
class TemplateRealignmentConfig:
    """Template waveform alignment parameters"""

    realign_peaks: bool = True
    realign_strategy: RealignStrategy = "snr_weighted_trough_factor"
    realign_shift_ms: float = 1.5
    trough_factor: float = 3.0
    template_cfg: TemplateConfig = raw_template_cfg
    min_pair_corr: float = 0.8


@cfg_dataclass
class TemplateMergeConfig:
    """Parameters describing how to judge whether to merge groups of templates"""

    distance_kind: Literal[
        "scaled_normeuc", "deconv", "max", "weighted_scaled_normeuc"
    ] = "weighted_scaled_normeuc"
    linkage: str = "complete"
    merge_distance_threshold: float = 0.05
    cross_merge_distance_threshold: float = 0.5
    min_spatial_cosine: float = 0.75
    temporal_upsampling_factor: int = 4
    amplitude_scaling_variance: float = 0.01**2
    amplitude_scaling_boundary: float = 1.0 / 3.0
    svd_compression_rank: int = 5
    max_shift_ms: float = 1.5
    weighted_dist_min_iou: float = 0.75
    weighted_dist_radius: float = 100.0

    template_cfg: TemplateConfig | None = TemplateConfig()
    waveform_cfg: WaveformConfig = WaveformConfig()
    whitening: WhiteningConfig = WhiteningConfig()

    def to_template_config(self, template_cfg: TemplateConfig | None = None):
        if template_cfg is None:
            assert self.template_cfg is not None
            template_cfg = self.template_cfg
        return replace(
            template_cfg,
            superres_subdivide=False,
            denoising_method="svd",
            denoising_rank=self.svd_compression_rank,
            whitening=self.whitening,
        )


MixtureStep = Literal["split", "singlesplit", "merge", "demolish"]
NoiseCovKind = Literal["kronecker", "identity"]
ComponentDistanceMetric = Literal["euc", "cosine", "normeuc", "scaled_normeuc"]
KmeansppSelection = Literal["phi", "marginal"]
KmeansppStopping = Literal["patience", "dpmeanspp", "patientdpmeanspp"]
SplitKmeansppMetric = Literal["euc", "scaled_normeuc"]
SpikeStorage = Literal["device", "cpu"]


@cfg_dataclass
class KmeansppConfig:
    tries: int = 5
    stop_dist: float = 4.5
    patience: int = 21
    greedy_proposals: int = 1
    neighb_overlap: float | None = None
    selection: KmeansppSelection = "marginal"
    stopping: KmeansppStopping = "dpmeanspp"
    alpha: float = 2.0
    min_fraction: float | None = None
    max_components_per_channel: int = 5


@cfg_dataclass
class RefinementConfig:
    """Parameters for clustering refinement"""

    refinement_strategy: str = "tmm"
    sampling_cfg: FitSamplingConfig = default_clustering_fit_sampling_cfg

    # pcmerge
    pc_merge_threshold: float = 0.1
    pc_merge_metric: str = "normeuc"
    pc_merge_spikes_per_unit: int = 4096
    pc_merge_linkage: str = "complete"
    pc_merge_rank: int = 5
    pc_merge_min_iou: float = 0.95

    # -- gmm parameters
    # noise params
    cov_kind: NoiseCovKind = "kronecker"

    # model params
    neighb_overlap: float = 0.75
    explore_neighb_steps: int = 0
    min_count: int = 5
    split_min_count: int = 5
    channels_count_min: int = 1
    signal_rank: int = 3
    initialize_at_rank_0: bool = True
    cl_alpha: float = 0.05
    cl_split_only: bool = True
    demolish_cl_alpha: float = 0.0
    initial_basis_shrinkage: float = 1.0
    n_spikes_fit: int = 4096
    distance_metric: ComponentDistanceMetric = "scaled_normeuc"
    n_candidates: int = 5
    merge_group_size: int = 5
    n_search: int | None = 3
    n_explore: int | None = None
    train_batch_size: int = 4096
    eval_batch_size: int = 4096
    spike_storage: SpikeStorage = "cpu"
    split_friend_distance: float = 0.8
    split_distance_threshold: float = 1.5
    merge_distance_threshold: float = 1.5
    distance_min_count_overlap: float = 0.65
    criterion_em_iters: int = 3
    hold_out_criterion: bool = True
    n_em_iters: int = 250
    em_converged_atol: float = 5e-3
    n_total_iters: int = 1
    mixture_steps: Sequence[MixtureStep] = ("split", "merge", "demolish")
    prior_pseudocount: float = 0.0
    kmeansk: int = 4
    single_split_k: int = 3
    kmeans_tries: int = 10
    kmeans_beta: float = 50.0
    kmeanspp_cfg: KmeansppConfig = KmeansppConfig()
    full_proposal_every: int = 10
    main_min_iters: int = 20
    search_adj: Literal["top", "explore"] = "top"
    robust_strategy: Literal["none", "huber"] = "none"
    huber_quantile: float = 0.9
    huber_noise: bool = True
    criterion_clip_level: float | None = 1.0
    demolition_min_resp_ratio: float = 0.0
    demolish_during_selection: bool = False
    em_after_demolish: bool = True
    whiten_split: bool = True
    split_kmeanspp_metric: SplitKmeansppMetric = "euc"
    fix_responsibilities_in_split: bool = True
    scale_dist_args: tuple[float, float, float] = (0.01, 3.0 / 4.0, 4.0 / 3.0)
    whiten_dist: bool = True

    # parameters for "forward model", a latent GP GMM which models drift "forward"
    forward_mean_prior_std: float = 3.0
    forward_basis_prior_std: float = 0.5
    forward_mstep_solver: Literal["joint", "ecm"] = "joint"
    forward_ecm_sweeps: int = 1
    forward_kernel_length_scale_um: float = 100.0
    forward_kernel_truncation_radius_um: float = 60.0
    forward_kernel_phase_bins: int = 16
    forward_srgeom_max_row_pitch_um: float = 21.0

    # template merge parameters
    template_merge_cfg: TemplateMergeConfig | None = TemplateMergeConfig(
        linkage="single"
    )

    # agglomeration: which pairs are allowed to merge
    glom_force_merge_template_distance: float = 0.3

    # agglomeration: refractory violations across groups
    glom_violation_ms: float = 1.0
    glom_jitter_ms: float = 20.0
    glom_min_violation_evidence: float = 10.0
    glom_violation_threshold: float | None = 0.3
    glom_veto_threshold: float | None = None

    # forward_backward parameters
    chunk_size_s: float = 300.0
    log_c: float = 5.0
    feature_scales: tuple[float, float, float] = (1.0, 1.0, 50.0)
    adaptive_feature_scales: bool = False

    # stable waveform feature controls
    cov_radius: float = 200.0
    val_proportion: float = 0.5
    impute_kind: Literal["interp", "impute"] = "impute"
    noise_interp_params: InterpolationParams = tps_interp_clampna_extrap_params

    # bad unit filter params
    gmm_isolation_threshold: float | None = None
    gmm_isolation_neighbor_fraction: float = 0.9
    collision_cleaning_error_threshold: float | None = None

    max_cc_flag_rate: float = 1.0
    cc_flag_entropy_cutoff: float = 2.0
    cc_flag_excess_rate: float | None = None
    cc_flag_temporal_radius_samples: int = 7
    cc_flag_dedup_temporal_radius_samples: int = 7
    cc_flag_spatial_dedup_radius_um: float | None = 50.0
    cc_flag_radius_um: float = 200.0
    cc_flag_chance_jitter_samples: int = 150
    cc_flag_chance_draws: int = 2

    # deduplication control
    dedup_ms: float = 0.25
    censor_ms: float = 0.25


TPCADenoiserFitStage = Literal["during_nn_training", "peeling"]


@cfg_dataclass
class FeaturizationConfig:
    """Featurization and denoising configuration

    Parameters for a featurization and denoising pipeline
    which has the flow:
    [input waveforms]
        -> [featurization of input waveforms]
        -> [denoising]
        -> [featurization of output waveforms]

    The flags below allow users to control which features
    are computed for the input waveforms, what denoising
    operations are applied, and what features are computed
    for the output (post-denoising) waveforms.

    Users who'd rather do something not covered by this
    typical case can manually instantiate a WaveformPipeline
    and pass it into their peeler.
    """

    skip: bool = False
    extract_radius: float = 150.0

    # -- denoising configuration
    do_nn_denoise: bool = False
    do_tpca_denoise: bool = True
    tpca_denoise_fit: TPCADenoiserFitStage = "peeling"
    do_enforce_decrease: Literal["yes", "no", "loc_only"] = "loc_only"
    # turn off features below
    denoise_only: bool = False

    # -- featurization configuration
    save_input_voltages: bool = True
    save_input_waveforms: bool = False
    save_input_tpca_projs: bool = True
    compute_input_tpca_projs_regardless: bool = False
    save_output_waveforms: bool = False
    save_output_tpca_projs: bool = False
    save_collidedness: bool = False
    save_amplitudes: bool = True
    save_amplitude_vectors: bool = False
    save_all_amplitudes: bool = False
    # per-channel amplitudes of the output waveform, saved even under denoise_only.
    # in the subtraction pipeline the output waveform is the one removed from the
    # trace, so these describe what subtraction deposited on each channel.
    output_amplitude_vectors: Literal["none", "ptp", "peak"] = "none"
    # localization runs on output waveforms
    do_localization: bool = True
    localization_radius: float = 100.0
    # these are saved always if do_localization
    localization_amplitude_type: Literal["peak", "ptp"] = "peak"
    localization_decay_power: int = 1
    localization_model: Literal["pointsource", "dipole", "gaussian"] = "pointsource"
    nn_localization: bool = True
    additional_com_localization: bool = False
    singlechan_denoised_amplitudes_and_localizations: bool = False

    # -- further info about denoising
    nn_denoiser_class_name: str = "Decollider"
    nn_denoiser_pretrained_path: str | None = None
    nn_denoiser_train_epochs: int = 100
    nn_denoiser_epoch_size: int = 200 * 256
    nn_denoiser_extra_kwargs: dict | None = argfield(None, cli=False)
    score_filter_radius_um: float | None = None

    # optionally restrict how many channels TPCA are fit on
    tpca_fit_radius: float = 75.0
    tpca_rank: int = 8
    tpca_centered: bool = False
    learn_cleaned_tpca_basis: bool = False
    vq_proposal_filters: int = 0
    input_tpca_waveform_cfg: WaveformConfig | None = WaveformConfig(
        ms_before=0.75, ms_after=1.25
    )
    tpca_max_waveforms: int = 40_000
    tpca_from_templates: bool = True

    # mixture model
    use_gmm_classifier: bool = False
    pre_gmm_clustering_cfg: ClusteringConfig | None = None
    pre_gmm_refinement_cfgs: Sequence[RefinementConfig | None] | None = None
    gmm_refinement_cfg: RefinementConfig | None = None
    gmm_clustering_features_cfg: ClusteringFeaturesConfig | None = None

    # helper for fitting whiteners
    fit_disabled_whitener: bool = False
    whiten_cfg: WhiteningConfig | None = None

    # used when naming datasets saved to h5 files
    input_waveforms_name: str = "collisioncleaned"
    output_waveforms_name: str = "denoised"


PeakSign = Literal["pos", "neg", "both"]

DetectionProposal = Literal["voltage", "tpca", "vq"]

SubtractionRealignment = Literal[
    "none",
    "denoiser",
    "tpca1_xcorr",
    "tpca1_xcorr_energy",
    "tpca1_signedxcorr",
    "tpca1_signedxcorr_energy",
    "svd",
]

WaveformKind = Literal["collisioncleaned", "denoised"]


@cfg_dataclass
class SubtractionConfig:
    """Parameters for neural-net based spike detection"""

    # peeling common
    chunk_length_samples: int = 30_000
    fit_only: bool = False

    detection_proposal: DetectionProposal = "tpca"
    proposal_filters: int = 1
    propose_with_score_net: bool = False
    proposal_trough_priority: float | None = None

    voltage_threshold: float = 3.0
    proposal_threshold: float = 7.0
    score_net_threshold: float = 5.0
    subtraction_threshold: float = 9.0
    threshold_before_whitening: float = 10.0

    # subtraction
    peak_sign: PeakSign = "both"
    realignment: SubtractionRealignment = "denoiser"
    realignment_shift: int = 5
    dedup_realigned: bool = False
    relative_peak_radius_samples: int = 5
    relative_peak_radius_um: float | None = 35.0
    spatial_dedup_radius_um: float | None = 50.0
    temporal_dedup_radius_samples: int = 7
    remove_exact_duplicates: bool = True
    subtract_global_dedup: bool = True
    positive_temporal_dedup_radius_samples: int = 41
    subtract_radius_um: float = 200.0
    trough_priority: float | None = 2.0
    max_iter: int = 200
    whiten: bool = True
    denoise_before_localization: bool = False
    denoise_before_amplitudes: bool = False
    whiten_cfg: WhiteningConfig | None = WhiteningConfig(strategy="prewhiten_postapply")

    # how will waveforms be denoised before subtraction?
    # users can also save waveforms/features during subtraction
    subtraction_denoising_cfg: FeaturizationConfig = FeaturizationConfig(
        denoise_only=True,
        do_nn_denoise=True,
        tpca_denoise_fit="peeling",
        extract_radius=200.0,
        input_waveforms_name="raw",
        output_waveforms_name="subtracted",
    )

    # initial denoiser fitting parameters
    first_denoiser_max_waveforms_fit: int = 512_000
    first_denoiser_noise_snips: int = 100 * 256
    first_denoiser_noise_snip_length_mul: float = 2.5
    first_denoiser_noise_density: float = 0.5
    first_denoiser_thinning: float = 0.0
    first_denoiser_temporal_jitter: int = 3
    first_denoiser_spatial_jitter: float = 35.0
    first_denoiser_spatial_dedup_radius: float = 100.0

    # for debugging / vis
    save_iteration: bool = False
    save_residnorm_decrease: bool = False


@cfg_dataclass
class ThresholdingConfig:
    """Parameters for threshold-crossing spike detection"""

    # peeling common
    chunk_length_samples: int = 30_000

    # thresholding
    detection_proposal: DetectionProposal = "voltage"
    proposal_filters: int = 1
    voltage_threshold: float = 4.0
    proposal_threshold: float = 5.0
    max_spikes_per_chunk: int | None = None
    peak_sign: Literal["pos", "neg", "both"] = "both"
    spatial_dedup_radius_um: float = 150.0
    relative_peak_radius_um: float | None = 35.0
    relative_peak_radius_samples: int = 5
    temporal_dedup_radius_samples: int = 11
    remove_exact_duplicates: bool = True

    thinning: float = 0.0
    time_jitter: int = 0
    spatial_jitter_radius: float = 0.0
    trough_priority: float | None = 2.0
    shave_score: float = 10.0


@cfg_dataclass
class MatchingConfig:
    """Template matching pursuit parameters"""

    # peeling common
    chunk_length_samples: int = 30_000
    max_spikes_per_second: int = 16384
    cd_iter: int = 0
    coarse_cd: bool = True

    # template matching parameters
    threshold: float = 6.0
    template_svd_compression_rank: int = 5
    template_svd_compression_min_explained_variance: float = 5e-3
    up_factor: int = 4
    upsampling_radius: int = 8
    template_min_channel_amplitude: float = 1.0
    amplitude_scaling_variance: float = 0.01**2
    amplitude_scaling_boundary: float = 1.0 / 3.0
    max_iter: int = 100
    channel_selection: Literal["template", "amplitude"] = "template"
    channel_selection_radius: float | None = None
    template_type: Literal["individual_compressed_upsampled", "drifty", "debug"] = (
        "drifty"
    )
    up_method: Literal["interpolation", "keys3", "keys4", "direct"] = "keys4"
    drift_interp_params: InterpolationParams = tps_interp_clampna_extrap_params
    upsampling_compression_map: Literal["yass", "none"] = "yass"
    whitening: WhiteningConfig = WhiteningConfig(strategy="prewhiten_postapply")
    whiten_features: bool = False
    margin_factor: int = 2
    peak_dt: int = 3

    # template postprocessing parameters
    min_template_ptp: float = 1.0
    always_keep_ptp: float = 10.0
    min_template_snr: float = 0.0
    min_template_count: int = 10
    depth_order: bool = True
    template_merge_cfg: TemplateMergeConfig | None = TemplateMergeConfig()
    template_realignment_cfg: TemplateRealignmentConfig = TemplateRealignmentConfig()
    precomputed_templates_npz: str | None = None
    delete_pconv: bool = True


MotionBatchingMode = Literal["full", "online", "coarse_guided_online"]


@cfg_dataclass
class MotionEstimationConfig:
    """Configure motion estimation."""

    do_motion_estimation: bool = True

    # DREDge parameters
    motion_batching_mode: MotionBatchingMode = "full"
    motion_chunk_len_s: float = 3000.0
    motion_coarse_bin_s: float = 600.0
    motion_coarse_max_dt_s: float | None = None
    motion_fine_max_disp_um: float | None = None
    probe_boundary_padding_um: float = 100.0
    spatial_bin_length_um: float = 1.0
    temporal_bin_length_s: float = 1.0
    smoothing_um: float | None = 3.0
    smoothing_s: float | None = None
    window_step_um: float = 400.0
    window_scale_um: float = 600.0
    window_margin_um: float | None = argfield(default=None, arg_type=float)
    max_dt_s: float = 500.0
    max_disp_um: float | None = argfield(
        default=None,
        arg_type=float,
        doc="Will be set to win_scale_um / 4 if left blank.",
    )
    correlation_threshold: float = 0.1
    weight_threshold: float = 0.2
    min_amplitude: float | None = argfield(default=None, arg_type=float)
    rigid: bool = False
    speed_limit_um_per_s: float = argfield(
        default=500.0,
        arg_type=float,
        doc="Motion bins exceeding this speed will be replaced by interpolation.",
    )
    max_dist_from_median_um: float = argfield(
        default=250.0,
        arg_type=float,
        doc="Motion bins farther than this from the local median will be replaced by interpolation.",
    )
    median_neighborhood_bins: int = 51

    # if spikes are needed, a thresholding detection is run
    tpca_rank: int = 8
    localization_radius_um: float = 100.0
    threshold_cfg: ThresholdingConfig = ThresholdingConfig()


@cfg_dataclass
class ComputationConfig:
    """Multiprocessing or threading parameters"""

    n_jobs_cpu: int = 0
    n_jobs_gpu: int = 0
    n_jobs_small: int = -2
    n_jobs_small_gpu: int = 4
    executor: str = "threading_unless_multigpu"
    device: str | None = argfield(default=None, arg_type=str)
    tmpdir_parent: str | None = None
    low_memory: bool = False

    @classmethod
    def from_n_jobs(cls, n_jobs, n_jobs_small=8):
        return cls(n_jobs_cpu=n_jobs, n_jobs_gpu=n_jobs, n_jobs_small=n_jobs_small)

    def actual_device(self):
        if self.device is None:
            have_cuda = torch.cuda.is_available()
            if have_cuda:
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(self.device)

    def actual_n_jobs(self, small: bool = False, cpu: bool = False):
        if cpu or self.actual_device().type == "cpu":
            if small:
                return self.n_jobs_small
            else:
                return self.n_jobs_cpu
        else:
            if small:
                return self.n_jobs_small_gpu
            else:
                return self.n_jobs_gpu

    def is_multi_gpu(self):
        if self.n_jobs_gpu in (0, 1):
            return False
        dev = self.actual_device()
        if dev.type != "cuda":
            return False
        if dev.index is not None:
            return False
        return torch.cuda.device_count() > 1

    def maybe_tmpdir_parent(self) -> Path | None:
        if self.tmpdir_parent is None:
            return None
        return ensure_path(self.tmpdir_parent, strict=True)


# default configs, used as defaults for kwargs in main.py etc
default_waveform_cfg = WaveformConfig()
default_featurization_cfg = FeaturizationConfig()
default_subtraction_cfg = SubtractionConfig()
default_thresholding_cfg = ThresholdingConfig()
default_template_cfg = TemplateConfig()
default_matching_template_cfg = TemplateConfig(
    reduction="huber",
    superres=True,
    whitening=WhiteningConfig(strategy="prewhiten_postapply"),
)
default_clustering_cfg = ClusteringConfig()
default_clustering_features_cfg = ClusteringFeaturesConfig()
default_matching_cfg = MatchingConfig()
default_motion_estimation_cfg = MotionEstimationConfig()
default_computation_cfg = ComputationConfig()
default_motion_computation_cfg = ComputationConfig(n_jobs_gpu=2)
default_refinement_cfg = RefinementConfig()
default_initial_refinement_cfg = RefinementConfig(
    mixture_steps=("split", "demolish", "split", "demolish")
)
default_pre_refinement_cfg = RefinementConfig(refinement_strategy="pcmerge")
default_agglomerate_cfg = RefinementConfig(
    refinement_strategy="agglomerate",
    template_merge_cfg=TemplateMergeConfig(
        merge_distance_threshold=0.6,
        linkage="complete",
        template_cfg=TemplateConfig(
            reduction="huber", superres=True, superres_subdivide=False
        ),
    ),
)
default_post_refinement_cfg = RefinementConfig(
    refinement_strategy="filter", cc_flag_excess_rate=0.3
)
default_post_refinement_cfgs = (default_post_refinement_cfg,)
default_clean_cfg = RefinementConfig(
    refinement_strategy="clean", template_merge_cfg=None
)
default_final_refinement_cfgs = (default_agglomerate_cfg, default_clean_cfg)


@cfg_dataclass
class DARTsortInternalConfig:
    """This is an internal object. Make a DARTsortUserConfig, not one of these."""

    waveform_cfg: WaveformConfig = default_waveform_cfg
    featurization_cfg: FeaturizationConfig = default_featurization_cfg
    peeler_sampling_cfg: FitSamplingConfig = default_peeling_fit_sampling_cfg
    initial_detection_cfg: SubtractionConfig | MatchingConfig | ThresholdingConfig = (
        default_subtraction_cfg
    )
    template_cfg: TemplateConfig = default_matching_template_cfg
    clustering_cfg: ClusteringConfig = default_clustering_cfg
    clustering_features_cfg: ClusteringFeaturesConfig = default_clustering_features_cfg
    initial_refinement_cfg: RefinementConfig = default_initial_refinement_cfg
    pre_refinement_cfg: RefinementConfig | None = default_pre_refinement_cfg
    refinement_cfg: RefinementConfig = default_refinement_cfg
    post_refinement_cfgs: Sequence[RefinementConfig] = default_post_refinement_cfgs
    final_refinement_cfgs: Sequence[RefinementConfig] = default_final_refinement_cfgs
    clean_cfg: RefinementConfig | None = default_clean_cfg
    matching_cfg: MatchingConfig = default_matching_cfg
    motion_estimation_cfg: MotionEstimationConfig = default_motion_estimation_cfg
    computation_cfg: ComputationConfig = default_computation_cfg
    motion_computation_cfg: ComputationConfig = default_motion_computation_cfg

    # high level behavior
    fit_motion_models_only: bool = False
    dredge_only: bool = False
    fit_matching_models_only: bool = False
    detection_type: Literal["subtract", "match", "threshold"] = "subtract"
    preprocessing: PreprocessingStrategy = "ibllikecmr"
    already_preprocessed: Literal["yes", "no", "assume_yes_if_float"] = (
        "assume_yes_if_float"
    )
    preprocessing_dtype: Literal["float16", "float32"] = "float32"
    matching_iterations: int = 1
    recluster_after_matching: bool = False
    # subsampling: intermediate peels will continue until both criteria satisfied
    # need at least this many spikes
    subsampling_spikes_per_channel: int | None = 5000
    # need to cover at least this fraction of chunks or this many seconds, whichever is smaller
    subsampling_presence: float = 0.025
    subsampling_max_seconds: float = math.inf

    # development / debugging flags
    work_in_tmpdir: bool = False
    copy_recording_to_tmpdir: Literal["yes", "no", "if_preprocessing"] = (
        "if_preprocessing"
    )
    workdir_follow_symlinks: bool = False
    workdir_copier: Literal["shutil", "rsync"] = "shutil"
    tmpdir_parent: str | None = None
    link_from: str | None = None
    link_step: Literal[
        "denoising", "detection", "refined0", "matching1_models", "matching1"
    ] = "refined0"
    save_intermediate_labels: bool = False
    save_intermediate_features: bool = False
    save_final_features: bool = True
    save_full_final_residual: bool = False
    always_save_detailed_features: bool = False
    save_everything_on_error: bool = False
    save_fit_data: bool = False

    def maybe_tmpdir_parent(self) -> Path | None:
        if self.tmpdir_parent is not None:
            return ensure_path(self.tmpdir_parent, strict=True)
        if self.computation_cfg.tmpdir_parent is not None:
            return ensure_path(self.computation_cfg.tmpdir_parent, strict=True)
        return None

    @property
    def is_subsampling(self) -> bool:
        return self.subsampling_spikes_per_channel is not None and (
            self.subsampling_presence != 1.0
            or math.isfinite(self.subsampling_max_seconds)
        )

    def subsampling_fraction(self, recording: "BaseRecording") -> float:
        assert self.subsampling_presence > 0.0
        assert self.subsampling_max_seconds > 0.0
        duration_s = recording.get_num_samples() / recording.sampling_frequency
        return min(
            1.0, self.subsampling_presence, self.subsampling_max_seconds / duration_s
        )

    def use_gmm_classifier(self, is_final: bool) -> bool:
        return (
            is_final
            and self.is_subsampling
            and self.refinement_cfg.refinement_strategy in ("tmm", "forward")
        )

    @property
    def save_detailed_features(self) -> bool:
        return self.recluster_after_matching or self.always_save_detailed_features

    @property
    def matching_classifier_featurization_cfg(self) -> FeaturizationConfig:
        return replace(
            self.featurization_cfg,
            save_input_tpca_projs=self.save_detailed_features,
            compute_input_tpca_projs_regardless=True,
            use_gmm_classifier=True,
            pre_gmm_clustering_cfg=(
                self.clustering_cfg if self.recluster_after_matching else None
            ),
            gmm_clustering_features_cfg=self.clustering_features_cfg,
            save_amplitude_vectors=self.always_save_detailed_features,
            pre_gmm_refinement_cfgs=[self.pre_refinement_cfg],
            gmm_refinement_cfg=self.refinement_cfg,
        )

    @property
    def matching_classifier_clustering_features_cfg(self) -> ClusteringFeaturesConfig:
        if self.save_detailed_features:
            return self.clustering_features_cfg
        return replace(
            self.clustering_features_cfg, n_main_channel_pcs=0, n_multi_channel_pcs=0
        )


def as_developer_config(
    cfg: "str | Path | DARTsortUserConfig | DeveloperConfig",
) -> "DeveloperConfig":
    """Load a .toml config file, or convert a DARTsortUserConfig

    Parameters
    ----------
    cfg : str | Path | DARTsortUserConfig | DeveloperConfig
        If str or Path, it should point to a .toml file.

    Returns
    -------
    DeveloperConfig
    """
    from dartsort.config import DARTsortUserConfig, DeveloperConfig

    if isinstance(cfg, (str, Path)):
        cfg0 = cfg

        try:
            cfg = ensure_path(cfg, strict=True)
        except OSError as e:
            raise ValueError(f"Configuration file {cfg0} does not exist.") from e

        try:
            cfg = dataclass_from_toml((DeveloperConfig,), cfg)
        except Exception as e:
            raise ValueError(
                f"Could not read configuration from {cfg0}. More error info above."
            ) from e

    if isinstance(cfg, DeveloperConfig):
        return cfg
    if isinstance(cfg, DARTsortUserConfig):
        return DeveloperConfig(**asdict(cfg))
    raise TypeError(f"Can't make a DeveloperConfig from a {type(cfg).__name__}.")


def to_internal_config(cfg) -> DARTsortInternalConfig:
    """Laundromat of configuration formats

    Parameters
    ----------
    cfg : str | Path | DARTsortUserConfig | DeveloperConfig | DARTsortInternalConfig
        If str or Path, it should point to a .toml file.

    Returns
    -------
    DARTsortInternalConfig
    """
    if isinstance(cfg, DARTsortInternalConfig):
        return cfg
    cfg = as_developer_config(cfg)

    waveform_cfg = WaveformConfig(ms_before=cfg.ms_before, ms_after=cfg.ms_after)
    whiten_cfg = _whitening_cfg(cfg)
    template_cfg = _template_cfg(cfg, whiten_cfg)
    initial_detection_cfg = _initial_detection_cfg(cfg, whiten_cfg)
    clustering_sampling_cfg = _clustering_sampling_cfg(cfg)
    refinement_cfg = _refinement_cfg(cfg, clustering_sampling_cfg)
    pre_refinement_cfg = _pre_refinement_cfg(cfg)
    clean_cfg = _clean_cfg(cfg)
    agg_cfg = _agglomerate_cfg(cfg, waveform_cfg, whiten_cfg, template_cfg)

    return DARTsortInternalConfig(
        waveform_cfg=waveform_cfg,
        featurization_cfg=_featurization_cfg(cfg),
        initial_detection_cfg=initial_detection_cfg,
        peeler_sampling_cfg=_peeler_sampling_cfg(cfg),
        template_cfg=_matching_template_cfg(template_cfg),
        clustering_cfg=_clustering_cfg(cfg, clustering_sampling_cfg),
        pre_refinement_cfg=pre_refinement_cfg,
        initial_refinement_cfg=_initial_refinement_cfg(cfg, refinement_cfg),
        post_refinement_cfgs=_post_refinement_cfgs(
            cfg, pre_refinement_cfg, initial_detection_cfg
        ),
        final_refinement_cfgs=_final_refinement_cfgs(cfg, agg_cfg, clean_cfg),
        clean_cfg=clean_cfg,
        refinement_cfg=refinement_cfg,
        matching_cfg=_matching_cfg(cfg, whiten_cfg),
        clustering_features_cfg=_clustering_features_cfg(cfg),
        motion_estimation_cfg=_motion_estimation_cfg(cfg),
        computation_cfg=_computation_cfg(cfg),
        motion_computation_cfg=_motion_computation_cfg(cfg),
        preprocessing=cfg.preprocessing,
        already_preprocessed=cfg.already_preprocessed,
        preprocessing_dtype=cfg.preprocessing_dtype,
        detection_type=cfg.detection_type,
        fit_motion_models_only=cfg.fit_motion_models_only,
        dredge_only=cfg.dredge_only,
        fit_matching_models_only=cfg.fit_matching_models_only,
        matching_iterations=cfg.matching_iterations,
        recluster_after_matching=cfg.recluster_after_matching,
        work_in_tmpdir=cfg.work_in_tmpdir,
        copy_recording_to_tmpdir=cfg.copy_recording_to_tmpdir,
        workdir_copier=cfg.workdir_copier,
        workdir_follow_symlinks=cfg.workdir_follow_symlinks,
        tmpdir_parent=cfg.tmpdir_parent,
        save_intermediate_labels=cfg.save_intermediates,
        save_intermediate_features=cfg.save_intermediates,
        save_final_features=cfg.save_final_features,
        save_full_final_residual=cfg.save_full_final_residual,
        save_everything_on_error=cfg.save_everything_on_error,
        save_fit_data=cfg.save_fit_data,
        link_from=cfg.link_from,
        link_step=cfg.link_step,
        subsampling_spikes_per_channel=cfg.subsampling_spikes_per_channel,
        subsampling_presence=cfg.subsampling_presence,
        subsampling_max_seconds=cfg.subsampling_max_seconds,
        always_save_detailed_features=cfg.always_save_detailed_features,
    )


default_dartsort_cfg = DARTsortInternalConfig()

# configs which are commonly used for specific tasks
unshifted_raw_template_cfg = TemplateConfig(
    registered_templates=False, denoising_method="none"
)
waveforms_only_featurization_cfg = FeaturizationConfig(
    do_tpca_denoise=False,
    do_enforce_decrease="no",
    save_input_tpca_projs=False,
    save_amplitudes=False,
    do_localization=False,
    input_waveforms_name="raw",
    save_input_voltages=True,
    save_input_waveforms=True,
)
skip_featurization_cfg = FeaturizationConfig(skip=True)


if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals(
        [
            WaveformConfig,
            FitSamplingConfig,
            ClusteringConfig,
            ClusteringFeaturesConfig,
            FeaturizationConfig,
            KmeansppConfig,
            RefinementConfig,
            InterpolationParams,
            TemplateMergeConfig,
            TemplateConfig,
            TemplateRealignmentConfig,
            WhiteningConfig,
        ]
    )


# -- step config builders


def _interp_params(kind: str) -> InterpolationParams:
    if kind == "tps":
        return tps_interp_clampna_extrap_params
    if kind == "clampna":
        return clampna_interp_params
    raise ValueError(f"Unknown interpolation kind {kind!r}.")


def _whitening_cfg(cfg: "DeveloperConfig") -> WhiteningConfig:
    return WhiteningConfig(
        strategy=cfg.whiten_strategy,
        estimator=cfg.whiten_estimator,
        radius=cfg.subtraction_radius_um,
        interp_params=_interp_params(cfg.template_interp_kind),
        temporal_length=cfg.whiten_temporal_length,
    )


def _clustering_sampling_cfg(cfg: "DeveloperConfig") -> FitSamplingConfig:
    return FitSamplingConfig(
        n_waveforms_fit=cfg.clustering_max_spikes,
        max_waveforms_fit=cfg.clustering_max_spikes,
        more_waveforms_fit=cfg.gmm_max_spikes,
        fit_sampling=cfg.fit_sampling,
        bucket_sampling_power=cfg.gmm_bucket_sampling_power,
        bucket_sampling_max_reweighting=cfg.gmm_bucket_sampling_max_reweighting,
        seed=cfg.seed,
    )


def _default_refinement_sampling_cfg(cfg: "DeveloperConfig") -> FitSamplingConfig:
    return replace(default_clustering_fit_sampling_cfg, seed=cfg.seed)


def _template_fit_sampling_cfg(cfg: "DeveloperConfig") -> FitSamplingConfig:
    return replace(no_resid_peeling_fit_sampling_cfg, seed=cfg.seed)


def _template_cfg(
    cfg: "DeveloperConfig", whiten_cfg: WhiteningConfig
) -> TemplateConfig:
    return TemplateConfig(
        denoising_fit_radius=cfg.fit_radius_um,
        spikes_per_unit=cfg.template_spikes_per_unit,
        reduction=cfg.template_reduction,
        denoising_method=cfg.template_denoising_method,
        svd_method=cfg.template_svd_method,
        whitening=whiten_cfg,
        template_interp_params=_interp_params(cfg.template_interp_kind),
        superres=cfg.template_superres,
        superres_subdivide=False,
        superres_shrinkage=cfg.template_superres_shrinkage,
        superres_smoothness=cfg.template_superres_smoothness,
        superres_interp_params=_interp_params(cfg.matching_interp_kind),
        svd_alignment_iterations=cfg.svd_alignment_iterations,
        svd_alignment_ms=cfg.alignment_ms / 2,
        denoising_fit_sampling_cfg=_template_fit_sampling_cfg(cfg),
    )


def _matching_template_cfg(template_cfg: TemplateConfig) -> TemplateConfig:
    return replace(template_cfg, superres_subdivide=True)


def _clustering_cfg(
    cfg: "DeveloperConfig", sampling_cfg: FitSamplingConfig
) -> ClusteringConfig:
    return ClusteringConfig(
        cluster_strategy=cfg.cluster_strategy,
        sigma_local=cfg.density_bandwidth,
        sigma_regional=cfg.density_regional,
        n_neighbors_search=cfg.n_neighbors_search or cfg.min_cluster_size,
        outlier_radius=cfg.density_regional,
        radius_search=cfg.density_regional,
        min_cluster_size=cfg.min_cluster_size,
        use_hellinger=cfg.use_hellinger,
        component_overlap=cfg.component_overlap,
        hellinger_strong=cfg.hellinger_strong,
        hellinger_weak=cfg.hellinger_weak,
        mop=cfg.dpc_mop,
        sampling_cfg=sampling_cfg,
        random_seed=cfg.seed,
    )


def _refinement_cfg(
    cfg: "DeveloperConfig", sampling_cfg: FitSamplingConfig
) -> RefinementConfig:
    if cfg.gmm_metric == "euc":
        dist_thresh = cfg.gmm_euclidean_threshold
    elif cfg.gmm_metric == "cosine":
        dist_thresh = cfg.gmm_cosine_threshold
    elif cfg.gmm_metric == "normeuc":
        dist_thresh = cfg.gmm_normeuc_threshold
    elif cfg.gmm_metric == "scaled_normeuc":
        dist_thresh = cfg.gmm_scaled_normeuc_threshold
    else:
        panic(cfg.gmm_metric)
    sb = 1.0 + cfg.amplitude_scaling_boundary
    return RefinementConfig(
        refinement_strategy=cfg.refinement_strategy,
        min_count=cfg.min_cluster_size,
        signal_rank=cfg.signal_rank,
        initialize_at_rank_0=cfg.initialize_at_rank_0,
        n_total_iters=cfg.n_later_refinement_iters,
        n_em_iters=cfg.n_em_iters,
        sampling_cfg=sampling_cfg,
        em_converged_atol=cfg.gmm_em_atol,
        val_proportion=cfg.gmm_val_proportion,
        distance_metric=cfg.gmm_metric,
        n_candidates=cfg.gmm_n_candidates,
        n_search=cfg.gmm_n_search,
        merge_distance_threshold=dist_thresh,
        prior_pseudocount=cfg.prior_pseudocount,
        initial_basis_shrinkage=cfg.initial_basis_shrinkage,
        cov_kind=cfg.cov_kind,
        mixture_steps=cfg.later_steps,
        kmeansk=cfg.kmeansk,
        cl_alpha=cfg.gmm_cl_alpha,
        cl_split_only=cfg.gmm_cl_split_only,
        robust_strategy=cfg.robust_strategy,
        kmeanspp_cfg=KmeansppConfig(
            tries=cfg.kmeanspp_tries,
            stop_dist=cfg.kmeanspp_stop_dist,
            patience=cfg.kmeanspp_patience,
            greedy_proposals=cfg.kmeanspp_greedy_proposals,
            neighb_overlap=cfg.kmeanspp_neighb_overlap,
            selection=cfg.kmeanspp_selection,
            stopping=cfg.kmeanspp_stopping,
            alpha=cfg.kmeanspp_alpha,
            min_fraction=cfg.kmeanspp_min_fraction,
        ),
        train_batch_size=cfg.gmm_batch_size,
        eval_batch_size=cfg.gmm_batch_size,
        spike_storage=cfg.gmm_spike_storage,
        huber_quantile=cfg.huber_quantile,
        huber_noise=cfg.huber_noise,
        criterion_clip_level=cfg.gmm_criterion_clip_level,
        demolish_during_selection=cfg.demolish_during_selection,
        em_after_demolish=cfg.em_after_demolish,
        scale_dist_args=(cfg.amplitude_scaling_stddev, 1.0 / sb, sb / 1.0),
        split_kmeanspp_metric=cfg.split_kmeanspp_metric,
        censor_ms=cfg.deduplication_ms,
        glom_violation_ms=cfg.agg_violation_ms,
        glom_jitter_ms=cfg.agg_jitter_ms,
        glom_min_violation_evidence=cfg.agg_min_violation_evidence,
        glom_violation_threshold=cfg.agg_violation_threshold,
    )


def _initial_refinement_cfg(
    cfg: "DeveloperConfig", refinement_cfg: RefinementConfig
) -> RefinementConfig:
    if cfg.initial_rank is None:
        irank = refinement_cfg.signal_rank
    else:
        irank = cfg.initial_rank
    return replace(
        refinement_cfg,
        mixture_steps=cfg.initial_steps,
        signal_rank=irank,
        n_total_iters=cfg.n_refinement_iters,
    )


def _matching_cfg(
    cfg: "DeveloperConfig", whiten_cfg: WhiteningConfig
) -> MatchingConfig:
    return MatchingConfig(
        threshold=cfg.matching_threshold,
        amplitude_scaling_variance=cfg.amplitude_scaling_stddev**2,
        amplitude_scaling_boundary=cfg.amplitude_scaling_boundary,
        up_factor=cfg.temporal_upsamples,
        chunk_length_samples=cfg.chunk_length_samples,
        template_merge_cfg=TemplateMergeConfig(
            merge_distance_threshold=cfg.postprocessing_merge_threshold,
            template_cfg=TemplateConfig(
                denoising_fit_sampling_cfg=_template_fit_sampling_cfg(cfg)
            ),
        ),
        cd_iter=cfg.matching_cd_iter,
        coarse_cd=cfg.matching_coarse_cd,
        channel_selection_radius=cfg.channel_selection_radius,
        template_type=cfg.matching_template_type,
        up_method=cfg.matching_up_method,
        template_min_channel_amplitude=cfg.matching_template_min_amplitude,
        min_template_snr=cfg.min_template_snr,
        min_template_count=cfg.min_template_count,
        whitening=whiten_cfg,
        whiten_features=cfg.whiten_features,
        template_realignment_cfg=TemplateRealignmentConfig(
            trough_factor=cfg.trough_factor,
            realign_strategy=cfg.realign_strategy,
            realign_shift_ms=cfg.alignment_ms,
            template_cfg=TemplateConfig(
                denoising_method="none",
                spikes_per_unit=cfg.template_spikes_per_unit,
                reduction="mean",
                template_interp_params=clampna_interp_params,
                denoising_fit_sampling_cfg=_template_fit_sampling_cfg(cfg),
            ),
        ),
        template_svd_compression_rank=cfg.matching_svd_rank,
        drift_interp_params=_interp_params(cfg.matching_interp_kind),
    )


def _initial_detection_cfg(
    cfg: "DeveloperConfig", whiten_cfg: WhiteningConfig
) -> SubtractionConfig | ThresholdingConfig | MatchingConfig:
    if cfg.detection_type == "subtract":
        subtraction_denoising_cfg = FeaturizationConfig(
            denoise_only=True,
            extract_radius=cfg.subtraction_radius_um,
            do_nn_denoise=cfg.use_nn_in_subtraction,
            do_tpca_denoise=cfg.do_tpca_denoise,
            tpca_denoise_fit=cfg.tpca_denoise_fit,
            tpca_rank=cfg.temporal_pca_rank,
            tpca_fit_radius=cfg.fit_radius_um,
            input_waveforms_name="raw",
            output_waveforms_name="subtracted",
            save_output_waveforms=cfg.save_subtracted_waveforms,
            output_amplitude_vectors=cfg.subtracted_amplitude_vectors,
            nn_denoiser_class_name=cfg.nn_denoiser_class_name,
            nn_denoiser_pretrained_path=cfg.nn_denoiser_pretrained_path,
            nn_denoiser_extra_kwargs=cfg.nn_denoiser_extra_kwargs,
            score_filter_radius_um=cfg.score_filter_radius_um or None,
        )
        return SubtractionConfig(
            peak_sign=cfg.peak_sign,
            detection_proposal=cfg.detection_proposal,
            proposal_filters=cfg.proposal_filters,
            propose_with_score_net=cfg.propose_with_score_net,
            voltage_threshold=cfg.voltage_threshold,
            proposal_threshold=cfg.proposal_threshold,
            score_net_threshold=cfg.score_net_threshold,
            subtraction_threshold=cfg.initial_threshold,
            spatial_dedup_radius_um=cfg.deduplication_radius_um,
            subtract_radius_um=cfg.subtraction_radius_um,
            realignment=cfg.realignment,
            realignment_shift=cfg.realignment_shift,
            dedup_realigned=cfg.dedup_realigned,
            threshold_before_whitening=cfg.threshold_before_whitening,
            subtract_global_dedup=cfg.subtract_global_dedup,
            chunk_length_samples=cfg.chunk_length_samples,
            first_denoiser_thinning=cfg.first_denoiser_thinning,
            first_denoiser_max_waveforms_fit=cfg.nn_denoiser_max_waveforms_fit,
            first_denoiser_noise_snips=cfg.nn_denoiser_noise_waveforms,
            first_denoiser_spatial_dedup_radius=cfg.first_denoiser_spatial_dedup_radius,
            subtraction_denoising_cfg=subtraction_denoising_cfg,
            save_iteration=cfg.save_subtraction_iteration,
            save_residnorm_decrease=cfg.save_residnorm_decrease,
            temporal_dedup_radius_samples=cfg.temporal_dedup_radius_samples,
            positive_temporal_dedup_radius_samples=cfg.positive_temporal_dedup_radius_samples,
            denoise_before_localization=cfg.denoise_before_localization,
            denoise_before_amplitudes=cfg.denoise_before_amplitudes,
            whiten=cfg.whiten_in_subtraction,
            whiten_cfg=whiten_cfg,
        )
    if cfg.detection_type == "threshold":
        return ThresholdingConfig(
            peak_sign=cfg.peak_sign,
            voltage_threshold=cfg.voltage_threshold,
            spatial_dedup_radius_um=cfg.deduplication_radius_um,
            chunk_length_samples=cfg.chunk_length_samples,
            temporal_dedup_radius_samples=cfg.temporal_dedup_radius_samples,
        )
    if cfg.detection_type == "match":
        assert cfg.precomputed_templates_npz is not None
        return MatchingConfig(
            threshold=cfg.matching_threshold,
            amplitude_scaling_variance=cfg.amplitude_scaling_stddev**2,
            amplitude_scaling_boundary=cfg.amplitude_scaling_boundary,
            up_factor=cfg.temporal_upsamples,
            chunk_length_samples=cfg.chunk_length_samples,
            precomputed_templates_npz=cfg.precomputed_templates_npz,
            channel_selection_radius=cfg.channel_selection_radius,
            template_type=cfg.matching_template_type,
            up_method=cfg.matching_up_method,
            template_min_channel_amplitude=cfg.matching_template_min_amplitude,
            template_svd_compression_rank=cfg.matching_svd_rank,
            whitening=WhiteningConfig(),  # we don't know how to whiten yet
        )
    raise ValueError(f"Unknown detection_type {cfg.detection_type}.")


def _agglomerate_cfg(
    cfg: "DeveloperConfig",
    waveform_cfg: WaveformConfig,
    whiten_cfg: WhiteningConfig,
    template_cfg: TemplateConfig,
) -> RefinementConfig:
    agg_whiten_cfg = replace(whiten_cfg, strategy=cfg.agg_template_whiten_strategy)
    return RefinementConfig(
        refinement_strategy="agglomerate",
        sampling_cfg=_default_refinement_sampling_cfg(cfg),
        template_merge_cfg=TemplateMergeConfig(
            linkage=cfg.agg_template_linkage,
            merge_distance_threshold=cfg.agg_max_template_distance,
            waveform_cfg=waveform_cfg,
            whitening=agg_whiten_cfg,
            template_cfg=replace(template_cfg, whitening=agg_whiten_cfg),
        ),
        glom_force_merge_template_distance=cfg.agg_force_merge_template_distance,
        censor_ms=cfg.deduplication_ms,
        glom_violation_ms=cfg.agg_violation_ms,
        glom_jitter_ms=cfg.agg_jitter_ms,
        glom_min_violation_evidence=cfg.agg_min_violation_evidence,
        glom_violation_threshold=cfg.agg_violation_threshold,
        glom_veto_threshold=cfg.agg_veto_threshold,
    )


def _final_refinement_cfgs(
    cfg: "DeveloperConfig", agg_cfg: RefinementConfig, clean_cfg: RefinementConfig
) -> tuple[RefinementConfig, ...]:
    if cfg.postprocessing == "agglomerate_and_clean":
        return (agg_cfg, clean_cfg)
    if cfg.postprocessing == "agglomerate":
        return (agg_cfg,)
    if cfg.postprocessing == "clean":
        return (clean_cfg,)
    panic(cfg.postprocessing)


def _post_refinement_cfgs(
    cfg: "DeveloperConfig",
    pre_refinement_cfg: RefinementConfig | None,
    initial_detection_cfg: SubtractionConfig | ThresholdingConfig | MatchingConfig,
) -> tuple[RefinementConfig, ...]:
    post_refinement_cfgs: list[RefinementConfig] = []
    if cfg.post_refinement_merge:
        assert pre_refinement_cfg is not None
        post_refinement_cfgs.append(pre_refinement_cfg)
    cc_flag_active = (
        cfg.max_cc_flag_rate < 1.0 or cfg.cc_flag_excess_rate is not None
    ) and isinstance(initial_detection_cfg, SubtractionConfig)
    if (
        cfg.gmm_isolation_threshold
        or cfg.collision_cleaning_error_threshold
        or cc_flag_active
    ):
        filter_cfg = RefinementConfig(
            refinement_strategy="filter",
            sampling_cfg=_default_refinement_sampling_cfg(cfg),
            gmm_isolation_threshold=cfg.gmm_isolation_threshold,
            collision_cleaning_error_threshold=cfg.collision_cleaning_error_threshold,
        )
        if cc_flag_active:
            assert isinstance(initial_detection_cfg, SubtractionConfig)
            temporal_dedup_radius = initial_detection_cfg.temporal_dedup_radius_samples
            filter_cfg = replace(
                filter_cfg,
                max_cc_flag_rate=cfg.max_cc_flag_rate,
                cc_flag_entropy_cutoff=cfg.cc_flag_entropy_cutoff,
                cc_flag_excess_rate=cfg.cc_flag_excess_rate,
                cc_flag_chance_jitter_samples=cfg.cc_flag_chance_jitter_samples,
                cc_flag_chance_draws=cfg.cc_flag_chance_draws,
                cc_flag_temporal_radius_samples=cfg.cc_flag_temporal_radius_samples
                or temporal_dedup_radius,
                cc_flag_dedup_temporal_radius_samples=temporal_dedup_radius,
                cc_flag_spatial_dedup_radius_um=initial_detection_cfg.spatial_dedup_radius_um,
                cc_flag_radius_um=initial_detection_cfg.subtract_radius_um,
            )
        post_refinement_cfgs.append(filter_cfg)
    return tuple(post_refinement_cfgs)


def _featurization_cfg(cfg: "DeveloperConfig") -> FeaturizationConfig:
    tpca_waveform_cfg = WaveformConfig(
        ms_before=cfg.feature_ms_before, ms_after=cfg.feature_ms_after
    )
    return FeaturizationConfig(
        tpca_rank=cfg.temporal_pca_rank,
        extract_radius=cfg.featurization_radius_um,
        input_tpca_waveform_cfg=tpca_waveform_cfg,
        localization_radius=cfg.localization_radius_um,
        tpca_fit_radius=cfg.fit_radius_um,
        tpca_max_waveforms=cfg.n_waveforms_fit,
        save_input_waveforms=cfg.save_collisioncleaned_waveforms,
        tpca_from_templates=cfg.tpca_from_templates,
        singlechan_denoised_amplitudes_and_localizations=cfg.singlechan_denoised_amplitudes_and_localizations,
        do_enforce_decrease=cfg.do_enforce_decrease,
        save_amplitude_vectors=cfg.save_amplitude_vectors,
        localization_model=cfg.localization_model,
    )


def _peeler_sampling_cfg(cfg: "DeveloperConfig") -> FitSamplingConfig:
    # TODO: dredge_only is a bad name for this.
    if cfg.dredge_only and not cfg.whiten_in_subtraction:
        n_residual_snips = 0
    else:
        n_residual_snips = cfg.n_residual_snips
    if cfg.gmm_pool_spikes is None:
        pool_spikes = cfg.gmm_max_spikes
    else:
        assert cfg.gmm_pool_spikes >= cfg.gmm_max_spikes
        pool_spikes = cfg.gmm_pool_spikes
    return FitSamplingConfig(
        n_waveforms_fit=cfg.n_waveforms_fit,
        max_waveforms_fit=cfg.max_waveforms_fit,
        more_waveforms_fit=pool_spikes,
        fit_sampling=cfg.fit_sampling,
        n_residual_snips=n_residual_snips,
        seed=cfg.seed,
    )


def _computation_cfg(cfg: "DeveloperConfig") -> ComputationConfig:
    return ComputationConfig(
        n_jobs_cpu=cfg.n_jobs_cpu,
        n_jobs_gpu=cfg.n_jobs_gpu,
        n_jobs_small=cfg.n_jobs_small,
        n_jobs_small_gpu=cfg.n_jobs_small_gpu,
        device=cfg.device,
        executor=cfg.executor,
        tmpdir_parent=cfg.tmpdir_parent,
        low_memory=cfg.low_memory,
    )


def _motion_computation_cfg(cfg: "DeveloperConfig") -> ComputationConfig:
    return replace(_computation_cfg(cfg), n_jobs_gpu=cfg.motion_n_jobs_gpu)


def _motion_estimation_cfg(cfg: "DeveloperConfig") -> MotionEstimationConfig:
    motion_kw = {
        k.name: getattr(cfg, k.name)
        for k in fields(MotionEstimationConfig)
        if hasattr(cfg, k.name)
    }
    motion_threshold_cfg = ThresholdingConfig(
        voltage_threshold=cfg.motion_voltage_threshold,
        chunk_length_samples=cfg.chunk_length_samples,
        peak_sign=cfg.peak_sign,
        shave_score=cfg.shave_score,
    )
    return MotionEstimationConfig(
        **motion_kw,
        tpca_rank=cfg.temporal_pca_rank,
        threshold_cfg=motion_threshold_cfg,
    )


def _clustering_features_cfg(cfg: "DeveloperConfig") -> ClusteringFeaturesConfig:
    interp_params = InterpolationParams(
        method=cfg.interp_method,
        kernel=cfg.interp_kernel,
        extrap_method=cfg.extrap_method,
        extrap_kernel=cfg.extrap_kernel,
        kriging_poly_degree=cfg.kriging_poly_degree,
        sigma=cfg.interp_sigma,
        rq_alpha=cfg.rq_alpha,
        smoothing_lambda=cfg.smoothing_lambda,
        polyharmonic_order=cfg.polyharmonic_order,
    ).normalize()
    return ClusteringFeaturesConfig(
        use_amplitude=cfg.initial_amp_feat,
        use_signed_amplitude=cfg.initial_signed_amp_feat,
        n_main_channel_pcs=cfg.initial_pc_feats
        * int(cfg.initial_pc_kind in ("single", "mixed")),
        n_multi_channel_pcs=cfg.initial_pc_feats
        * int(cfg.initial_pc_kind in ("multi", "mixed")),
        pc_transform=cfg.initial_pc_transform,
        pc_scale=cfg.initial_pc_scale,
        pc_pre_transform_scale=cfg.initial_pc_pre_scale,
        motion_aware=cfg.motion_aware_clustering,
        interp_params=interp_params,
        feature_rank=cfg.temporal_pca_rank,
        amplitude_kind=cfg.clustering_amplitude_kind,
    )


def _pre_refinement_cfg(cfg: "DeveloperConfig") -> RefinementConfig | None:
    if not cfg.pre_refinement_merge:
        return None
    return RefinementConfig(
        refinement_strategy="pcmerge",
        sampling_cfg=_default_refinement_sampling_cfg(cfg),
        pc_merge_metric=cfg.pre_refinement_merge_metric,
        pc_merge_threshold=cfg.pre_refinement_merge_threshold,
        pc_merge_rank=cfg.initial_pc_feats,
    )


def _clean_cfg(cfg: "DeveloperConfig") -> RefinementConfig:
    return RefinementConfig(
        refinement_strategy="clean",
        sampling_cfg=_default_refinement_sampling_cfg(cfg),
        template_merge_cfg=None,
        dedup_ms=cfg.deduplication_ms,
    )
