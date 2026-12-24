from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field

from .util.internal_config import (
    DetectionProposal,
    InterpKernel,
    InterpMethod,
    KmeansppSelection,
    KmeansppStopping,
    MixtureStep,
    MotionBatchingMode,
    NoiseCovKind,
    PreprocessingStrategy,
    RealignStrategy,
    SpikeStorage,
    SplitKmeansppMetric,
    SubtractionRealignment,
    TemplateSVDMethod,
    TPCADenoiserFitStage,
    WhiteningEstimator,
    WhiteningStrategy,
    default_pretrained_path,  # noqa
)
from .util.py_util import cfg_dataclass


@cfg_dataclass
class DARTsortUserConfig:
    """User-facing configuration options

    To change dartsort's behavior, set parameters here and pass the object
    to the `dartsort()` function.
    """

    # -- high level behavior

    do_motion_estimation: bool = True
    """Set this to false if your data is super stable or already motion-corrected."""

    already_preprocessed: Literal["yes", "no", "assume_yes_if_float"] = (
        "assume_yes_if_float"
    )
    """Is your data already preprocessed?

    If so, the preprocessing flag below is ignored. By default, the recording is
    assumed to be preprocessed already (including standardization) if its data
    type is any floating point type.

    dartsort will warn you if the data looks weird according to some simple checks
    (see check_recording in data_util and warn_about_preprocessing in
    preprocess_util).
    """

    preprocessing: PreprocessingStrategy = "ibllikecmr"
    """If other than `'none'`, and following the already_preprocessed flag above,
    dartsort will apply some preprocessing to the recording. Be aware that
    dartsort expects its input to be standardized on each channel in addition to
    the usual highpass filtering, but that whitening is handled internally. See
    util/preprocess_util.py if you're curious about the details of the methods.

    Options: `'ibllikecmr', 'ibllike', 'standardize', 'none'`
    """

    preprocessing_dtype: Literal["float16", "float32"] = "float32"
    """If you have a lot of data and you're using a workflow where it is important
    to save a preprocessed copy of the recording, float16 is a good option. Only
    relevant if `preprocessing != 'none'`. If the recording isn't getting saved,
    stick to float32."""

    subsampling_spikes_per_channel: int | None = 5000
    """Detection steps before the final matching round will run until at least
    this many spikes are found or the whole recording is covered, to make sure
    that there is enough data for clustering. See also subsampling_presence.
    Set to None to disable subsampling."""

    subsampling_presence: Annotated[float, Field(gt=0.0, le=1.0)] = 0.025
    """Early detection steps which have already found `subsampling_spikes`
    spikes are only allowed to end early if they additionally either cover
    `subsampling_presence` fraction of the recording or if they cover
    `subsampling_max_seconds`, whichever is smaller, in order to make sure
    that there's some coverage of conditions for template estimation."""

    subsampling_max_seconds: Annotated[float, Field(gt=0.0)] = float("inf")
    """See subsampling_presence's documentation."""

    matching_iterations: int = 1
    """By default, 1 template matching step is carried out using templates
    estimated from the initial detection round."""

    dredge_only: bool = False
    """Whether to stop after initial localization and motion tracking."""

    seed: int = 0
    """Seeds any subsampled peeling steps and some other places too"""

    # -- computer options
    n_jobs_cpu: int = 0
    """Number of parallel workers to use when running on CPU. 0 means
    everything runs on the main thread; negative means `#cpu - (val+1)`
    so that -1 is all cores, -2 is all less 1, etc."""

    n_jobs_gpu: int = 0
    """Number of parallel workers to use when running on GPU."""

    motion_n_jobs_gpu: Annotated[int, Field(ge=0)] = 2
    """Like n_jobs_gpu, but for the motion tracking spike detection (cheaper jobs, so default to 2)."""

    n_jobs_small: int = -2
    """Max workers to use for small jobs."""

    n_jobs_small_gpu: int = 4
    """Max workers to use for small jobs running on GPU."""

    device: str | None = None
    """The name of the PyTorch device to use. For example, 'cpu'
    or 'cuda' or 'cuda:1'. If unset, uses n_jobs_gpu of your CUDA
    GPUs if you have multiple, or else just the one, or your CPU."""

    executor: str = "threading_unless_multigpu"
    """Choose: 'threading_unless_multigpu', 'ThreadPoolExecutor', 'ProcessPoolExecutor', or some others."""

    chunk_length_samples: int = 30_000
    """Batch size for data processing."""

    # -- storage behavior
    work_in_tmpdir: bool = False
    """If True, dartsort will store all temporary data in a scratch directory in tmpdir_parent or TMPDIR."""

    copy_recording_to_tmpdir: Literal["yes", "no", "if_preprocessing"] = (
        "if_preprocessing"
    )
    """Save a copy of the preprocessed recording to a tmpdir?"""

    workdir_copier: Literal["shutil", "rsync"] = "shutil"
    """'shutil' or 'rsync'"""

    workdir_follow_symlinks: bool = False
    tmpdir_parent: str | None = None
    """Control where tmpdirs are created."""
    low_memory: bool = False
    """Best effort at not using tons of RAM. If you notice memory problems, please get in
    touch! Note that process pools may be used in some places here, so if you're running
    dartsort in a script with low_memory=True you'll need to wrap it in an
    `if __name__ == '__main__'` block."""
    save_intermediates: bool = False
    """Store all spike features from intermediate steps (for debugging)"""

    save_final_features: bool = True
    """Store the spike features from the final step (instead of just basic spike train outputs)."""

    # -- waveform snippet length parameters
    ms_before: Annotated[float, Field(gt=0)] = 1.4
    """Length of time (ms) before trough (or peak) in waveform snippets.
    Default value corresponds to 42 samples at 30kHz."""

    ms_after: Annotated[float, Field(gt=0)] = 2.6 + 0.1 / 3
    """Length of time (ms) after trough (or peak) in waveform snippets.
    Default value corresponds to 79 samples at 30kHz."""

    alignment_ms: Annotated[float, Field(gt=0)] = 1.5
    """Largest time shift allowed when re-aligning events."""

    deduplication_ms: Annotated[float, Field(gt=0)] = 0.25
    """As a final postprocessing step, only the higher-scoring of any spikes within
    this time radius of each other are kept.
    If this is negative, it does nothing. If it's 0, exact duplicates are dropped.
    """

    # -- thresholds
    peak_sign: Literal["neg", "both", "pos"] = "both"
    """Allow only troughs or events of both signs when detecting threshold
    crossings during initialization. Or positive only, if that's your thing."""

    voltage_threshold: Annotated[float, Field(gt=0)] = 3.0
    """Threshold in standardized (SNR) voltage units for initial detection;
    peaks or troughs larger than this value will be grabbed."""

    matching_threshold: Annotated[float, Field(gt=0)] = 6.0
    """Template matching threshold. If subtracting a template leads
    to at least this great of a decrease in the norm of the residual,
    that match will be used. This is in the same units as the corresponding
    threshold in Kilosort and other sorters, and it represents reduction in
    Euclidean norm of standardized data due to matching a new event."""

    initial_threshold: Annotated[float, Field(gt=0)] = 9.0
    """Initial detection's neural net matching threshold. Same as
    matching_threshold, except that a neural net is trying to guess
    the true waveforms here, rather than using cluster templates."""

    motion_voltage_threshold: Annotated[float, Field(gt=0)] = 4.0
    """If subsampling, a quick thresholding will be run at this voltage
    threshold to grab spikes for motion estimation purposes."""

    # -- featurization length, radius, rank parameters
    temporal_pca_rank: Annotated[int, Field(gt=0)] = 8
    """Rank of temporal PCAs used in denoising and featurization."""

    feature_ms_before: Annotated[float, Field(gt=0)] = 0.75
    """As ms_before, but used only when computing PCA features in clustering."""

    feature_ms_after: Annotated[float, Field(gt=0)] = 1.25
    """As ms_after, but used only when computing PCA features in clustering."""

    subtraction_radius_um: Annotated[float, Field(gt=0)] = 200.0
    """Radius of neighborhoods around spike events extracted
    when denoising and subtracting NN-denoised events."""

    deduplication_radius_um: Annotated[float, Field(gt=0)] = 50.0
    """During initial detection, if two spike events occur at the
    same time within this radius, then the smaller of the two is
    ignored. But also all of the secondary channels of the big one,
    which is important."""

    featurization_radius_um: Annotated[float, Field(gt=0)] = 150.0
    """Radius around detection channel or template peak channel used
    to extract spike features for clustering."""

    fit_radius_um: Annotated[float, Field(gt=0)] = 75.0
    """Extraction radius when fitting features like PCA; smaller than other radii to include less noise."""

    localization_radius_um: Annotated[float, Field(gt=0)] = 100.0
    """Radius around main channel used when localizing spikes."""

    # -- subtraction neural net
    nn_denoiser_class_name: Literal["SingleChannelWaveformDenoiser", "Decollider"] = (
        "Decollider"
    )
    """Which neural net to use in initial detection? Set to Decollider (and set the pretrained
    path to None to train a  brand-new unsupervised denoiser."""

    nn_denoiser_pretrained_path: str | None = None
    """Path to a pytorch saved model (.pt file as dumped by torch.save()). If this is None, a new model will be fit."""

    # -- matching parameters
    amplitude_scaling_stddev: Annotated[float, Field(ge=0)] = 0.01
    """Standard deviation of amplitude scaling regularization prior in template matching."""

    amplitude_scaling_boundary: Annotated[float, Field(ge=0)] = 1.0 / 3.0
    """Boundaries on the amount of scaling allowed."""

    temporal_upsamples: Annotated[int, Field(ge=1)] = 4
    """Upsampling of templates during matching to allow for temporal aliasing of waveforms."""

    # -- final postprocessing
    postprocessing: Literal["agglomerate_and_clean", "agglomerate", "clean"] = (
        "agglomerate_and_clean"
    )
    """Which steps run after the last matching iteration. Agglomeration merges
    oversplit units; cleaning deduplicates and orders units by depth."""

    # -- motion estimation parameters
    rigid: bool = False
    """Use rigid registration and ignore the window parameters."""
    probe_boundary_padding_um: float = 100.0
    spatial_bin_length_um: Annotated[float, Field(gt=0)] = 1.0
    temporal_bin_length_s: Annotated[float, Field(gt=0)] = 1.0
    smoothing_um: Annotated[float, Field(gt=0)] | None = 3.0
    smoothing_s: Annotated[float, Field(gt=0)] | None = None
    window_step_um: Annotated[float, Field(gt=0)] = 400.0
    window_scale_um: Annotated[float, Field(gt=0)] = 600.0
    window_margin_um: Annotated[float, Field(gt=0)] | None = None
    max_dt_s: Annotated[float, Field(gt=0)] = 500.0
    max_disp_um: Annotated[float, Field(gt=0)] | None = None
    correlation_threshold: Annotated[float, Field(gt=0, lt=1)] = 0.1
    min_amplitude: float | None = None
    speed_limit_um_per_s: float = 500.0
    """Motion bins exceeding this speed will be replaced by interpolation."""
    max_dist_from_median_um: float = 250.0
    """Motion bins farther than this from the local median will be replaced by interpolation."""
    median_neighborhood_bins: int = 51
    motion_batching_mode: MotionBatchingMode = "full"
    """'full', 'coarse_guided_online', 'online'.

    If you have very long recordings (hundreds-thousands of hours), "coarse_guided_online" is
    recommended: "full" cannot run at that scale, coarse-guided is a good happy medium.
    """
    motion_chunk_len_s: Annotated[float, Field(gt=0)] = 3000.0
    """Chunk length in seconds for online motion tracking"""
    motion_coarse_bin_s: Annotated[float, Field(gt=0)] = 600.0
    """Coarse bin length for 'coarse_guided_online'"""
    motion_coarse_max_dt_s: Annotated[float, Field(gt=0)] | None = None
    """max_dt_s of the coarse solve -- infinite (None) by default"""
    motion_fine_max_disp_um: Annotated[float, Field(gt=0)] | None = None
    """Fine timescale search range in coarse_guided_online motion. This is how much
    wiggle is modeled after correcting for the coarse (long timescale) motion."""

    # -- pipeline control parameters for specific use cases
    fit_motion_models_only: bool = False
    fit_matching_models_only: bool = False
    save_full_final_residual: bool = False


@cfg_dataclass
class DeveloperConfig(DARTsortUserConfig):
    """Additional parameters for experiments. This API will never be stable."""

    # high level behavior
    initial_steps: Sequence[MixtureStep] = ("split", "demolish", "split", "demolish")
    later_steps: Sequence[MixtureStep] = ("split", "merge", "demolish")
    detection_type: Literal["subtract", "match", "threshold"] = "subtract"
    cluster_strategy: str = "none"
    refinement_strategy: str = "tmm"
    recluster_after_matching: bool = False

    # general peeling
    n_waveforms_fit: int = 40_000
    max_waveforms_fit: int = 50_000
    fit_sampling: Literal["random", "amp_reweighted"] = "amp_reweighted"
    n_residual_snips: int = 2 * 4096

    # initial detection
    nn_denoiser_max_waveforms_fit: int = 512_000
    nn_denoiser_noise_waveforms: int = 100 * 256
    nn_denoiser_extra_kwargs: dict | None = None
    score_filter_radius_um: float = 0.0
    detection_proposal: DetectionProposal = "tpca"
    proposal_filters: int = 1
    propose_with_score_net: bool = False
    proposal_threshold: float = 7.0
    score_net_threshold: float = 5.0
    do_tpca_denoise: bool = True
    tpca_denoise_fit: TPCADenoiserFitStage = "peeling"
    first_denoiser_thinning: float = 0.0
    first_denoiser_spatial_dedup_radius: float = 100.0
    realignment: SubtractionRealignment = "denoiser"
    realignment_shift: int = 5
    dedup_realigned: bool = False
    use_nn_in_subtraction: bool = True
    whiten_in_subtraction: bool = True
    threshold_before_whitening: float = 10.0
    denoise_before_localization: bool = False
    denoise_before_amplitudes: bool = False
    singlechan_denoised_amplitudes_and_localizations: bool = False
    save_amplitude_vectors: bool = False
    localization_model: Literal["pointsource", "dipole"] = "pointsource"
    do_enforce_decrease: Literal["yes", "no", "loc_only"] = "loc_only"
    clustering_amplitude_kind: Literal["peak", "ptp", "rms"] = "ptp"
    shave_score: float = 10.0
    temporal_dedup_radius_samples: int = 7
    subtract_global_dedup: bool = True
    positive_temporal_dedup_radius_samples: int = 41

    # matching
    matching_template_type: Literal["individual_compressed_upsampled", "drifty"] = (
        "drifty"
    )
    matching_up_method: Literal["interpolation", "keys3", "keys4", "direct"] = "keys4"
    matching_cd_iter: int = 0
    matching_coarse_cd: bool = True
    postprocessing_merge_threshold: float = 0.05
    template_spikes_per_unit: int = 1024
    template_reduction: Literal["mean", "median", "huber"] = "huber"
    template_superres: bool = True
    template_superres_shrinkage: float = 1e-6
    template_superres_smoothness: float = 1.0
    template_denoising_method: Literal["none", "exp_weighted", "svd"] = "svd"
    min_template_snr: float = 0.0
    min_template_count: int = 10
    template_interp_kind: Literal["tps", "clampna"] = "tps"
    matching_interp_kind: Literal["tps", "clampna"] = "tps"
    matching_svd_rank: int = 5
    channel_selection_radius: float | None = None
    template_svd_method: TemplateSVDMethod = "raw_template"
    matching_template_min_amplitude: float = 1.0
    realign_strategy: RealignStrategy = "snr_weighted_trough_factor"
    trough_factor: float = 3.0
    whiten_strategy: WhiteningStrategy = "prewhiten_postapply"
    whiten_estimator: WhiteningEstimator = "localzca"
    whiten_temporal_length: int | None = 3
    whiten_features: bool = False
    svd_alignment_iterations: int = 0

    # interpolation for features
    interp_method: InterpMethod = "kriging"
    interp_kernel: InterpKernel = "thinplate"
    extrap_method: InterpMethod | None = None
    extrap_kernel: InterpKernel | None = None
    kriging_poly_degree: int = 1
    interp_sigma: float = 10.0
    rq_alpha: float = 0.5
    smoothing_lambda: float = 0.0
    polyharmonic_order: int = 2

    # initial clustering
    initial_amp_feat: bool = False
    initial_signed_amp_feat: bool = True
    initial_pc_feats: int = 5
    initial_pc_transform: Literal["log", "sqrt", "none"] = "none"
    initial_pc_scale: float = 2.0
    initial_pc_pre_scale: float = 0.5
    initial_pc_kind: Literal["single", "multi", "mixed"] = "single"
    motion_aware_clustering: bool = True
    clustering_max_spikes: Annotated[int, Field(gt=0)] = 1024 * 1000
    pre_refinement_merge: bool = True
    post_refinement_merge: bool = False
    pre_refinement_merge_metric: str = "normeuc"
    pre_refinement_merge_threshold: float = 0.1
    use_hellinger: bool = True
    density_bandwidth: Annotated[float, Field(gt=0)] = 5.0
    density_regional: Annotated[float, Field(gt=0)] = 25.0
    component_overlap: float = 0.95
    hellinger_strong: float = 0.0
    hellinger_weak: float = 0.0
    dpc_mop: bool = True
    n_neighbors_search: int | None = 50
    kmeanspp_stop_dist: float = 4.5
    kmeanspp_tries: int = 5
    kmeanspp_patience: int = 21
    kmeanspp_greedy_proposals: int = 1
    kmeanspp_neighb_overlap: float | None = None
    kmeanspp_selection: KmeansppSelection = "marginal"
    kmeanspp_stopping: KmeansppStopping = "dpmeanspp"
    kmeanspp_alpha: Annotated[float, Field(gt=0)] = 2.0
    kmeanspp_min_fraction: Annotated[float, Field(gt=0)] | None = None

    # filters
    gmm_isolation_threshold: float | None = None
    collision_cleaning_error_threshold: float | None = None
    max_cc_flag_rate: float = 1.0
    cc_flag_entropy_cutoff: float = 2.0
    cc_flag_excess_rate: float | None = 0.3
    cc_flag_chance_jitter_samples: int = 150
    cc_flag_chance_draws: int = 2
    cc_flag_temporal_radius_samples: int | None = None

    # gaussian mixture high level
    initial_rank: int | None = None
    initialize_at_rank_0: bool = True
    signal_rank: Annotated[int, Field(ge=0)] = 3
    gmm_max_spikes: Annotated[int, Field(gt=0)] = 2_048_000
    gmm_pool_spikes: Annotated[int, Field(gt=0)] | None = None
    gmm_bucket_sampling_power: Annotated[float, Field(ge=0)] = 0.0
    gmm_bucket_sampling_max_reweighting: Annotated[float, Field(ge=1)] = 10.0
    kmeansk: int = 4
    split_kmeanspp_metric: SplitKmeansppMetric = "euc"
    min_cluster_size: int = 5

    # gausian mixture low level
    n_refinement_iters: int = 1
    n_later_refinement_iters: int = 1
    n_em_iters: int = 250
    gmm_cl_alpha: float = 0.05
    gmm_cl_split_only: bool = True
    gmm_em_atol: float = 5e-3
    gmm_metric: Literal["euc", "cosine", "normeuc", "scaled_normeuc"] = "scaled_normeuc"
    gmm_n_candidates: int = 5
    gmm_n_search: int | None = 3
    gmm_val_proportion: Annotated[float, Field(gt=0)] = 0.5
    gmm_batch_size: int = 4096
    gmm_spike_storage: SpikeStorage = "cpu"
    initial_basis_shrinkage: float = 1.0
    prior_pseudocount: float = 0.0
    cov_kind: NoiseCovKind = "kronecker"
    gmm_euclidean_threshold: float = 3.0
    gmm_cosine_threshold: float = 0.8
    gmm_normeuc_threshold: float = 1.0
    gmm_scaled_normeuc_threshold: float = 1.5
    robust_strategy: Literal["none", "huber"] = "none"
    huber_quantile: float = 0.9
    huber_noise: bool = True
    gmm_criterion_clip_level: Annotated[float, Field(gt=0)] | None = 1.0
    demolish_during_selection: bool = False
    em_after_demolish: bool = True
    tpca_from_templates: bool = True

    # agglomeration
    agg_max_template_distance: float = 0.6
    agg_force_merge_template_distance: float = 0.3
    agg_violation_ms: float = 1.0
    agg_jitter_ms: float = 20.0
    agg_min_violation_evidence: float = 10.0
    agg_violation_threshold: float | None = 0.3
    agg_veto_threshold: float | None = None
    agg_template_linkage: Literal["single", "complete"] = "complete"
    agg_template_whiten_strategy: WhiteningStrategy = "none"

    # store extra intermediates@
    save_subtracted_waveforms: bool = False
    subtracted_amplitude_vectors: Literal["none", "ptp", "peak"] = "none"
    save_subtraction_iteration: bool = False
    save_residnorm_decrease: bool = False
    save_collisioncleaned_waveforms: bool = False
    always_save_detailed_features: bool = False
    precomputed_templates_npz: str | None = None
    save_everything_on_error: bool = False
    save_fit_data: bool = False
    link_from: str | None = None
    link_step: Literal[
        "denoising", "detection", "refined0", "matching1_models", "matching1"
    ] = "refined0"
