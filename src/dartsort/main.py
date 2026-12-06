"""High-level spike sorting toolbox functions."""

import traceback
from collections.abc import Sequence
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from dredge.motion_util import MotionEstimate
from numpy import ndarray
from spikeinterface.core import BaseRecording, Motion
from torch import Tensor

from .clustering import SimpleMatrixFeatures, StableWaveformFeatures, get_clusterer
from .config import DARTsortUserConfig, DeveloperConfig
from .peel import (
    GrabAndFeaturize,
    ObjectiveUpdateTemplateMatchingPeeler,
    SubtractionPeeler,
    Threshold,
)
from .templates import TemplateData, estimate_template_library
from .transform import WaveformPipeline
from .util.data_util import (
    DARTsortSorting,
    check_recording,
    pack_peeling_hdf5_to_npz,
    with_labels_in_memmap,
)
from .util.internal_config import (
    ClusteringConfig,
    ClusteringFeaturesConfig,
    ComputationConfig,
    DARTsortInternalConfig,
    FeaturizationConfig,
    FitSamplingConfig,
    MatchingConfig,
    RefinementConfig,
    SubtractionConfig,
    ThresholdingConfig,
    WaveformConfig,
    default_clustering_cfg,
    default_clustering_features_cfg,
    default_dartsort_cfg,
    default_featurization_cfg,
    default_matching_cfg,
    default_peeling_fit_sampling_cfg,
    default_subtraction_cfg,
    default_template_cfg,
    default_thresholding_cfg,
    default_waveform_cfg,
    no_resid_peeling_fit_sampling_cfg,
    to_internal_config,
)
from .util.job_util import ensure_computation_config
from .util.logging_util import get_logger
from .util.main_util import (
    DARTsortResult,
    _matching_step_cfgs,
    ds_all_to_workdir,
    ds_check_motion,
    ds_dump_config,
    ds_fast_forward,
    ds_handle_delete_intermediate_features,
    ds_handle_link_from,
    ds_load,
    ds_save_features,
    ds_save_intermediate_labels,
    ds_save_models,
    ds_save_motion,
    ds_save_timing,
    ds_will_copy_recording,
    motion_needs_peaks,
)
from .util.motion import MotionInfo, get_motion_info
from .util.noise_util import Whitener
from .util.peel_util import run_peeler
from .util.preprocess_util import preprocess
from .util.py_util import dartcopytree, ensure_path, panic, timer
from .util.torch_util import cleanup_and_log_gpu_usage

logger = get_logger(__name__)
tag = f"{__package__} {version(cast(str, __package__))}    >>-===-- ((@))"


def dartsort(
    recording: BaseRecording,
    output_dir: str | Path,
    cfg: (
        DARTsortUserConfig | str | Path | DeveloperConfig | DARTsortInternalConfig
    ) = default_dartsort_cfg,
    motion: MotionInfo | None = None,
    si_motion: Motion | None = None,
    dredge_motion_est: MotionEstimate | None = None,
    overwrite=False,
) -> DARTsortResult:
    """This function runs a spike sorter called *dartsort*.

    Parameters
    ---------
    recording : BaseRecording
        A SpikeInterface `BaseRecording`
    output_dir : str or Path
        Folder where outputs are stored. See the `work_in_tmpdir` and `tmpdir_parent`
        configuration options to store intermediate data in a scratch folder and
        then only save the final outputs here.
    cfg : DARTsortUserConfig or DARTsortInternalConfig or str or Path
        Your settings. Either create a `DARTsortUserConfig` directly in code, or
        you can pass a string or Path pointing to a .toml file here.
    si_motion : spikeinterface.core.Motion, optional
        Allows users to pass their own external motion estimate. If this is given,
        the do_motion_estimation configuration flag is ignored and this object is
        used.
    dredge_motion_est : dredge.MotionEstimate, optional
        As in `si_motion`.
    overwrite : bool
        Ignore and overwrite stored results, if any. Otherwise, dartsort will
        try to resume from the last step that ran, or if it had finished then
        it will do nothing.

    Returns
    -------
    results : DARTsortResult
        Dictionary of sorting results, with keys:

          - "sorting": `DARTsortSorting`
          - "motion": MotionInfo
    """
    output_dir = ensure_path(output_dir, mkdir=True)
    logger.info(tag)
    cfg = to_internal_config(cfg)

    # check if totally done (to avoid doing preprocessing)
    # if not done, the sorter will still try to resume where it left off later
    ds_res = ds_load(output_dir, low_memory=cfg.computation_cfg.low_memory)
    if ds_res is not None:
        return ds_res

    # convert cfg to internal format and store it for posterity
    ds_dump_config(cfg, output_dir)

    # in benchmarking, it can be useful to resume from initial detection
    # and/or clustering results stored in elsewhere to avoid rerunning
    ds_handle_link_from(cfg, output_dir)

    # preprocess
    # saves provenance info (lightweight) about the preprocessing, including
    # noise levels in standardization etc to a json file
    recording = preprocess(
        recording,
        output_dir=output_dir,
        strategy=cfg.preprocessing,
        already_preprocessed=cfg.already_preprocessed,
        dtype=cfg.preprocessing_dtype,
    )

    # determine if recording will be saved to a tmpdir and warn the user
    # if they're going to hit a slow case
    copy_rec_flag = ds_will_copy_recording(cfg, recording)
    check_recording(recording, copy_flag=copy_rec_flag)

    needs_dir = copy_rec_flag or cfg.work_in_tmpdir
    with (
        TemporaryDirectory(prefix="dartsort", dir=cfg.maybe_tmpdir_parent())
        if needs_dir
        else nullcontext()
    ) as work_dir:
        # copy files and possibly recording to temporary directory
        work_dir = ensure_path(work_dir) if needs_dir else None
        logger.dartsortdebug(f"Working in {work_dir}, outputs to {output_dir}.")
        recording, work_dir = ds_all_to_workdir(
            internal_cfg=cfg,
            output_dir=output_dir,
            work_dir=work_dir,
            recording=recording,
            overwrite=overwrite,
        )

        # run the sorter, with extra error handlers for grabbing stuff from
        # the temporary directory if user asked for that.
        try:
            return _dartsort_impl(
                recording=recording,
                output_dir=output_dir,
                cfg=cfg,
                motion=motion,
                si_motion=si_motion,
                dredge_motion_est=dredge_motion_est,
                work_dir=work_dir,
                overwrite=overwrite,
            )
        except Exception as e:
            traceback_path = output_dir / "traceback.txt"
            error_data_path = output_dir / "error_state"
            with traceback_path.open("w") as f:
                traceback.print_exception(e, file=f)
            logger.exception(e)
            if cfg.save_everything_on_error:
                logger.critical(
                    f"Hit an error. Copying outputs to {error_data_path} "
                    f"and writing traceback to {traceback_path}."
                )
                dartcopytree(cfg, work_dir, error_data_path)
            else:
                logger.critical(
                    f"Hit an error. Writing traceback to {traceback_path}."
                    " work_in_tmpdir was true, so the files won't be kept."
                    " Set save_everything_on_error to keep them."
                )
            raise


def _dartsort_impl(
    *,
    recording: BaseRecording,
    output_dir: Path,
    cfg: DARTsortInternalConfig = default_dartsort_cfg,
    motion: MotionInfo | None = None,
    si_motion: Motion | None = None,
    dredge_motion_est: MotionEstimate | None = None,
    work_dir: Path | None = None,
    overwrite=False,
):
    """Internal helper function which implements dartsort's main logic."""
    ret: dict[str, Any] = {"timing": {}}

    total_timer = timer("total", ret["timing"])
    total_timer.start()

    # are we storing files in the work dir or the output dir?
    store_dir = output_dir if work_dir is None else work_dir

    # if there are previous results stored, resume where they leave off
    next_step, sorting, _motion = ds_fast_forward(store_dir, cfg)
    if motion is not None:
        ds_check_motion(recording, motion)
    elif (si_motion is None) and (dredge_motion_est is None):
        motion = _motion
        if motion is not None:
            ds_check_motion(recording, motion)
    else:
        motion = MotionInfo.from_motion_est(
            geom=recording.get_channel_locations(),
            dredge_motion_est=dredge_motion_est,
            si_motion=si_motion,
        )
    if motion is None and next_step > 0:
        assert sorting is not None
        logger.dartsortdebug("-- Estimate motion")
        motion = get_motion_info(
            output_directory=store_dir,
            recording=recording,
            sorting=sorting,
            detect_new_peaks=motion_needs_peaks(cfg, recording, sorting),
            motion_cfg=cfg.motion_estimation_cfg,
            computation_cfg=cfg.motion_computation_cfg,
            sampling_cfg=cfg.peeler_sampling_cfg,
            waveform_cfg=cfg.waveform_cfg,
            overwrite=overwrite,
            _save_cfg=cfg,
            _save_dir=output_dir,
        )
    if motion is not None:
        ds_save_motion(motion, output_dir, work_dir, overwrite)
        ret["motion"] = motion

    if next_step == 0:
        # first step: initial detection and motion estimation
        is_final = (
            cfg.fit_motion_models_only or cfg.dredge_only or not cfg.matching_iterations
        )
        with timer("initial_detection", ret["timing"]):
            sorting = initial_detection(
                output_dir=store_dir,
                recording=recording,
                cfg=cfg,
                overwrite=overwrite,
                # note: usually motion=None here, except in certain benchmark comparisons
                motion=motion,
                load_simple_features=False,
                save_residual=is_final and cfg.save_full_final_residual,
                low_memory=cfg.computation_cfg.low_memory,
            )
        assert sorting is not None
        logger.info(f"Initial detection: {sorting}")
        ds_save_features(
            cfg, sorting.parent_h5_path, output_dir, work_dir, is_final=is_final
        )

        with timer("motion", ret["timing"]):
            if motion is None:
                logger.dartsortdebug("-- Estimate motion")
                motion = get_motion_info(
                    output_directory=store_dir,
                    recording=recording,
                    sorting=sorting,
                    detect_new_peaks=motion_needs_peaks(cfg, recording, sorting),
                    motion_cfg=cfg.motion_estimation_cfg,
                    computation_cfg=cfg.motion_computation_cfg,
                    sampling_cfg=cfg.peeler_sampling_cfg,
                    waveform_cfg=cfg.waveform_cfg,
                    overwrite=overwrite,
                    _fit_localizer_only=cfg.fit_motion_models_only,
                    _save_cfg=cfg,
                    _save_dir=output_dir,
                )
            if cfg.fit_motion_models_only:
                ret["sorting"] = sorting
                return ret
            ret["motion"] = motion
            ds_save_motion(motion, output_dir, work_dir, overwrite)

        if cfg.dredge_only:
            ret["sorting"] = sorting
            return ret

        # clustering: initialization and first refinement
        r_cfgs = [
            cfg.pre_refinement_cfg,
            cfg.initial_refinement_cfg,
            *cfg.post_refinement_cfgs,
            cfg.clean_cfg,
        ]
        with timer("cluster0", ret["timing"]):
            sorting = cluster(
                recording,
                sorting,
                motion=motion,
                refinement_cfgs=r_cfgs,
                computation_cfg=cfg.computation_cfg,
                clustering_cfg=cfg.clustering_cfg,
                clustering_features_cfg=cfg.clustering_features_cfg,
                _save_cfg=cfg,
                _save_dir=output_dir,
            )
        logger.info(f"First clustering: {sorting}")
        ds_save_intermediate_labels(
            step_name="refined0",
            step_sorting=sorting,
            output_dir=output_dir,
            cfg=cfg,
            work_dir=work_dir,
        )

        # be sure to start matching at step 1
        next_step += 1

    assert sorting is not None
    assert motion is not None
    assert next_step > 0  # matching starts at 1

    labels_tmp_npy: Path | None = None
    for step in range(next_step, cfg.matching_iterations + 1):
        is_final = step == cfg.matching_iterations

        # next few lines say: please subsample if not the final step
        if step == 0:
            panic(step)

        if is_final or cfg.subsampling_spikes_per_channel is None:
            _nspk = None
        else:
            _nspk = cfg.subsampling_spikes_per_channel * motion.geom.shape[0]
        _pres = 1.0 if is_final else cfg.subsampling_fraction(recording)
        step_low_memory = cfg.computation_cfg.low_memory and _nspk is None
        (
            step_clus_cfg,
            step_clfeat_cfg,
            step_ref_cfgs,
            step_feat_cfg,
            samp_cfg,
        ) = _matching_step_cfgs(is_final, cfg)
        fit_only = cfg.fit_matching_models_only and is_final

        # avoid keeping all the previous step's features in memory
        if sorting is not None:
            sorting = sorting.unload()
        cleanup_and_log_gpu_usage(computation_cfg=cfg.computation_cfg, message="Unload")

        logger.dartsortdebug(f"-- Matching {step}")
        with timer(f"matching{step}", ret["timing"]):
            sorting = match(
                output_dir=store_dir,
                recording=recording,
                sorting=sorting,
                motion=motion,
                sampling_cfg=samp_cfg,
                template_cfg=cfg.template_cfg,
                waveform_cfg=cfg.waveform_cfg,
                featurization_cfg=step_feat_cfg,
                matching_cfg=cfg.matching_cfg,
                overwrite=overwrite,
                computation_cfg=cfg.computation_cfg,
                stop_after_n_spikes=_nspk,
                ensure_coverage=_pres,
                hdf5_filename=f"matching{step}.h5",
                model_subdir=f"matching{step}_models",
                prev_step_name=f"refined{step - 1}",
                save_cfg=cfg,
                load_simple_features=False,
                fit_only=fit_only,
                save_residual=is_final and cfg.save_full_final_residual,
                save_fit_data=cfg.save_fit_data,
                low_memory=step_low_memory,
            )
        if fit_only:
            ds_save_models(cfg, f"matching{step}", output_dir, work_dir)
            break
        assert sorting is not None
        if labels_tmp_npy is not None:
            labels_tmp_npy.unlink()
            labels_tmp_npy = None
        if step_low_memory and sorting.labels is not None:
            h5_path = ensure_path(sorting.parent_h5_path, strict=True)
            labels_tmp_npy = h5_path.parent / f"{h5_path.stem}_labels_tmp_memmap.npy"
            sorting = with_labels_in_memmap(sorting, labels_tmp_npy)
        logger.info(f"Matching step {step}: {sorting}")
        ds_save_features(cfg, sorting.parent_h5_path, output_dir, work_dir, is_final)

        with timer(f"cluster{step}", ret["timing"]):
            if step_clus_cfg or (step_ref_cfgs is not None and len(step_ref_cfgs)):
                sorting = cluster(
                    recording=recording,
                    sorting=sorting,
                    motion=motion,
                    computation_cfg=cfg.computation_cfg,
                    refinement_cfgs=step_ref_cfgs,
                    clustering_cfg=step_clus_cfg,
                    clustering_features_cfg=step_clfeat_cfg,
                    _save_cfg=cfg,
                    _save_dir=output_dir,
                    _save_initial_name=f"recluster{step}",
                    _save_refined_name_fmt=f"refined{step}{{stepname}}",
                )
        ds_save_intermediate_labels(
            step_name=f"refined{step}",
            step_sorting=sorting,
            output_dir=output_dir,
            cfg=cfg,
            work_dir=work_dir,
        )

    total_timer.stop()
    ds_save_timing(ret["timing"], output_dir)
    logger.dartsortdebug(f"Timing: {ret['timing']}")

    # return without handling sorting if we're just fitting models
    if cfg.fit_matching_models_only:
        ds_handle_delete_intermediate_features(cfg, sorting, output_dir, work_dir)
        # apologies for returning without a sorting. this use case is niche,
        # and I'd rather keep the nice return type for users, I think.
        return ret

    # main exit path: update paths for tmp dir, dump to npz
    assert sorting is not None
    if work_dir is not None:
        assert sorting is not None
        orig_h5_path = ensure_path(sorting.parent_h5_path, strict=True)
        final_h5_path = output_dir / orig_h5_path.name
        assert final_h5_path.exists()
        sorting.parent_h5_path = final_h5_path

    sorting.save(output_dir / "dartsort_sorting.npz")
    if cfg.computation_cfg.low_memory:
        sorting = DARTsortSorting.load(
            output_dir / "dartsort_sorting.npz", low_memory=True
        )
    if labels_tmp_npy is not None:
        labels_tmp_npy.unlink()

    # finally handle scratch directory and delete intermediate files if requested
    ds_handle_delete_intermediate_features(cfg, sorting, output_dir, work_dir)
    ret["sorting"] = sorting

    return ret


def initial_detection(
    output_dir: str | Path,
    recording: BaseRecording,
    cfg: DARTsortInternalConfig,
    motion: MotionInfo | None = None,
    overwrite=False,
    show_progress=True,
    load_simple_features: bool = True,
    save_residual: bool = False,
    low_memory: bool = False,
) -> DARTsortSorting:
    """Initial spike detection

    Runs the detection method specified by cfg.detection_type

    Used by dartsort; users probably want to just run subtract(), match(),
    or threshold() directly.

    Parameters
    ----------
    output_dir : str | Path
    recording : BaseRecording
    cfg : DARTsortInternalConfig
    motion : MotionInfo | None, optional
    overwrite : bool, optional
    show_progress : bool, optional

    Returns
    -------
    DARTsortSorting
    """
    if cfg.subsampling_spikes_per_channel is None:
        _nspk = None
    else:
        _nspk = cfg.subsampling_spikes_per_channel * recording.get_num_channels()
    low_memory = low_memory and _nspk is None
    if cfg.detection_type == "subtract":
        assert isinstance(cfg.initial_detection_cfg, SubtractionConfig)
        assert not cfg.initial_detection_cfg.fit_only  # this would not detect anything
        sorting = subtract(
            output_dir=output_dir,
            recording=recording,
            waveform_cfg=cfg.waveform_cfg,
            featurization_cfg=cfg.featurization_cfg,
            subtraction_cfg=cfg.initial_detection_cfg,
            sampling_cfg=cfg.peeler_sampling_cfg,
            computation_cfg=cfg.computation_cfg,
            stop_after_n_spikes=_nspk,
            ensure_coverage=cfg.subsampling_fraction(recording),
            overwrite=overwrite,
            show_progress=show_progress,
            load_simple_features=load_simple_features,
            save_residual=save_residual,
            save_fit_data=cfg.save_fit_data,
            low_memory=low_memory,
        )
        assert sorting is not None
    elif cfg.detection_type == "threshold":
        assert isinstance(cfg.initial_detection_cfg, ThresholdingConfig)
        assert not save_residual
        sorting = threshold(
            output_dir=output_dir,
            recording=recording,
            waveform_cfg=cfg.waveform_cfg,
            thresholding_cfg=cfg.initial_detection_cfg,
            sampling_cfg=cfg.peeler_sampling_cfg,
            featurization_cfg=cfg.featurization_cfg,
            stop_after_n_spikes=_nspk,
            ensure_coverage=cfg.subsampling_fraction(recording),
            overwrite=overwrite,
            show_progress=show_progress,
            computation_cfg=cfg.computation_cfg,
            load_simple_features=load_simple_features,
            save_fit_data=cfg.save_fit_data,
            low_memory=low_memory,
        )
    elif cfg.detection_type == "match":
        assert isinstance(cfg.initial_detection_cfg, MatchingConfig)
        sorting = match(
            output_dir=output_dir,
            recording=recording,
            waveform_cfg=cfg.waveform_cfg,
            template_cfg=cfg.template_cfg,
            featurization_cfg=cfg.featurization_cfg,
            matching_cfg=cfg.initial_detection_cfg,
            sampling_cfg=cfg.peeler_sampling_cfg,
            motion=motion,
            stop_after_n_spikes=_nspk,
            ensure_coverage=cfg.subsampling_fraction(recording),
            overwrite=overwrite,
            show_progress=show_progress,
            computation_cfg=cfg.computation_cfg,
            load_simple_features=load_simple_features,
            save_residual=save_residual,
            save_fit_data=cfg.save_fit_data,
            low_memory=low_memory,
        )
        assert sorting is not None
    else:
        raise ValueError(f"Unknown detection_type {cfg.detection_type}.")
    return sorting


def subtract(
    output_dir: str | Path,
    recording: BaseRecording,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    featurization_cfg: FeaturizationConfig = default_featurization_cfg,
    subtraction_cfg=default_subtraction_cfg,
    sampling_cfg: FitSamplingConfig = default_peeling_fit_sampling_cfg,
    computation_cfg: ComputationConfig | None = None,
    chunk_starts_samples: ndarray | None = None,
    stop_after_n_spikes: int | None = None,
    ensure_coverage: float | None = None,
    overwrite=False,
    residual_filename: str | None = None,
    shuffle: bool = False,
    show_progress: bool = True,
    hdf5_filename="subtraction.h5",
    model_subdir="subtraction_models",
    load_simple_features: bool = True,
    save_residual: bool = False,
    save_fit_data: bool = False,
    low_memory: bool = False,
    pack_to_npz: str | Path | None = None,
) -> DARTsortSorting | None:
    output_dir = ensure_path(output_dir)
    computation_cfg = ensure_computation_config(computation_cfg)
    subtraction_peeler = SubtractionPeeler.from_config(
        recording=recording,
        sampling_cfg=sampling_cfg,
        waveform_cfg=waveform_cfg,
        subtraction_cfg=subtraction_cfg,
        featurization_cfg=featurization_cfg,
    )
    if save_residual and residual_filename is None:
        residual_filename = hdf5_filename.removesuffix(".h5") + "_residual.bin"
    detection_path = run_peeler(
        subtraction_peeler,
        output_directory=output_dir,
        hdf5_filename=hdf5_filename,
        model_subdir=model_subdir,
        featurization_cfg=featurization_cfg,
        chunk_starts_samples=chunk_starts_samples,
        overwrite=overwrite,
        computation_cfg=computation_cfg,
        residual_filename=residual_filename,
        show_progress=show_progress,
        fit_only=subtraction_cfg.fit_only,
        stop_after_n_spikes=stop_after_n_spikes,
        ensure_coverage=ensure_coverage,
        shuffle=shuffle,
        save_fit_data=save_fit_data,
    )

    del subtraction_peeler
    cleanup_and_log_gpu_usage(computation_cfg, f"Post subtract ({hdf5_filename}):")

    if detection_path is not None:
        sorting = _load_peeled_sorting(
            detection_path,
            load_simple_features=load_simple_features,
            low_memory=low_memory,
            pack_to_npz=pack_to_npz,
        )
    else:
        sorting = None

    return sorting


def match(
    output_dir: str | Path,
    recording: BaseRecording,
    sorting: DARTsortSorting | None = None,
    motion: MotionInfo | None = None,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    template_cfg=default_template_cfg,
    featurization_cfg: FeaturizationConfig = default_featurization_cfg,
    matching_cfg=default_matching_cfg,
    sampling_cfg: FitSamplingConfig = default_peeling_fit_sampling_cfg,
    prev_step_name: str | None = None,
    save_cfg: DARTsortInternalConfig | None = None,
    chunk_starts_samples: ndarray | None = None,
    stop_after_n_spikes: int | None = None,
    ensure_coverage: float | None = None,
    overwrite=False,
    residual_filename: str | None = None,
    skip_resid_snips=False,
    show_progress=True,
    hdf5_filename="matching0.h5",
    model_subdir="matching0_models",
    template_data: TemplateData | None = None,
    template_npz="template_data.npz",
    computation_cfg: ComputationConfig | None = None,
    template_denoising_tsvd=None,
    whitener: Whitener | None = None,
    load_simple_features: bool = True,
    fit_only: bool = False,
    save_residual: bool = False,
    save_fit_data: bool = False,
    low_memory: bool = False,
    pack_to_npz: str | Path | None = None,
) -> DARTsortSorting | None:
    output_dir = ensure_path(output_dir)
    model_dir = output_dir / model_subdir
    computation_cfg = ensure_computation_config(computation_cfg)

    if template_data is None and not matching_cfg.precomputed_templates_npz:
        if (model_dir / template_npz).exists():
            template_data = TemplateData.from_npz(model_dir / template_npz)
    if template_data is None and not matching_cfg.precomputed_templates_npz:
        assert sorting is not None
        assert template_cfg.whitening == matching_cfg.whitening
        sorting, template_data = estimate_template_library(
            recording=recording,
            sorting=sorting,
            motion=motion,
            min_template_ptp=matching_cfg.min_template_ptp,
            always_keep_ptp=matching_cfg.always_keep_ptp,
            min_template_snr=matching_cfg.min_template_snr,
            min_template_count=matching_cfg.min_template_count,
            depth_order=matching_cfg.depth_order,
            waveform_cfg=waveform_cfg,
            template_cfg=template_cfg,
            realign_cfg=matching_cfg.template_realignment_cfg,
            template_merge_cfg=matching_cfg.template_merge_cfg,
            computation_cfg=computation_cfg,
            fit_featurization_tsvd=featurization_cfg.tpca_from_templates,
            featurization_cfg=featurization_cfg,
            tsvd=template_denoising_tsvd,
            whitener=whitener,
            template_npz_path=model_dir / template_npz,
        )
        if prev_step_name is not None:
            assert sorting is not None
            ds_save_intermediate_labels(
                step_name=f"{prev_step_name}_9_prematch",
                step_sorting=sorting,
                output_dir=output_dir,
                cfg=save_cfg,
            )

    del sorting
    cleanup_and_log_gpu_usage(
        computation_cfg, f"Post templates ({model_subdir}/{template_npz}):"
    )

    matching_peeler = ObjectiveUpdateTemplateMatchingPeeler.from_config(
        recording=recording,
        waveform_cfg=waveform_cfg,
        matching_cfg=matching_cfg,
        sampling_cfg=sampling_cfg,
        featurization_cfg=featurization_cfg,
        template_data=template_data,
        motion=motion,
    )
    if save_residual and residual_filename is None:
        residual_filename = hdf5_filename.removesuffix(".h5") + "_residual.bin"
    sorting_path = run_peeler(
        matching_peeler,
        output_directory=output_dir,
        hdf5_filename=hdf5_filename,
        model_subdir=model_subdir,
        featurization_cfg=featurization_cfg,
        chunk_starts_samples=chunk_starts_samples,
        stop_after_n_spikes=stop_after_n_spikes,
        ensure_coverage=ensure_coverage,
        overwrite=overwrite,
        residual_filename=residual_filename,
        skip_resid_snips=skip_resid_snips,
        show_progress=show_progress,
        computation_cfg=computation_cfg,
        fit_only=fit_only,
        save_fit_data=save_fit_data,
    )

    del matching_peeler
    cleanup_and_log_gpu_usage(computation_cfg, f"Post match ({hdf5_filename}):")

    if fit_only:
        return None

    assert sorting_path is not None
    sorting = _load_peeled_sorting(
        sorting_path,
        load_simple_features=load_simple_features,
        low_memory=low_memory,
        pack_to_npz=pack_to_npz,
    )

    return sorting


def grab(
    output_dir: str | Path,
    recording: BaseRecording,
    sorting: DARTsortSorting,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    featurization_cfg: FeaturizationConfig = default_featurization_cfg,
    sampling_cfg: FitSamplingConfig = no_resid_peeling_fit_sampling_cfg,
    chunk_starts_samples: ndarray | None = None,
    overwrite=False,
    show_progress=True,
    hdf5_filename="grab.h5",
    model_subdir="grab_models",
    computation_cfg: ComputationConfig | None = None,
    low_memory: bool = False,
    pack_to_npz: str | Path | None = None,
) -> DARTsortSorting:
    output_dir = ensure_path(output_dir)
    computation_cfg = ensure_computation_config(computation_cfg)
    grabber = GrabAndFeaturize.from_config(
        sorting=sorting,
        recording=recording,
        waveform_cfg=waveform_cfg,
        sampling_cfg=sampling_cfg,
        featurization_cfg=featurization_cfg,
    )
    sorting_path = run_peeler(
        grabber,
        output_directory=output_dir,
        hdf5_filename=hdf5_filename,
        model_subdir=model_subdir,
        featurization_cfg=featurization_cfg,
        chunk_starts_samples=chunk_starts_samples,
        overwrite=overwrite,
        show_progress=show_progress,
        computation_cfg=computation_cfg,
    )

    del grabber
    cleanup_and_log_gpu_usage(computation_cfg, f"Post grab ({hdf5_filename}):")

    assert sorting_path is not None
    sorting = _load_peeled_sorting(
        sorting_path,
        load_simple_features=True,
        low_memory=low_memory,
        pack_to_npz=pack_to_npz,
    )

    return sorting


def threshold(
    output_dir: str | Path,
    recording: BaseRecording,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    thresholding_cfg: ThresholdingConfig = default_thresholding_cfg,
    featurization_cfg: FeaturizationConfig = default_featurization_cfg,
    featurization_pipeline: WaveformPipeline | None = None,
    sampling_cfg: FitSamplingConfig = default_peeling_fit_sampling_cfg,
    extract_channel_index: Tensor | None = None,
    chunk_starts_samples: ndarray | None = None,
    stop_after_n_spikes: int | None = None,
    ensure_coverage: float | None = None,
    overwrite=False,
    show_progress=True,
    hdf5_filename="threshold.h5",
    model_subdir="threshold_models",
    computation_cfg: ComputationConfig | None = None,
    load_simple_features: bool = True,
    save_fit_data: bool = False,
    low_memory: bool = False,
    pack_to_npz: str | Path | None = None,
) -> DARTsortSorting:
    output_dir = ensure_path(output_dir)
    computation_cfg = ensure_computation_config(computation_cfg)
    thresholder = Threshold.from_config(
        recording=recording,
        waveform_cfg=waveform_cfg,
        thresholding_cfg=thresholding_cfg,
        featurization_cfg=featurization_cfg,
        featurization_pipeline=featurization_pipeline,
        extract_channel_index=extract_channel_index,
        sampling_cfg=sampling_cfg,
    )
    sorting_path = run_peeler(
        thresholder,
        output_directory=output_dir,
        hdf5_filename=hdf5_filename,
        model_subdir=model_subdir,
        featurization_cfg=featurization_cfg,
        chunk_starts_samples=chunk_starts_samples,
        stop_after_n_spikes=stop_after_n_spikes,
        ensure_coverage=ensure_coverage,
        overwrite=overwrite,
        show_progress=show_progress,
        computation_cfg=computation_cfg,
        save_fit_data=save_fit_data,
    )

    del thresholder
    cleanup_and_log_gpu_usage(computation_cfg, f"Post threshold ({hdf5_filename}):")

    assert sorting_path is not None
    sorting = _load_peeled_sorting(
        sorting_path,
        load_simple_features=load_simple_features,
        low_memory=low_memory,
        pack_to_npz=pack_to_npz,
    )

    return sorting


def _load_peeled_sorting(
    h5_path: Path,
    *,
    load_simple_features: bool,
    low_memory: bool,
    pack_to_npz: str | Path | None,
) -> DARTsortSorting:
    if pack_to_npz is None and low_memory:
        pack_to_npz = h5_path.with_suffix(".npz").name
    if pack_to_npz is not None:
        pack_peeling_hdf5_to_npz(h5_path, h5_path.parent / pack_to_npz)
    if low_memory:
        assert pack_to_npz is not None
        return DARTsortSorting.load(h5_path.parent / pack_to_npz, low_memory=True)
    return DARTsortSorting.from_peeling_hdf5(
        h5_path, load_simple_features=load_simple_features
    )


def cluster(
    recording: BaseRecording,
    sorting: DARTsortSorting,
    motion: MotionInfo,
    clustering_cfg: ClusteringConfig | None = default_clustering_cfg,
    clustering_features_cfg: (
        ClusteringFeaturesConfig | None
    ) = default_clustering_features_cfg,
    refinement_cfgs: Sequence[RefinementConfig | None] | None = None,
    computation_cfg: ComputationConfig | None = None,
    features: SimpleMatrixFeatures | None = None,
    *,
    _save_cfg: DARTsortInternalConfig | None = None,
    _save_initial_name="initial",
    _save_refined_name_fmt="refined0{stepname}",
    _save_dir=None,
):
    computation_cfg = ensure_computation_config(computation_cfg)
    clusterer = get_clusterer(
        clustering_cfg=clustering_cfg,
        refinement_cfgs=refinement_cfgs,
        computation_cfg=computation_cfg,
        save_cfg=_save_cfg,
        save_labels_dir=_save_dir,
        initial_name=_save_initial_name,
        refine_labels_fmt=_save_refined_name_fmt,
    )
    logger.dartsortdebug("Clustering steps: %s", clusterer)
    if features is None and clusterer.needs_simple_features():
        assert clustering_features_cfg is not None
        features = SimpleMatrixFeatures.from_config(
            sorting=sorting,
            motion=motion,
            clustering_features_cfg=clustering_features_cfg,
            computation_cfg=computation_cfg,
        )
    if clusterer.needs_stable_features():
        assert clustering_features_cfg is not None
        stable_features = StableWaveformFeatures.from_config(
            sorting=sorting,
            motion=motion,
            clustering_features_cfg=clustering_features_cfg,
            computation_cfg=computation_cfg,
            interpolate=clusterer.needs_interpolated_features(),
        )
    else:
        stable_features = None

    result = clusterer.cluster(
        recording=recording,
        sorting=sorting,
        features=features,
        stable_features=stable_features,
        motion=motion,
    )

    del features, clusterer
    cleanup_and_log_gpu_usage(computation_cfg, "Post cluster:")

    return result
