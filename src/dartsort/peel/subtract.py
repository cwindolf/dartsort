"""Neural-net based substitute for template matching."""

import gc
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local

import numpy as np
import torch
from spikeinterface.core import BaseRecording

from ..transform import (
    Voltage,
    Waveform,
    WaveformPipeline,
    WaveformWhitener,
    split_featurization_cfg_for_denoised_features,
)
from ..util import job_util
from ..util.data_util import SpikeDataset, subsample_waveforms
from ..util.internal_config import (
    FeaturizationConfig,
    FitSamplingConfig,
    SubtractionConfig,
    ThresholdingConfig,
    WaveformConfig,
    WaveformKind,
    default_peeling_fit_sampling_cfg,
    default_subtraction_cfg,
    default_waveform_cfg,
)
from ..util.py_util import panic
from ..util.waveform_util import (
    get_channel_index_rel_inds,
    make_channel_index,
    relative_channel_subset_index,
)
from .peel_base import BasePeeler, PeelingBatchResult
from .peel_lib import threshold_to_fit
from .subtract_util import (
    ChunkSubtracter,
    make_peak_proposer,
    proposal_filters_from_pipeline,
    with_proposal_filters,
)


class SubtractionPeeler(BasePeeler):
    peel_kind = "Subtraction"

    # validate detections against direct impl
    audit_patches = False

    def __init__(
        self,
        recording: BaseRecording,
        channel_index: np.ndarray | torch.Tensor,
        subtraction_denoising_pipeline: WaveformPipeline,
        featurization_pipeline: WaveformPipeline | None = None,
        featurization_pipelines: Mapping[WaveformKind, WaveformPipeline] | None = None,
        p: SubtractionConfig = default_subtraction_cfg,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        fit_sampling_cfg: FitSamplingConfig = default_peeling_fit_sampling_cfg,
        save_iteration=False,
        save_residnorm_decrease=False,
        save_collidedness=False,
        dtype=torch.float,
    ):
        fixed_property_keys = ("channels", "times_seconds")
        if p.realignment != "none":
            fixed_property_keys = fixed_property_keys + ("time_shifts",)
        if save_collidedness:
            fixed_property_keys = fixed_property_keys + ("collidedness",)
        spike_length_samples = waveform_cfg.spike_length_samples(
            recording.sampling_frequency
        )
        super().__init__(
            recording=recording,
            channel_index=channel_index,
            featurization_pipeline=featurization_pipeline,
            featurization_pipelines=featurization_pipelines,
            chunk_length_samples=p.chunk_length_samples,
            chunk_margin_samples=self.next_margin(2 * spike_length_samples),
            fit_sampling_cfg=fit_sampling_cfg,
            waveform_cfg=waveform_cfg,
            fixed_property_keys=fixed_property_keys,
            dtype=dtype,
        )
        self.p = p
        self.save_iteration = save_iteration
        self.save_residnorm_decrease = save_residnorm_decrease
        self.save_collidedness = save_collidedness
        self.dedup_batch_size = self.nearest_batch_length()
        if self.p.whiten:
            self.threshold = self.p.threshold_before_whitening
        else:
            self.threshold = self.p.subtraction_threshold

        geom = recording.get_channel_locations()
        sub_channel_index = make_channel_index(
            geom, p.subtract_radius_um, to_torch=True
        )
        self.register_buffer("sub_channel_index", sub_channel_index)
        sub_dedup_channel_index = make_channel_index(
            geom, 2.0 * p.subtract_radius_um, to_torch=True
        )
        self.register_buffer("sub_dedup_channel_index", sub_dedup_channel_index)
        self.register_buffer(
            "subtract_index_rel_inds", get_channel_index_rel_inds(sub_channel_index)
        )
        self.fixed_output_data.append(
            (
                "sub_channel_index",
                self.b.sub_channel_index.numpy(force=True).copy(),
            ),
        )
        self.extract_subtract_same = torch.equal(
            self.b.sub_channel_index, self.b.channel_index
        )
        if not self.extract_subtract_same:
            esmask = relative_channel_subset_index(
                self.sub_channel_index, self.channel_index
            )
            self.register_buffer("extract_subtract_mask", torch.asarray(esmask))
        else:
            self.extract_subtract_mask = None
        if p.spatial_dedup_radius_um:
            dedup_channel_index = make_channel_index(
                geom, p.spatial_dedup_radius_um, to_torch=True
            )
        else:
            dedup_channel_index = None
        self.register_buffer_or_none("dedup_channel_index", dedup_channel_index)
        if p.relative_peak_radius_um:
            peak_channel_index = make_channel_index(
                geom, p.relative_peak_radius_um, to_torch=True
            )
        else:
            peak_channel_index = None
        self.register_buffer_or_none("peak_channel_index", peak_channel_index)
        self.add_module(
            "subtraction_denoising_pipeline", subtraction_denoising_pipeline
        )

        # first denoiser fitting parameters
        _p = 1.0 - p.first_denoiser_thinning
        can_thin = recording.get_total_duration() > fit_sampling_cfg.n_seconds_fit / _p
        self.first_denoiser_thinning = p.first_denoiser_thinning if can_thin else 0.0

        # these may be overwritten after featurization fit
        self.register_buffer_or_none("local_whiteners", None)
        self.register_buffer_or_none("whitening_kernel", None)
        self.register_buffer_or_none("proposal_filters", None)
        self.proposal_filter_trough_offset: int | None = None
        self.register_buffer_or_none("realignment_filter", None)
        self.realignment_filter_trough_offset: int | None = None

        self._subtracter_generation = 0
        self._subtracters: local = local()

    # -- thread-local chunk subtracters. one per worker, and locals can't be pickled

    def __getstate__(self):
        state = super().__getstate__()
        del state["_subtracters"]
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._subtracters = local()

    @property
    def chunk_subtracter(self) -> ChunkSubtracter:
        """This thread's subtracter, rebuilt when the peeler has moved or refit."""
        signature = (
            self.b.sub_channel_index.device,
            id(self.subtraction_denoising_pipeline),
            self._subtracter_generation,
            self.audit_patches,
        )
        if getattr(self._subtracters, "signature", None) != signature:
            self._subtracters.subtracter = self._build_chunk_subtracter()
            self._subtracters.signature = signature
        return self._subtracters.subtracter

    def _build_chunk_subtracter(self) -> ChunkSubtracter:
        proposal = self.p.detection_proposal
        if self.b.proposal_filters is None:
            # hit during the fit pass before we have that gizmo
            proposal = "voltage"
        realignment = self.p.realignment
        if realignment.startswith("tpca1_") and self.b.realignment_filter is None:
            # no filter yet, fall back
            realignment = "denoiser"
        proposer = make_peak_proposer(
            self.p,
            proposal,
            spike_length_samples=self.spike_length_samples,
            trough_offset_samples=self.trough_offset_samples,
            peak_channel_index=self.b.peak_channel_index,
            sub_dedup_channel_index=self.b.sub_dedup_channel_index,
            channel_index=self.b.sub_channel_index,
            denoising_pipeline=self.subtraction_denoising_pipeline,
            proposal_filters=self.b.proposal_filters,
            proposal_filter_trough_offset=self.proposal_filter_trough_offset,
            audit=self.audit_patches,
        )
        return ChunkSubtracter(
            channel_index=self.b.sub_channel_index,
            denoising_pipeline=self.subtraction_denoising_pipeline,
            proposer=proposer,
            trough_offset_samples=self.trough_offset_samples,
            spike_length_samples=self.spike_length_samples,
            residnorm_decrease_threshold=self.threshold,
            extract_index=None if self.extract_subtract_same else self.b.channel_index,
            extract_mask=self.extract_subtract_mask,
            dedup_channel_index=self.b.dedup_channel_index,
            subtract_rel_inds=self.b.subtract_index_rel_inds,
            local_whiteners=self.b.local_whiteners,
            whitening_kernel=self.b.whitening_kernel,
            peak_sign=self.p.peak_sign,
            exclusion_time_radius=self.p.temporal_dedup_radius_samples,
            pos_exclusion_time_radius=self.p.positive_temporal_dedup_radius_samples,
            realignment=realignment,
            realignment_shift=self.p.realignment_shift,
            realignment_filter=self.b.realignment_filter,
            realignment_filter_trough_offset=self.realignment_filter_trough_offset,
            dedup_realigned=self.p.dedup_realigned,
            max_iter=self.p.max_iter,
            save_iteration=self.save_iteration,
            save_residnorm_decrease=self.save_residnorm_decrease,
            compute_collidedness=self.save_collidedness,
        )

    def out_datasets(self):
        datasets = super().out_datasets()

        if self.save_iteration:
            datasets.append(SpikeDataset("iteration", (), "int16"))
        if self.p.realignment != "none":
            datasets.append(SpikeDataset("time_shifts", (), "int16"))
        if self.save_residnorm_decrease:
            datasets.append(SpikeDataset("residnorm_decreases", (), "float32"))
        if self.save_collidedness:
            datasets.append(SpikeDataset("collidedness", (), "float32"))

        # we may be featurizing during subtraction, register the features
        datasets.extend(self.subtraction_denoising_pipeline.spike_datasets())

        return datasets

    def peeling_needs_fit(self):
        return self.subtraction_denoising_pipeline.needs_fit()

    def peeling_needs_precompute(self):
        return self.subtraction_denoising_pipeline.needs_precompute()

    def post_fit(self):
        if self.p.whiten:
            self._install_whitener()
        if self.p.detection_proposal in ("tpca", "vq"):
            self._install_proposal_filters()
        if self.p.realignment.startswith("tpca1_"):
            self._install_realignment_filter()
        self._subtracter_generation += 1

    def _install_whitener(self):
        assert self.featurization_pipeline is not None
        assert not self.featurization_pipeline.needs_fit()
        whitener = [
            f
            for f in self.featurization_pipeline.transformers
            if isinstance(f, WaveformWhitener)
        ]
        assert len(whitener) == 1
        whitener = whitener[0].whitener
        assert whitener is not None
        local_whiteners = whitener.local_whiteners(self.sub_channel_index)  # type: ignore
        self.set_buffer("local_whiteners", local_whiteners)
        if whitener.temporal:
            self.set_buffer("whitening_kernel", whitener.b.temporal_kernel.clone())
        self.threshold = self.p.subtraction_threshold

    def _install_proposal_filters(self):
        assert self.featurization_pipeline is not None
        assert not self.featurization_pipeline.needs_fit()
        filters, trough_offset = proposal_filters_from_pipeline(
            self.featurization_pipeline,
            self.p.detection_proposal,
            self.p.proposal_filters,
        )
        filters = filters.to(self.b.sub_channel_index.device)
        self.set_buffer("proposal_filters", filters)
        self.proposal_filter_trough_offset = trough_offset

    def _install_realignment_filter(self):
        assert self.featurization_pipeline is not None
        assert not self.featurization_pipeline.needs_fit()
        filters, trough_offset = proposal_filters_from_pipeline(
            self.featurization_pipeline, "tpca", 1
        )
        filters = filters[0].to(self.b.sub_channel_index.device)
        self.set_buffer("realignment_filter", filters)
        self.realignment_filter_trough_offset = trough_offset

    def save_models(self, save_folder: str | Path):
        sub_denoise_pt = Path(save_folder) / "subtraction_denoising_pipeline.pt"
        torch.save(self.subtraction_denoising_pipeline.state_dict(), sub_denoise_pt)
        super().save_models(save_folder)

    def load_models(self, save_folder: str | Path):
        sub_denoise_pt = Path(save_folder) / "subtraction_denoising_pipeline.pt"
        if sub_denoise_pt.exists():
            state_dict = torch.load(sub_denoise_pt, weights_only=True)
            self.subtraction_denoising_pipeline.load_state_dict(state_dict)
        super().load_models(save_folder)

    @classmethod
    def from_config(
        cls,
        *,
        recording: BaseRecording,
        waveform_cfg: WaveformConfig,
        subtraction_cfg: SubtractionConfig,
        featurization_cfg: FeaturizationConfig,
        sampling_cfg: FitSamplingConfig,
    ):
        # waveform extraction channel neighborhoods
        geom = torch.tensor(recording.get_channel_locations())
        channel_index = make_channel_index(
            geom, featurization_cfg.extract_radius, to_torch=True
        )
        sub_channel_index = make_channel_index(
            geom, subtraction_cfg.subtract_radius_um, to_torch=True
        )

        # handle whitener fitting
        if subtraction_cfg.whiten:
            assert subtraction_cfg.whiten_cfg is not None
            featurization_cfg = replace(
                featurization_cfg,
                fit_disabled_whitener=True,
                whiten_cfg=subtraction_cfg.whiten_cfg,
            )

        # handle peak proposal models
        denoising_cfg = subtraction_cfg.subtraction_denoising_cfg
        if subtraction_cfg.propose_with_score_net:
            if not denoising_cfg.score_filter_radius_um:
                panic()
        else:
            subtraction_cfg = replace(
                subtraction_cfg,
                subtraction_denoising_cfg=replace(
                    denoising_cfg, score_filter_radius_um=None
                ),
            )
        featurization_cfg = with_proposal_filters(
            featurization_cfg,
            subtraction_cfg.detection_proposal,
            subtraction_cfg.proposal_filters,
        )

        # construct denoising and featurization pipelines
        subtraction_denoising_pipeline = WaveformPipeline.from_config(
            geom=geom,
            channel_index=sub_channel_index,
            featurization_cfg=subtraction_cfg.subtraction_denoising_cfg,
            waveform_cfg=waveform_cfg,
            sampling_frequency=recording.sampling_frequency,
        )

        featurization_cfgs = split_featurization_cfg_for_denoised_features(
            featurization_cfg,
            localization=subtraction_cfg.denoise_before_localization,
            amplitudes=subtraction_cfg.denoise_before_amplitudes,
        )
        featurization_pipelines = {
            kind: WaveformPipeline.from_config(
                geom=geom,
                channel_index=channel_index,
                featurization_cfg=cfg,
                waveform_cfg=waveform_cfg,
                sampling_frequency=recording.sampling_frequency,
            )
            for kind, cfg in featurization_cfgs.items()
        }
        save_collidedness = (
            featurization_cfg.save_collidedness and not featurization_cfg.skip
        )

        return cls(
            recording=recording,
            channel_index=channel_index,
            subtraction_denoising_pipeline=subtraction_denoising_pipeline,
            featurization_pipelines=featurization_pipelines,
            p=subtraction_cfg,
            waveform_cfg=waveform_cfg,
            fit_sampling_cfg=sampling_cfg,
            save_iteration=subtraction_cfg.save_iteration,
            save_residnorm_decrease=subtraction_cfg.save_residnorm_decrease,
            save_collidedness=save_collidedness,
        )

    def peel_chunk(
        self,
        traces,
        *,
        chunk_start_samples=0,
        left_margin=0,
        right_margin=0,
        return_residual=False,
        return_waveforms=True,
    ):
        return_denoised = (
            return_waveforms and "denoised" in self.featurization_pipelines
        )

        traces = traces.to(self.dtype)

        subtraction_result = self.chunk_subtracter.subtract_chunk(
            traces,
            left_margin=left_margin,
            right_margin=right_margin,
            return_denoised_waveforms=return_denoised,
        )

        # add in chunk_start_samples
        times_samples = subtraction_result.times_samples + chunk_start_samples

        peel_result = PeelingBatchResult(
            n_spikes=subtraction_result.n_spikes,
            times_samples=times_samples,
            channels=subtraction_result.channels,
            collisioncleaned_waveforms=subtraction_result.collisioncleaned_waveforms,
        )
        if return_denoised:
            assert subtraction_result.denoised_waveforms is not None
            peel_result["denoised_waveforms"] = subtraction_result.denoised_waveforms
        peel_result.update(subtraction_result.features)  # ty: ignore[invalid-argument-type]
        if return_residual:
            peel_result["residual"] = subtraction_result.residual

        return peel_result

    def precompute_peeler_models(
        self, save_folder, overwrite=False, computation_cfg=None
    ):
        self.subtraction_denoising_pipeline.precompute()

    def fit_peeler_models(self, save_folder, tmp_dir=None, computation_cfg=None):
        # when fitting peelers for subtraction, there are basically
        # two cases. fitting featurizers is easy -- they don't modify
        # the waveforms. fitting denoisers is hard -- they do. each
        # denoiser that needs fitting will affect any transformer
        # that comes after it in the pipeline.

        # but, we usually only have one denoiser that needs fitting
        # in the pipeline, which is temporal PCA (after pretrained NN)
        # so we will cheat for now:
        # just remove all the denoisers that need fitting, run peeling,
        # and fit everything

        while self._fit_subtraction_transformers(
            save_folder,
            tmp_dir=tmp_dir,
            computation_cfg=computation_cfg,
            which="denoisers",
        ):
            pass
        self._fit_subtraction_transformers(
            save_folder,
            tmp_dir=tmp_dir,
            computation_cfg=computation_cfg,
            which="featurizers",
        )

        gc.collect()
        torch.cuda.empty_cache()
        self.save_models(save_folder=save_folder)

    def _fit_subtraction_transformers(
        self, save_folder, tmp_dir=None, computation_cfg=None, which="denoisers"
    ):
        """Fit models which are run during the subtraction step

        These include denoisers and featurizers. Featurizers are easy, we just fit them
        to the extracted waveforms output from a mini-subtraction. Denoisers are a bit
        harder, since they influence the actual waveforms that are extracted. In that sense,
        you need to fit them serially with a new mini subtraction each time.
        """
        if which == "denoisers":
            needs_fit = any(
                t.is_denoiser and t.needs_fit()
                for t in self.subtraction_denoising_pipeline
            )
        elif which == "featurizers":
            assert not any(
                t.is_denoiser and t.needs_fit()
                for t in self.subtraction_denoising_pipeline
            )
            needs_fit = any(
                t.is_featurizer and t.needs_fit()
                for t in self.subtraction_denoising_pipeline
            )
        else:
            panic(which)

        if not needs_fit:
            return False

        if computation_cfg is None:
            computation_cfg = job_util.get_global_computation_config()
        device = computation_cfg.actual_device()

        orig_denoise = self.subtraction_denoising_pipeline
        init_voltage_feature = Voltage(
            channel_index=self.sub_channel_index,
            name="subtract_fit_voltages",
            waveform_cfg=self.waveform_cfg,
            sampling_frequency=self.recording.sampling_frequency,
        )
        init_waveform_feature = Waveform(
            channel_index=self.sub_channel_index,
            name="subtract_fit_waveforms",
            waveform_cfg=self.waveform_cfg,
            sampling_frequency=self.recording.sampling_frequency,
        )
        ifeats = [init_voltage_feature, init_waveform_feature]
        if which == "denoisers":
            # add all the already fitted denoisers until we hit the next unfitted one
            already_fitted = []
            fit_feats = []
            for t in orig_denoise:
                if t.is_denoiser:
                    if t.needs_fit():
                        fit_feats = [t]
                        break
                    already_fitted.append(t)

            # this is the sequence of transforms to actually use in fitting
            fit_feats = already_fitted + fit_feats
        else:
            fit_feats = None
            already_fitted = [t for t in orig_denoise if t.is_denoiser]

        # if fitting the very first denoiser...
        if which == "denoisers" and not already_fitted:
            assert fit_feats is not None
            fit_pipeline = WaveformPipeline(
                fit_feats,
                waveform_cfg=self.waveform_cfg,
                sampling_frequency=self.recording.sampling_frequency,
            )
            self._threshold_to_fit(
                tmp_dir, fit_pipeline, computation_cfg=computation_cfg
            )
            return True

        self.subtraction_denoising_pipeline = WaveformPipeline(ifeats + already_fitted)

        # and we don't need any features for this
        orig_featurization_pipelines = self.featurization_pipelines
        self.featurization_pipelines = torch.nn.ModuleDict()

        # run mini subtraction
        if tmp_dir is None:
            tmp_dir = computation_cfg.maybe_tmpdir_parent()
        with TemporaryDirectory(dir=tmp_dir) as temp_dir:
            temp_hdf5_filename = Path(temp_dir) / f"subtraction_{which[:-1]}_fit.h5"
            try:
                self.run_subsampled_peeling(
                    temp_hdf5_filename,
                    computation_cfg=computation_cfg,
                    task_name=f"Load examples for {which[:-1]} fitting",
                )

                # fit featurization pipeline and reassign
                # work in a try finally so we can delete the temp file
                # in case of an issue or a keyboard interrupt
                waveform_dict, fixed_properties = subsample_waveforms(
                    temp_hdf5_filename,
                    fit_sampling=self.fit_sampling_cfg.fit_sampling,
                    random_state=self.fit_subsampling_random_state,
                    n_waveforms_fit=self.fit_sampling_cfg.n_waveforms_fit,
                    fit_max_reweighting=self.fit_sampling_cfg.fit_max_reweighting,
                    voltages_dataset_name="subtract_fit_voltages",
                    waveforms_dataset_name="subtract_fit_waveforms",
                    device="cpu" if which == "denoisers" else device,
                )
                waveforms = waveform_dict["subtract_fit_waveforms"]
                if not len(waveforms):
                    raise ValueError(
                        "Found no spikes when trying to fit subtraction models. "
                        f"The already fitted models were: {already_fitted}. "
                        "This error indicates that fitting went wrong with one "
                        "of those models."
                    )

                # these are on CPU for now.
                if which == "denoisers":
                    assert fit_feats is not None
                    fit_denoise = WaveformPipeline(
                        fit_feats,
                        waveform_cfg=self.waveform_cfg,
                        sampling_frequency=self.recording.sampling_frequency,
                    )
                    fit_denoise = fit_denoise.to(device)
                    fit_denoise.fit(
                        recording=self.recording,
                        waveforms=waveforms,
                        computation_cfg=computation_cfg,
                        hdf5_filename=temp_hdf5_filename,
                        save_fit_data=False,
                        **fixed_properties,
                    )
                    fit_denoise.to("cpu")
                else:
                    assert fit_feats is None
                    orig_denoise.fit(
                        recording=self.recording,
                        waveforms=waveforms,
                        computation_cfg=computation_cfg,
                        hdf5_filename=temp_hdf5_filename,
                        save_fit_data=False,
                        **fixed_properties,
                    )
                    orig_denoise = orig_denoise.to("cpu")
            finally:
                self.subtraction_denoising_pipeline = orig_denoise
                self.featurization_pipelines = orig_featurization_pipelines
                self.to("cpu")
                if temp_hdf5_filename.exists():
                    temp_hdf5_filename.unlink()
        return True

    def _threshold_to_fit(self, tmp_dir, fit_pipeline, computation_cfg):
        threshold_cfg = ThresholdingConfig(
            detection_proposal="voltage",
            voltage_threshold=self.p.voltage_threshold,
            spatial_dedup_radius_um=(
                self.p.first_denoiser_spatial_dedup_radius or self.p.subtract_radius_um
            ),
            peak_sign=self.p.peak_sign,
            relative_peak_radius_um=self.p.relative_peak_radius_um,
            relative_peak_radius_samples=self.p.relative_peak_radius_samples,
            temporal_dedup_radius_samples=self.spike_length_samples,
            time_jitter=self.p.first_denoiser_temporal_jitter,
            thinning=self.first_denoiser_thinning,
            remove_exact_duplicates=self.p.remove_exact_duplicates,
            trough_priority=self.p.trough_priority,
            spatial_jitter_radius=self.p.first_denoiser_spatial_jitter,
        )
        rms = (
            self.p.first_denoiser_noise_snip_length_mul * self.waveform_cfg.length_ms()
        )
        sampling_cfg = replace(
            self.fit_sampling_cfg,
            residual_snip_ms=rms,
            residual_sampling_target_density=self.p.first_denoiser_noise_density,
        )
        return threshold_to_fit(
            pipeline=fit_pipeline,
            recording=self.recording,
            waveform_cfg=self.waveform_cfg,
            channel_index=self.b.sub_channel_index,
            threshold_cfg=threshold_cfg,
            featurization_cfg=FeaturizationConfig(
                do_tpca_denoise=False,
                do_enforce_decrease="no",
                save_input_voltages=False,
                save_input_waveforms=True,
                save_input_tpca_projs=False,
                save_amplitudes=False,
                do_localization=False,
                input_waveforms_name="",
            ),
            sampling_cfg=sampling_cfg,
            max_waveforms_fit=self.p.first_denoiser_max_waveforms_fit,
            n_residual_snips=self.p.first_denoiser_noise_snips,
            computation_cfg=computation_cfg,
            tmp_dir=tmp_dir,
        )
