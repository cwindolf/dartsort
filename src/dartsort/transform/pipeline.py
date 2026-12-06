"""A class which manages pipelines of denoisers and featurizers"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from spikeinterface.core import BaseRecording

from ..util.data_util import SpikeDataset
from ..util.internal_config import (
    ComputationConfig,
    FeaturizationConfig,
    WaveformConfig,
    WaveformKind,
)
from ..util.logging_util import get_logger
from ..util.py_util import ensure_path, panic
from ..util.waveform_util import assert_all_finite_in_probe
from .transform_base import BaseWaveformFeaturizer, BaseWaveformModule

logger = get_logger(__name__)


class WaveformPipeline(torch.nn.Module):
    """Pipelines of featurization nodes."""

    def __init__(
        self,
        transformers: Sequence[BaseWaveformModule],
        channel_index: torch.Tensor | None = None,
        kwargs_to_store=None,
        waveform_cfg=None,
        motion=None,
        sampling_frequency=30_000.0,
        save_all_features: bool = False,
    ):
        super().__init__()
        check_unique_feature_names(transformers)
        self.transformers: list[BaseWaveformModule] = torch.nn.ModuleList(transformers)  # type: ignore
        self.save_all_features = save_all_features
        self.kwargs_to_store = kwargs_to_store
        self.sampling_frequency = sampling_frequency
        self.waveform_cfg = waveform_cfg
        self.register_buffer("_device_tracker", torch.zeros((0,)))
        if channel_index is not None:
            self.register_buffer("channel_index", channel_index.clone())
        else:
            self.channel_index = None
        self.safe = False
        self.motion = motion

    @property
    def device(self):
        return self._device_tracker.device

    def __str__(self):
        tstr = ", ".join(t.__class__.__name__ for t in self.transformers)
        return f"{self.__class__.__name__}([{tstr}])"

    def __len__(self):
        return len(self.transformers)

    def __bool__(self):
        # if I am False, I return empty dicts always.
        return bool(len(self.transformers))

    def get_extra_state(self):
        extra_state = {}
        if self.kwargs_to_store is not None:
            extra_state["class_names_and_kwargs"] = self.kwargs_to_store
        if self.waveform_cfg is not None:
            extra_state["waveform_cfg"] = self.waveform_cfg
        if self.sampling_frequency is not None:
            extra_state["sampling_frequency"] = self.sampling_frequency
        if self.motion is not None:
            extra_state["motion"] = self.motion
        return extra_state

    def set_extra_state(self, state):
        # needed so that load_state_dict doesn't complain if there's
        # extra state in there.
        pass

    def spike_datasets(
        self,
        start_index: int | None = None,
        up_to_index: int | None = None,
        force_save: bool = False,
    ) -> list[SpikeDataset]:
        force_save = force_save or self.save_all_features
        datasets = []
        for tix, transformer in enumerate(self.transformers):
            if start_index is not None and tix < start_index:
                continue
            if tix == up_to_index:
                break
            if transformer.is_featurizer:
                assert isinstance(transformer, BaseWaveformFeaturizer)
                datasets.extend(transformer.spike_datasets(force_save=force_save))
        return datasets

    @classmethod
    def from_state_dict_pt(cls, geom, state_dict_pt, motion=None):
        """Load a pipeline from file."""
        state_dict = torch.load(state_dict_pt, weights_only=True)
        extra_state = state_dict.get("_extra_state", {})
        channel_index = state_dict["channel_index"]
        class_names_and_kwargs = extra_state.get("class_names_and_kwargs")
        waveform_cfg = extra_state.get("waveform_cfg")
        sampling_frequency = extra_state.get("sampling_frequency")
        motion = extra_state.get("motion", motion)
        if class_names_and_kwargs is None:
            raise ValueError(
                "Can't load a featurization pipeline from state dict if it "
                "wasn't initially created with from_config() or "
                "from_class_names_and_kwargs(). Instead, you can instantiate "
                "it the same way you originally did and use .load_state_dict() "
                "directly. (You may want to just use torch.save() and load()!)"
            )
        self = cls.from_class_names_and_kwargs(
            geom,
            channel_index,
            class_names_and_kwargs,
            waveform_cfg=waveform_cfg,
            sampling_frequency=sampling_frequency,
        )
        if motion is not None:
            self.attach_motion(motion)
        self.precompute()
        # strict=False is needed here, because some transformers don't have
        # parameters initialized until their pre-load hooks are called, and
        # the strict check happens before that...
        self.load_state_dict(state_dict, strict=False)
        return self

    @classmethod
    def from_class_names_and_kwargs(
        cls,
        geom,
        channel_index,
        class_names_and_kwargs,
        waveform_cfg: WaveformConfig | None,
        sampling_frequency: float = 30_000.0,
    ):
        """Construct a pipeline from a sequence of BaseWaveformModule class names and constructor arguments."""
        from .all_transformers import transformers_by_class_name

        # need to modify this dict, so don't mess with the original
        class_names_and_kwargs = deepcopy(class_names_and_kwargs)

        channel_index = torch.as_tensor(channel_index)
        geom = torch.as_tensor(geom)

        transformers = []
        for name, kwargs in class_names_and_kwargs:
            transformer_cls = transformers_by_class_name[name]
            pretrained_path = kwargs.pop("pretrained_path", None)
            if pretrained_path is not None:
                transformer = transformer_cls.load_from_pt(
                    pretrained_path=pretrained_path,
                    channel_index=channel_index,
                    geom=geom,
                    **{
                        "waveform_cfg": waveform_cfg,
                        "sampling_frequency": sampling_frequency,
                        **kwargs,
                    },  # ty: ignore[invalid-argument-type]
                )
            else:
                transformer = transformer_cls(
                    channel_index=channel_index,
                    geom=geom,
                    waveform_cfg=waveform_cfg,
                    sampling_frequency=sampling_frequency,
                    **kwargs,
                )
            transformers.append(transformer)

        return cls(
            transformers,
            channel_index=channel_index,
            kwargs_to_store=class_names_and_kwargs,
            waveform_cfg=waveform_cfg,
            sampling_frequency=sampling_frequency,
        )

    @classmethod
    def from_config(
        cls,
        *,
        featurization_cfg: FeaturizationConfig,
        waveform_cfg: WaveformConfig,
        recording=None,
        geom=None,
        channel_index=None,
        sampling_frequency: float,
    ):
        """Construct a pipeline based on configuration options."""
        if geom is None:
            from dartsort.util.waveform_util import make_channel_index

            assert recording is not None
            sampling_frequency = recording.sampling_frequency
            geom = torch.tensor(recording.get_channel_locations())
            channel_index = make_channel_index(
                geom, featurization_cfg.extract_radius, to_torch=True
            )
        else:
            assert recording is None
            assert channel_index is not None
        args = featurization_config_to_class_names_and_kwargs(
            featurization_cfg,
            waveform_cfg,
            sampling_frequency=sampling_frequency,
        )
        return cls.from_class_names_and_kwargs(
            geom=geom,
            channel_index=channel_index,
            class_names_and_kwargs=args,
            waveform_cfg=waveform_cfg,
            sampling_frequency=sampling_frequency,
        )

    def needs_precompute(self):
        return any(t.needs_precompute() for t in self.transformers)

    def needs_fit(
        self, start_index: int | None = None, up_to_index: int | None = None
    ) -> bool:
        return any(t.needs_fit() for t in self.transformers[start_index:up_to_index])

    def fit_from_disk_index(self) -> int | None:
        from_disk = [tix for tix, t in enumerate(self.transformers) if t.fits_from_disk]
        if not from_disk:
            return None
        assert len(from_disk) == 1, f"{self} has several fit-from-disk transformers."
        (tix,) = from_disk
        assert not self.needs_fit(start_index=tix + 1)
        return tix

    def fit_from_disk_input_pipeline(self) -> "WaveformPipeline":
        tix = self.fit_from_disk_index()
        assert tix is not None
        assert not self.needs_fit(up_to_index=tix)
        return WaveformPipeline(
            self.transformers[:tix],
            channel_index=self.channel_index,
            waveform_cfg=self.waveform_cfg,
            motion=self.motion,
            sampling_frequency=self.sampling_frequency,
            save_all_features=True,
        )

    def attach_motion(self, motion):
        for t in self.transformers:
            t.attach_motion(motion)

    def register_cpu_workers(self, workers: int):
        for t in self.transformers:
            t.register_cpu_workers(workers)

    def register_workers(self, n_workers: int):
        for t in self.transformers:
            t.register_workers(n_workers)

    def needs_residual(
        self, start_index: int | None = None, up_to_index: int | None = None
    ) -> bool:
        return any(t.needs_residual for t in self.transformers[start_index:up_to_index])

    def needs_more_features(
        self, start_index: int | None = None, up_to_index: int | None = None
    ) -> bool:
        return any(
            t.needs_more_features for t in self.transformers[start_index:up_to_index]
        )

    def forward(
        self,
        waveforms,
        *,
        up_to_index: int | None = None,
        start_index: int | None = None,
        **fixed_properties,
    ):
        """Run waveforms and fixed properties through pipeline, extracting features and denoising."""
        waveforms = torch.asarray(waveforms)
        fixed_properties = {k: torch.asarray(v) for k, v in fixed_properties.items()}
        assert waveforms.ndim == 3
        for v in fixed_properties.values():
            assert v.shape == () or v.shape[0] == waveforms.shape[0]

        features = fixed_properties.copy()
        features["waveforms"] = waveforms

        if not waveforms.shape[0]:
            return waveforms, features

        for tix, transformer in enumerate(self.transformers):
            if start_index is not None and tix < start_index:
                continue
            if tix == up_to_index:
                break
            if transformer.is_featurizer and transformer.is_denoiser:
                waveforms, new_features = transformer(**features)
                features.update(waveforms=waveforms, **new_features)
            elif transformer.is_featurizer:
                assert isinstance(transformer, BaseWaveformFeaturizer)
                features.update(transformer.transform(**features))
            elif transformer.is_denoiser:
                features["waveforms"] = waveforms = transformer(**features)

            if self.safe:
                assert_all_finite_in_probe(
                    waveforms,
                    features["channels"],
                    self.channel_index,
                    str(transformer),
                )

        return waveforms, features

    def fit(
        self,
        recording: BaseRecording,
        waveforms: torch.Tensor,
        computation_cfg: ComputationConfig,
        *,
        hdf5_filename: str | Path | None = None,
        save_fit_data: bool = False,
        **fixed_properties: torch.Tensor,
    ):
        """Fit my transformers in sequence, giving each the outputs of its predecessors.

        Stops before the fit-from-disk transformer (and there is at most one), if
        it's there. See fit_from_disk().
        """
        waveforms = torch.asarray(waveforms)
        fixed_properties = {k: torch.asarray(v) for k, v in fixed_properties.items()}
        assert waveforms.ndim == 3
        for v in fixed_properties.values():
            if torch.is_tensor(v):
                assert v.shape[0] == waveforms.shape[0]

        from_disk_index = self.fit_from_disk_index()
        if not self.needs_fit(up_to_index=from_disk_index):
            return

        features = fixed_properties.copy()
        features["waveforms"] = waveforms
        del waveforms

        if hdf5_filename is not None:
            hdf5_filename = ensure_path(hdf5_filename, strict=True)

        if self.safe:
            assert torch.is_tensor(features["waveforms"])
            assert_all_finite_in_probe(
                features["waveforms"], features["channels"], self.channel_index, "Init"
            )

        for tix, transformer in enumerate(self.transformers[:from_disk_index]):
            if transformer.needs_fit():
                transformer.train()
                try:
                    transformer.fit(
                        recording=recording,
                        computation_cfg=computation_cfg,
                        hdf5_filename=hdf5_filename,
                        pipeline=self,
                        save_fit_data=save_fit_data,
                        **features,
                    )
                except Exception as e:
                    raise ValueError(
                        f"Error fitting {transformer} at index {tix} of pipeline:\n{self}"
                        f"Features are: {list(features.keys())}"
                    ) from e
            transformer.eval()
            transformer.requires_grad_(False)

            # if we're done already, stop before denoising
            if not self.needs_fit(up_to_index=from_disk_index):
                break

            if transformer.is_featurizer and transformer.is_denoiser:
                waveforms, new_features = transformer(**features)
                if "waveforms" in new_features:
                    if new_features.pop("waveforms") is not waveforms:
                        raise AssertionError()
                features.update(waveforms=waveforms, **new_features)
            elif transformer.is_featurizer and transformer.featurize_in_fit:
                assert isinstance(transformer, BaseWaveformFeaturizer)
                features.update(transformer.transform(**features))
            elif transformer.is_denoiser:
                features["waveforms"] = transformer(**features)

            if self.safe:
                assert torch.is_tensor(features["waveforms"])
                this = str(type(transformer).__name__)
                prev = ">".join(str(type(t).__name__) for t in self.transformers[:tix])
                assert_all_finite_in_probe(
                    features["waveforms"],
                    features["channels"],
                    self.channel_index,
                    f"({tix}): {this} <- [{prev}]",
                )

        assert not features["waveforms"].requires_grad
        assert not self.needs_fit(up_to_index=from_disk_index)

    def fit_from_disk(
        self,
        recording: BaseRecording,
        *,
        hdf5_filename: Path,
        computation_cfg: ComputationConfig,
        save_fit_data: bool = False,
    ):
        tix = self.fit_from_disk_index()
        assert tix is not None
        assert not self.needs_fit(up_to_index=tix)
        transformer = self.transformers[tix]
        transformer.train()
        try:
            transformer.fit_from_disk(
                recording=recording,
                hdf5_filename=hdf5_filename,
                pipeline=self,
                computation_cfg=computation_cfg,
                save_fit_data=save_fit_data,
            )
        except Exception as e:
            raise ValueError(
                f"Error fitting {transformer} from disk at index {tix} of pipeline:\n{self}"
            ) from e
        transformer.eval()
        transformer.requires_grad_(False)
        assert not self.needs_fit()

    def precompute(self):
        """Give my transformers the chance to precompute stuff."""
        for transformer in self.transformers:
            transformer.precompute()
        for tf in self.transformers:
            if tf.needs_precompute():
                raise ValueError(f"Precompute didn't stick in transformer {tf}.")

    def __iter__(self):
        return iter(self.transformers)

    def get_transformer(self, transformer_name):
        for t in self.transformers:
            if t.name == transformer_name:
                return t
        return None


def check_unique_feature_names(transformers):
    fnames = []
    for f in transformers:
        if f.is_featurizer:
            if f.is_multi:
                fnames.extend(f.name)
            else:
                fnames.append(f.name)
    if not len(fnames) == len(set(fnames)):
        raise ValueError("Featurizer name collision in a WaveformPipeline")


def check_unique_feature_names_across(pipelines: "Mapping[str, WaveformPipeline]"):
    """Pipelines write to a shared h5, so their dataset names must not collide."""
    seen: dict[str, str] = {}
    for kind, pipeline in pipelines.items():
        for ds in pipeline.spike_datasets():
            if ds.name in seen:
                raise ValueError(
                    f"Feature name collision: {ds.name} is written by both the "
                    f"{seen[ds.name]} and {kind} featurization pipelines."
                )
            seen[ds.name] = kind


def split_featurization_cfg_for_denoised_features(
    featurization_cfg: FeaturizationConfig,
    localization: bool = False,
    amplitudes: bool = False,
) -> dict[WaveformKind, FeaturizationConfig]:
    fc = featurization_cfg
    do_feats = not (fc.skip or fc.denoise_only)
    localization &= do_feats and (fc.do_localization or fc.additional_com_localization)
    amplitudes &= do_feats and _saves_amplitudes(fc)
    if not (localization or amplitudes):
        return {"collisioncleaned": featurization_cfg}

    loc_off = dict(do_localization=False, additional_com_localization=False)
    amp_off = dict(
        save_amplitudes=False,
        save_amplitude_vectors=False,
        save_all_amplitudes=False,
        output_amplitude_vectors="none",
    )
    collisioncleaned_kw = {}
    denoised_kw = {}
    (collisioncleaned_kw if localization else denoised_kw).update(loc_off)
    (collisioncleaned_kw if amplitudes else denoised_kw).update(amp_off)

    collisioncleaned_cfg = replace(featurization_cfg, **collisioncleaned_kw)
    denoised_cfg = replace(
        featurization_cfg,
        do_nn_denoise=False,
        do_tpca_denoise=False,
        save_input_voltages=False,
        save_input_waveforms=False,
        save_input_tpca_projs=False,
        compute_input_tpca_projs_regardless=False,
        save_output_waveforms=False,
        save_output_tpca_projs=False,
        save_collidedness=False,
        learn_cleaned_tpca_basis=False,
        vq_proposal_filters=0,
        use_gmm_classifier=False,
        fit_disabled_whitener=False,
        whiten_cfg=None,
        **denoised_kw,
    )
    return {"collisioncleaned": collisioncleaned_cfg, "denoised": denoised_cfg}


def proposal_class_names_and_kwargs(
    featurization_cfg: FeaturizationConfig, input_tpca_slice: slice | None
):
    fc = featurization_cfg
    class_names_and_kwargs = []
    if fc.learn_cleaned_tpca_basis:
        class_names_and_kwargs.append(
            (
                "BaseTemporalPCA",
                {
                    "rank": fc.tpca_rank,
                    "name_prefix": fc.input_waveforms_name,
                    "centered": False,
                    "max_waveforms": fc.tpca_max_waveforms,
                    "fit_radius": fc.tpca_fit_radius,
                    "temporal_slice": input_tpca_slice,
                },
            )
        )
    if fc.vq_proposal_filters:
        class_names_and_kwargs.append(
            (
                "VQMatchedFilter",
                {
                    "n_filters": fc.vq_proposal_filters,
                    "name_prefix": fc.input_waveforms_name,
                    "max_waveforms": fc.tpca_max_waveforms,
                    "fit_radius": fc.tpca_fit_radius,
                    "temporal_slice": input_tpca_slice,
                },
            )
        )
    return class_names_and_kwargs


def featurization_config_to_class_names_and_kwargs(
    featurization_cfg: FeaturizationConfig,
    waveform_cfg: WaveformConfig,
    sampling_frequency: float,
):
    """Convert this config into a list of waveform transformer classes and arguments

    Used by WaveformPipeline.from_config(...) to construct WaveformPipelines
    from FeaturizationConfig objects.
    """
    fc = featurization_cfg
    input_tpca_slice = None
    if fc.input_tpca_waveform_cfg is not None:
        input_tpca_slice = fc.input_tpca_waveform_cfg.relative_slice(
            waveform_cfg, sampling_frequency
        )
    if fc.skip:
        return proposal_class_names_and_kwargs(fc, input_tpca_slice)

    class_names_and_kwargs = []
    do_feats = not fc.denoise_only

    if do_feats and fc.save_input_voltages:
        class_names_and_kwargs.append(
            ("Voltage", {"name_prefix": fc.input_waveforms_name})
        )
    if do_feats and fc.save_collidedness:
        class_names_and_kwargs.append(("FixedProperty", {"name": "collidedness"}))
    if fc.save_input_waveforms:
        class_names_and_kwargs.append(
            ("Waveform", {"name_prefix": fc.input_waveforms_name})
        )
    class_names_and_kwargs.extend(proposal_class_names_and_kwargs(fc, input_tpca_slice))

    if fc.fit_disabled_whitener:
        assert fc.whiten_cfg is not None
        class_names_and_kwargs.append(
            ("WaveformWhitener", {"disabled": True, "whiten_cfg": fc.whiten_cfg})
        )

    will_localize_or_amplitude = _will_localize_or_amplitude(fc)
    early_stack = (
        will_localize_or_amplitude
        and fc.singlechan_denoised_amplitudes_and_localizations
    )
    if early_stack:
        loc_kw = _add_localization_and_ampvec(featurization_cfg)
        class_names_and_kwargs.append(
            (
                "Passthrough",
                {"name": "loc_passthrough", "class_names_and_kwargs": loc_kw},
            )
        )

    # logic for picking an efficient combo of tpcas and nn denoisers
    class_names_and_kwargs.extend(
        _add_tpca_and_nn(featurization_cfg, waveform_cfg, sampling_frequency)
    )

    if fc.do_enforce_decrease == "yes":
        class_names_and_kwargs.append(("EnforceDecrease", {}))
    if fc.save_output_waveforms:
        class_names_and_kwargs.append(
            ("Waveform", {"name_prefix": fc.output_waveforms_name})
        )

    if fc.save_output_tpca_projs:
        class_names_and_kwargs.append(
            (
                "TemporalPCAFeaturizer",
                {
                    "rank": fc.tpca_rank,
                    "name_prefix": fc.output_waveforms_name,
                    "centered": fc.tpca_centered,
                    "fit_radius": fc.tpca_fit_radius,
                },
            )
        )

    # logic for grabbing localizations and amplitude vectors
    if will_localize_or_amplitude and not early_stack:
        class_names_and_kwargs.extend(_add_localization_and_ampvec(featurization_cfg))

    if fc.use_gmm_classifier:
        assert fc.gmm_refinement_cfg is not None
        if fc.gmm_refinement_cfg.refinement_strategy == "forward":
            classifier_class_name = "ForwardMixtureModelTransformer"
        elif fc.gmm_refinement_cfg.refinement_strategy == "tmm":
            classifier_class_name = "TruncatedMixtureModelTransformer"
        else:
            panic(fc.gmm_refinement_cfg.refinement_strategy)
        class_names_and_kwargs.append(
            (
                classifier_class_name,
                {
                    "clustering_cfg": fc.pre_gmm_clustering_cfg,
                    "clustering_features_cfg": fc.gmm_clustering_features_cfg,
                    "pre_gmm_refinement_cfgs": fc.pre_gmm_refinement_cfgs,
                    "gmm_refinement_cfg": fc.gmm_refinement_cfg,
                },
            )
        )

    return class_names_and_kwargs


def _add_tpca_and_nn(fc, wc, fs):
    do_feats = not fc.denoise_only
    more = []

    # now, if there's no downstream waveform feature or output tpca feature,
    # we can combine the tpca featurization and denoising into one step
    # it's not exactly equivalent, since the denoiser would have run on the full
    # time length, but it's close enough
    need_input_tpca_projs = (
        fc.compute_input_tpca_projs_regardless or fc.save_input_tpca_projs
    )
    combine = (
        do_feats
        and need_input_tpca_projs
        and not (
            fc.do_nn_denoise or fc.save_output_waveforms or fc.save_output_tpca_projs
        )
    )
    if combine or (do_feats and need_input_tpca_projs):
        tslice = fc.input_tpca_waveform_cfg.relative_slice(wc, fs)
        more.append(
            (
                "TemporalPCA",
                {
                    "rank": fc.tpca_rank,
                    "name_prefix": fc.input_waveforms_name,
                    "centered": fc.tpca_centered,
                    "temporal_slice": tslice,
                    "max_waveforms": fc.tpca_max_waveforms,
                    "fit_radius": fc.tpca_fit_radius,
                    "save_feature": fc.save_input_tpca_projs,
                },
            )
        )

    if combine:
        # that was it, all in one as discussed above.
        return more

    tpca_in_nn = fc.do_tpca_denoise and fc.tpca_denoise_fit == "during_nn_training"
    if tpca_in_nn and not (
        fc.do_nn_denoise
        and fc.nn_denoiser_class_name == "Decollider"
        and fc.nn_denoiser_pretrained_path is None
    ):
        raise ValueError(
            "tpca_denoise_fit='during_nn_training' needs a Decollider which is "
            "trained here (not pretrained). Use tpca_denoise_fit='peeling' otherwise."
        )

    if fc.do_nn_denoise:
        nn_kwargs = {
            "pretrained_path": fc.nn_denoiser_pretrained_path,
            "n_epochs": fc.nn_denoiser_train_epochs,
            "epoch_size": fc.nn_denoiser_epoch_size,
        }
        if fc.nn_denoiser_class_name == "Decollider":
            nn_kwargs["score_radius_um"] = fc.score_filter_radius_um or None
        if tpca_in_nn:
            nn_kwargs.update(
                tpca_denoiser_rank=fc.tpca_rank,
                tpca_denoiser_fit_radius=fc.tpca_fit_radius,
                tpca_denoiser_centered=fc.tpca_centered,
                tpca_denoiser_max_waveforms=fc.tpca_max_waveforms,
            )
        nn_kwargs.update(fc.nn_denoiser_extra_kwargs or {})
        more.append((fc.nn_denoiser_class_name, nn_kwargs))
    if fc.do_tpca_denoise and not tpca_in_nn:
        more.append(
            (
                "TemporalPCADenoiser",
                {
                    "rank": fc.tpca_rank,
                    "fit_radius": fc.tpca_fit_radius,
                    "centered": fc.tpca_centered,
                    "max_waveforms": fc.tpca_max_waveforms,
                },
            )
        )

    return more


def _saves_amplitudes(fc: FeaturizationConfig):
    return fc.save_amplitudes or fc.save_amplitude_vectors or fc.save_all_amplitudes


def _will_localize_or_amplitude(fc: FeaturizationConfig):
    if fc.output_amplitude_vectors != "none":
        return True
    return (not fc.denoise_only) and (fc.do_localization or _saves_amplitudes(fc))


def _add_localization_and_ampvec(fc: FeaturizationConfig):
    do_feats = not fc.denoise_only
    more = []

    if fc.singlechan_denoised_amplitudes_and_localizations:
        more.append(("SingleChannelWaveformDenoiser", {}))

    do_ptp_amp = do_feats and fc.save_amplitudes
    need_vec = fc.save_amplitude_vectors or (
        fc.do_localization and not fc.nn_localization
    )
    do_peak_vec = do_feats and need_vec and (fc.localization_amplitude_type == "peak")
    do_ptp_vec = do_feats and need_vec and (fc.localization_amplitude_type == "ptp")
    do_peak_vec |= fc.output_amplitude_vectors == "peak"
    do_ptp_vec |= fc.output_amplitude_vectors == "ptp"
    do_logptt = do_feats and fc.save_all_amplitudes
    do_any_amp = do_peak_vec or do_ptp_vec or do_ptp_amp or do_logptt
    if do_any_amp or (do_feats and fc.save_all_amplitudes):
        more.append(
            (
                "AmplitudeFeatures",
                {
                    "name_prefix": fc.output_waveforms_name,
                    "ptp_max_amplitude": do_ptp_amp or fc.save_all_amplitudes,
                    "peak_amplitude_vectors": do_peak_vec or fc.save_all_amplitudes,
                    "ptp_amplitude_vectors": do_ptp_vec or fc.save_all_amplitudes,
                    "log_peak_to_trough": do_logptt or fc.save_all_amplitudes,
                },
            )
        )

    if (fc.do_enforce_decrease == "loc_only") and (fc.do_localization and do_feats):
        more.append(("EnforceDecrease", {}))

    if do_feats and fc.do_localization and fc.nn_localization:
        more.append(
            (
                "AmortizedLocalization",
                {
                    "amplitude_kind": fc.localization_amplitude_type,
                    "localization_model": fc.localization_model,
                    "radius": fc.localization_radius,
                    "decay_power": fc.localization_decay_power,
                },
            )
        )
    if do_feats and fc.additional_com_localization:
        more.append(
            (
                "Localization",
                {
                    "amplitude_kind": fc.localization_amplitude_type,
                    "localization_model": "com",
                    "radius": fc.localization_radius,
                    "name": "com_localizations",
                },
            )
        )

    return more
