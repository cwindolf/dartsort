import warnings
import zipfile
from collections import namedtuple
from collections.abc import Generator, Sequence
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal, Self, cast

import h5py
import numba
import numpy as np
import torch
from spikeinterface.core import (
    BaseRecording,
    BaseSorting,
    NumpySorting,
    SortingAnalyzer,
    create_sorting_analyzer,
    get_random_data_chunks,
)
from spikeinterface.core.sparsity import estimate_sparsity

from ..detect import detect_and_deduplicate
from .internal_config import (
    ComputationConfig,
    InterpolationParams,
    TemplateConfig,
    TemplateMergeConfig,
    WaveformConfig,
    WaveformKind,
    default_clustering_features_cfg,
    default_waveform_cfg,
)
from .logging_util import get_logger, progbar

if TYPE_CHECKING:
    from pynapple import TsGroup

    from ..clustering.mixture import Scores
    from ..templates.templates import TemplateData
    from .motion import MotionInfo
from itertools import pairwise

from .job_util import ensure_computation_config
from .py_util import ensure_path, panic, relative_to_walk_up
from .waveform_util import make_channel_index

logger = get_logger(__name__)
_lock = Lock()

# this is a data type used in the peeling code to store info about
# the datasets which are being computed
# the featurizers in transform/ have a .spike_dataset property of this type
SpikeDataset = namedtuple("SpikeDataset", ["name", "shape_per_spike", "dtype"])


class DARTsortSorting:
    """Class which holds spike times, channels, and labels

    This class holds our algorithm state.
    Initially the sorter doesn't have unit labels, so these are optional.
    Export me to a SpikeInterface NumpySorting with .to_numpy_sorting()

    When you instantiate this with from_peeling_hdf5, if the
    flag load_simple_features is True (default), then additional
    features of spikes will be loaded into memory -- like localizations,
    which you can access like `sorting.point_source_localizations[...]`.
    """

    def __init__(
        self,
        *,
        times_samples: np.ndarray,
        channels: np.ndarray,
        labels: np.ndarray | None,
        parent_h5_path: str | Path | None = None,
        sampling_frequency: float = 30000.0,
        persistent_features: dict[str, np.ndarray] | None = None,
        ephemeral_features: dict[str, np.ndarray] | None = None,
    ):
        """Construct a DARTsortSorting directly from times, channels, labels, et cetera.

        It's more common to construct from an HDF5 file with .from_peeling_hdf5() or from
        a .npz with .load().

        persistent_features must already be datasets in parent_h5_path.
        """
        self.n_spikes = times_samples.shape[0]
        if parent_h5_path is not None:
            parent_h5_path = ensure_path(parent_h5_path)
        self.parent_h5_path = parent_h5_path
        self.sampling_frequency = float(sampling_frequency)

        assert times_samples.dtype.kind == "i"
        self.times_samples = times_samples
        assert channels.dtype.kind == "i"
        assert channels.shape == (self.n_spikes,)
        self.channels = channels
        if labels is not None:
            assert labels.shape == (self.n_spikes,)
            assert labels.dtype.kind == "i"
        self.labels = labels

        self._persistent_features: dict[str, np.ndarray] = {}
        self._ephemeral_features: dict[str, np.ndarray] = {}

        if persistent_features is not None:
            for k, v in persistent_features.items():
                check_shape = not self._no_check_needed(k)
                self._register_persistent_feature(
                    k, v, check_shape=check_shape, try_insert=False
                )

        if ephemeral_features is not None:
            for k, v in ephemeral_features.items():
                check_shape = not self._no_check_needed(k)
                if k in self._persistent_features:
                    assert np.array_equal(v, self._persistent_features[k])
                    assert hasattr(self, k)
                    continue
                self.add_ephemeral_feature(k, v, check_shape=check_shape)

    def unload(self) -> Self:
        if self.get_mask_indices() is not None:
            raise ValueError("Unload with a mask not implemented.")
        return self.__class__(
            times_samples=self.times_samples,
            channels=self.channels,
            labels=self.labels,
            parent_h5_path=self.parent_h5_path,
            sampling_frequency=self.sampling_frequency,
        )

    @property
    def unit_ids(self) -> np.ndarray:
        if self.labels is None:
            return np.array([], dtype=np.int64)
        u, _, _ = pos_int_unique_and_counts(self.labels)
        return u

    @property
    def n_units(self) -> int:
        return self.unit_ids.shape[0]

    @property
    def spike_feature_dict(self) -> dict[str, np.ndarray]:
        d = self._ephemeral_features | self._persistent_features
        d = {k: v for k, v in d.items() if not self._no_check_needed(k)}
        d["times_samples"] = self.times_samples
        d["channels"] = self.channels
        if self.labels is not None:
            d["labels"] = self.labels
        return d

    def to_numpy_sorting(
        self, drop_doubles: bool = False, return_kept_indices: bool = False
    ) -> NumpySorting:
        """Clean up and produce a spikeinterface NumpySorting object."""
        if drop_doubles:
            self = self.drop_doubles()  # noqa: PLW0642
        assert self.labels is not None
        st = self.drop_missing()
        assert st.labels is not None
        is_sorted = count_not_sorted(st.times_samples) == 0
        if is_sorted:
            order = slice(None)
            labels = st.labels
        else:
            order = np.argsort(st.times_samples, kind="stable")
            labels = st.labels[order]
        numpy_sorting = NumpySorting.from_samples_and_labels(
            samples_list=st.times_samples[order],
            labels_list=labels,
            sampling_frequency=st.sampling_frequency,
        )
        numpy_sorting._compute_and_cache_spike_vector()
        if return_kept_indices:
            m = st.get_mask_indices()
            assert m is not None
            kept_indices = m.copy() if isinstance(order, slice) else m[order]
            assert np.array_equal(self.labels[kept_indices], labels)
            return numpy_sorting, kept_indices  # type: ignore
        return numpy_sorting

    def to_pandas(self, include_1d_features=True, extract_location_if_possible=True):
        """Export to pandas DataFrame with some per-spike features."""
        from pandas import DataFrame

        data = {
            "times_samples": self.times_samples,
            "channels": self.channels,
            "labels": self.labels,
        }
        _pnames = list(self._persistent_features.keys())
        fnames = _pnames + list(self._ephemeral_features.keys())
        if include_1d_features:
            for k in fnames:
                v = getattr(self, k)
                if v.shape == self.channels.shape:
                    data[k] = v
        if extract_location_if_possible:
            locfns = [fn for fn in fnames if "localizations" in fn]
            extract_location_if_possible = len(locfns) == 1
        if extract_location_if_possible:
            locfn = next(fn for fn in fnames if "localizations" in fn)
            locs = getattr(self, locfn)
            # naming like IBL DANDI.
            data["relative_depth"] = np.ascontiguousarray(locs[:, 2])
            data["relative_x"] = np.ascontiguousarray(locs[:, 0])
        return DataFrame(data=data)

    def to_tsgroup(
        self,
        metadata: dict | None = None,
        add_feature_mean_metadata: bool = True,
        weight_key="soft_assignment_weight",
    ) -> "TsGroup":
        """Export to pynapple.TsGroup.

        If there is a weight_key feature, this will produce
        a TsGroup with Tsd entries. Else, regular Ts.
        """
        from pynapple.core.ts_group import Ts, Tsd, TsGroup

        assert self.labels is not None

        if add_feature_mean_metadata:
            df = self.to_pandas()
            float_columns = [k for k in df if df[k].dtype.kind == "f"]
            df = df[["labels", *float_columns]]
            means = df.groupby("labels").mean()
            means = means[means.index >= 0]
            renamer = {k: "mean_" + str(k) for k in means}
            means = means.rename(columns=renamer)
            if metadata is None:
                metadata = means
            else:
                metadata = means | metadata

        # need to be sorted here
        w = getattr(self, weight_key, None)
        trains = {}
        reorder = np.argsort(self.times_samples, kind="stable")
        t_s = self.times_seconds
        t_s_reorder = t_s[reorder]
        l_reorder = self.labels[reorder]
        if w is not None:
            w = w[reorder]
        for unit_id in progbar(self.unit_ids, desc="TsGroup"):
            inu = np.flatnonzero(l_reorder == unit_id)
            ut = t_s_reorder[inu]
            if w is None:
                trains[unit_id] = Ts(t=ut)
            else:
                uw = w[inu]
                trains[unit_id] = Tsd(t=ut, d=uw)
        return TsGroup(trains, metadata=metadata)

    def to_sorting_analyzer(
        self,
        recording: BaseRecording,
        template_data: "TemplateData | None" = None,
        template_cfg: TemplateConfig | None = None,
        motion: "MotionInfo | None" = None,
        drop_doubles: bool = False,
        compute_extensions: Sequence[str] | None = (
            "random_spikes",
            "waveforms",
            "correlograms",
        ),
        compute_extensions_if_templates: Sequence[str] | None = ("spike_amplitudes",),
        estimate_si_sparsity: bool = True,
        compute_template_similarity: bool = True,
        features_cfg=default_clustering_features_cfg,
    ) -> SortingAnalyzer:
        """Export dartsort's internal data to a SortingAnalyzer

        This will first call to_numpy_sorting() and then register some of the sorting's
        features as extensions for the analyzer.

        If template_data is supplied, a templates extension will be registered. Or, you
        can supply template_cfg and motion to compute that.

        The implementation is based on SpikeInterface's `read_kilosort_as_analyzer()`,
        thanks to Chris Halcrow for that.

        The return value here can be passed into SpikeInterface's Phy export machine
        `export_to_phy()`.

        TODO: This doesn't handle gain_to_uV... should I not be doing my own amps here?

        Parameters
        ----------
        recording : BaseRecording
        template_data : TemplateData | None, optional
            Templates to register with SortingAnalyzer as the templates
            extension
        template_cfg : TemplateConfig | None, optional
            If template_data is not supplied but this is (together with motion),
            templates will be estimated using dartsort machinery
        motion: MotionInfo | None, optional
        drop_doubles : bool
            Call .drop_doubles(). This will probably do nothing if the sorting had
            dedup_ms > 0 in the parameters.
        compute_extensions : Sequence[str] | None
            Extra analyzer extensions to compute. The default set is what's needed for
            SpikeInterface's `export_to_phy()` to run. These are included here because
            SpikeInterface is picky about extension order and will evict the template
            extension if some of these are computed after the templates, which would then
            cause the Phy export to fail.
        features_cfg : ClusteringFeaturesConfig
            Stores attribute dataset names

        Returns
        -------
        analyzer : SortingAnalyzer
        """
        from spikeinterface.core import ComputeTemplates
        from spikeinterface.postprocessing import (
            ComputeSpikeLocations,
            ComputeTemplateSimilarity,
            ComputeUnitLocations,
        )

        sorting, kept_indices = self.to_numpy_sorting(
            drop_doubles=drop_doubles, return_kept_indices=True
        )  # type: ignore

        if template_data is None and template_cfg is not None:
            from ..templates.postprocess_util import estimate_template_library

            _, template_data = estimate_template_library(
                recording=recording,
                sorting=self,
                motion=motion,
                template_cfg=template_cfg,
            )

        # if we have templates, use them to derive sparsity and skip the spikeinterface stuff
        main_channel_indices = None
        if template_data is not None:
            chan_td = template_data
            if np.unique(template_data.unit_ids).size < template_data.unit_ids.size:
                chan_td = template_data.coarsen()

            unit_ids = np.asarray(sorting.unit_ids)
            assert np.isin(unit_ids, chan_td.unit_ids).all()

            channel_locations = recording.get_channel_locations()
            if chan_td.registered_geom is None:
                template_geom = channel_locations
            else:
                template_geom = chan_td.registered_geom

            template_ix = np.full(chan_td.unit_ids.max() + 1, -1)
            template_ix[chan_td.unit_ids] = np.arange(chan_td.unit_ids.size)
            main_pos = template_geom[chan_td.main_channels()[template_ix[unit_ids]]]
            dist = np.linalg.norm(main_pos[:, None] - channel_locations[None], axis=2)
            main_channel_indices = dist.argmin(axis=1)

        if estimate_si_sparsity:
            sparsity = estimate_sparsity(
                sorting, recording, main_channel_indices=main_channel_indices
            )
        else:
            sparsity = None
        analyzer = create_sorting_analyzer(
            sorting=sorting,
            recording=recording,
            main_channel_indices=main_channel_indices,
            sparsity=sparsity,
            sparse=estimate_si_sparsity,
            return_in_uV=False,
        )

        for ext in compute_extensions or []:
            analyzer.compute_one_extension(ext)

        loc_name = features_cfg.localizations_dataset_name
        if (locs := self.localizations_as_structured_array(loc_name)) is not None:
            locs = locs[kept_indices]
            loc_ext = ComputeSpikeLocations(analyzer)
            loc_ext.data = {"spike_locations": locs}
            loc_ext.params = {}
            loc_ext.run_info = {"run_completed": True}
            analyzer.extensions["spike_locations"] = loc_ext

        if template_data is not None:
            td_ext = ComputeTemplates(analyzer)
            s_before = template_data.trough_offset_samples
            s_after = template_data.spike_length_samples - s_before
            ms_per_sample = 1000.0 / self.sampling_frequency

            td_ext.data = {"average": template_data.templates}
            td_ext.params = {
                "operators": ["average"],
                "ms_before": s_before * ms_per_sample,
                "ms_after": s_after * ms_per_sample,
                "peak_sign": "both",
            }
            td_ext.run_info = {"run_completed": True}
            analyzer.extensions["templates"] = td_ext

            uloc_ext = ComputeUnitLocations(analyzer)
            uloc_ext.params = {"method": "monopolar_triangulation"}
            # turns out they don't want a structured array in this extension
            ulocs = template_data.template_locations()
            uloc_ext.data = {"unit_locations": ulocs}
            uloc_ext.run_info = {"run_completed": True}
            analyzer.extensions["unit_locations"] = uloc_ext

        if compute_template_similarity and template_data is not None:
            from ..clustering.agglomerate import template_distances

            dist_res = template_distances(
                sorting=self,
                template_data=template_data,
                template_merge_cfg=TemplateMergeConfig(),
                motion=motion,
            )
            sim = np.clip(1.0 - dist_res.distances, a_min=0.0, a_max=1.0)
            tsim_ext = ComputeTemplateSimilarity(analyzer)
            tsim_ext.data = {"similarity": sim}
            tsim_ext.params = {"method": "dartsort"}
            tsim_ext.run_info = {"run_completed": True}
            analyzer.extensions["template_similarity"] = tsim_ext

        if template_data is not None:
            for ext in compute_extensions_if_templates or []:
                analyzer.compute_one_extension(ext)

        return analyzer

    def localizations_as_structured_array(
        self, property_name="point_source_localizations"
    ) -> np.ndarray | None:
        locs = getattr(self, property_name, None)
        if locs is None:
            return None

        return si_structured_localizations_array(locs)

    def permute_labels(self, seed=0) -> Self:
        assert self.labels is not None
        rg = np.random.default_rng(seed)
        return self.ephemeral_replace(labels=rg.permutation(self.labels))

    def copy(self) -> Self:
        """Shallow copy. Doesn't copy data, but copies references and internal state."""
        other = copy(self)
        other._ephemeral_features = self._ephemeral_features.copy()
        other._persistent_features = self._persistent_features.copy()
        return other

    def ephemeral_replace(
        self, *, check_shapes=True, **new_features: np.ndarray
    ) -> Self:
        """Return a shallow copy of self with certain datasets/features replaced by new_features."""
        other = self.copy()
        for k, v in new_features.items():
            if k in ("times_samples", "channels", "labels"):
                if check_shapes:
                    other._check_shape(k, v)
                setattr(other, k, v)
            else:
                check = check_shapes and not self._no_check_needed(k)
                other.add_ephemeral_feature(k, v, check_shape=check, overwrite=True)
        return other

    def has_persistent_labels(self) -> bool:
        """Are my .labels those from the hdf5 file?"""
        if self.parent_h5_path is None:
            return False
        if self.labels is None:
            return False
        if "labels" in self._ephemeral_features:
            assert "labels" not in self._persistent_features
            return False
        try:
            return np.array_equal(self.labels, self.load_dataset("labels"))
        except KeyError:
            return False

    # interface for setting features

    def __getattr__(self, name: str) -> np.ndarray:
        if "_ephemeral_features" in self.__dict__:
            if name in self._ephemeral_features:
                return self._ephemeral_features[name]
        if "_persistent_features" in self.__dict__:
            if name in self._persistent_features:
                return self._persistent_features[name]
        if "parent_h5_path" in self.__dict__ and self.parent_h5_path is not None:
            # could be racey. re-check if another thread loaded this.
            with _lock:
                if "_persistent_features" in self.__dict__:
                    if name in self._persistent_features:
                        return self._persistent_features[name]
                if self.has_dataset(name):
                    feature = self.load_dataset(name)
                    if self.get_mask_indices() is None:
                        self._register_persistent_feature(
                            name, feature, try_insert=False
                        )
                    else:
                        self.add_ephemeral_feature(name, feature)
                    return feature
        raise AttributeError

    def add_ephemeral_feature(
        self,
        feature_name: str,
        feature: np.ndarray,
        check_shape: bool | None = None,
        overwrite=False,
    ):
        """
        Ephemeral features are accessible as properties and persisted to/from .npz,
        but not saved in the .h5.
        """
        if check_shape is None:
            check_shape = not self._no_check_needed(feature_name)
        if check_shape:
            self._check_shape(feature_name, feature)

        already_attr = (
            feature_name in self._ephemeral_features
            or feature_name in self._persistent_features
            or feature_name in self.__dict__
        )
        if already_attr and not overwrite:
            raise ValueError(
                f"Can't add feature {feature_name}, since it already exists."
            )
        logger.dartsortverbose(
            "Attach ephemeral feature %s with shape %s.", feature_name, feature.shape
        )
        self._ephemeral_features[feature_name] = feature

    def remove_ephemeral_feature(self, feature_name: str):
        assert feature_name in self._ephemeral_features
        logger.dartsortverbose("Remove ephemeral feature %s.", feature_name)
        del self._ephemeral_features[feature_name]

    def unload_persistent_feature(self, feature_name: str):
        assert feature_name in self._persistent_features
        del self._persistent_features[feature_name]

    def add_feature(
        self,
        feature_name: str,
        feature: np.ndarray,
        check_shape: bool | None = None,
    ):
        """Try to save a feature to h5, else register as ephemeral."""
        if self.parent_h5_path is None:
            self.add_ephemeral_feature(feature_name, feature, check_shape)
        else:
            self._register_persistent_feature(feature_name, feature, check_shape)

    def remove_feature(self, feature_name: str):
        if feature_name in self._persistent_features:
            self.unload_persistent_feature(feature_name)
        elif feature_name in self._ephemeral_features:
            self.remove_ephemeral_feature(feature_name)
        else:
            raise ValueError(f"Sorting doesn't have {feature_name}.")

    def _register_persistent_feature(
        self,
        feature_name: str,
        feature: np.ndarray,
        check_shape: bool | None = None,
        try_insert: bool = True,
    ):
        """Persistent features are written to the h5."""
        if self.parent_h5_path is None:
            raise ValueError(
                f"Can't register persistent feature {feature_name}, because "
                f"there is no .hdf5 file.",
            )
        if check_shape is None:
            check_shape = not self._no_check_needed(feature_name)
        if check_shape:
            self._check_shape(feature_name, feature)
        if feature_name in self._persistent_features:
            raise ValueError(f"Persistent feature {feature_name} already exists.")
        if feature_name in self._ephemeral_features:
            raise ValueError(
                f"Persistent feature {feature_name} was already ephemeral?"
            )
        self._persistent_features[feature_name] = feature

        if not try_insert:
            return
        if self.get_mask_indices() is not None:
            raise ValueError("Can't write to the h5 with a mask.")

        try:
            with h5py.File(
                self.parent_h5_path, "r+", libver="latest", locking=False
            ) as h5:
                if feature_name not in h5:
                    h5.create_dataset(feature_name, data=feature)
        except FileNotFoundError:
            logger.warning(
                f"Sorting's parent h5 file {self.parent_h5_path} is gone when "
                f"registering persistent feature {feature_name}. Will continue, "
                "but this sorting won't persist correctly.",
                stacklevel=3,
            )

    # save / load

    def load_persistent_features(
        self,
        times_samples_dataset="times_samples",
        channels_dataset="channels",
        labels_dataset="labels",
        load_feature_names: Sequence[str] | None = None,
        load_simple_features=True,
        load_all_features=False,
        allow_missing=False,
    ):
        if load_feature_names is not None:
            load_feature_names = [str(fn) for fn in load_feature_names]
        logger.dartsortdebug(
            "Load features %s from %s", load_feature_names, self.parent_h5_path
        )
        n = self.n_spikes
        already_loaded = [
            times_samples_dataset,
            channels_dataset,
            labels_dataset,
            "sampling_frequency",
        ]
        already_loaded.extend(self._persistent_features.keys())
        already_loaded = set(already_loaded)

        with h5py.File(self.parent_h5_path, "r", libver="latest", locking=False) as h5:
            h5_keys = list(h5.keys())
            if load_all_features:
                load_feature_names = [
                    k for k in h5_keys if h5[k].ndim > 0 and h5[k].shape[0] == n
                ]
            elif load_simple_features:
                load_feature_names = []
                for k in h5_keys:
                    if k in already_loaded:
                        continue
                    if self._no_check_needed(k):
                        load_feature_names.append(k)
                        continue
                    dset = cast(h5py.Dataset, h5[k])
                    is_simple = 1 <= dset.ndim <= 2 and dset.shape[0] == n
                    if is_simple:
                        load_feature_names.append(k)
            elif load_feature_names is None:
                load_feature_names = []

            # always load the basics
            basic_props = [k for k in h5_keys if self._no_check_needed(k)]
            load_feature_names = load_feature_names + basic_props

            # deduplicate
            load_feature_names = [
                k for k in load_feature_names if k not in already_loaded
            ]
            load_feature_names = list(set(load_feature_names))

            if allow_missing:
                load_feature_names = [k for k in load_feature_names if k in h5]
            elif not all(k in h5 for k in load_feature_names):
                raise ValueError(
                    f"Couldn't load datasets {','.join(k for k in load_feature_names if k not in h5)} from {self.parent_h5_path}."
                )

            for k in load_feature_names:
                self._register_persistent_feature(
                    feature_name=k, feature=h5[k][()], try_insert=False
                )

    @classmethod
    def from_peeling_hdf5(
        cls,
        h5_path: str | Path,
        *,
        times_samples_dataset="times_samples",
        channels_dataset="channels",
        labels_dataset="labels",
        load_feature_names: Sequence[str] | None = None,
        load_simple_features=True,
        load_all_features=False,
        allow_missing=False,
    ) -> Self:
        """Load sorting from .hdf5 format saved by peelers

        Parameters
        ----------
        load_feature_names : optional list of str
            Load exactly these features, plus geom/channel index.
        load_simple_features : bool
            If load_feature_names unspecified, load all scalar or vector
            features (per spike), but no matrix-valued features like waveforms
            or multi-channel PCA features.
        load_all_features : bool
        """
        h5_path = ensure_path(h5_path, strict=True)
        if load_feature_names is None:
            _lfn = []
        else:
            _lfn = [str(fn) for fn in load_feature_names]
        logger.dartsortdebug("Read sorting %s from %s", _lfn, h5_path)

        with h5py.File(h5_path, "r", libver="latest", locking=False) as h5:
            times_samples = cast(h5py.Dataset, h5[times_samples_dataset])[:]
            channels = cast(h5py.Dataset, h5[channels_dataset])[:]
            sampling_frequency = float(
                cast(h5py.Dataset, h5["sampling_frequency"])[()].item()
            )
            if labels_dataset in h5:
                labels = cast(h5py.Dataset, h5[labels_dataset])[:]
            else:
                labels = None
            _lfn.extend([k for k in h5 if cls._no_check_needed(k) and k not in _lfn])

        self = cls(
            times_samples=times_samples,
            channels=channels,
            labels=labels,
            sampling_frequency=sampling_frequency,
            parent_h5_path=h5_path,
        )
        if _lfn or load_simple_features or load_all_features:
            self.load_persistent_features(
                times_samples_dataset=times_samples_dataset,
                channels_dataset=channels_dataset,
                labels_dataset=labels_dataset,
                load_feature_names=_lfn,
                load_simple_features=load_simple_features,
                load_all_features=load_all_features,
                allow_missing=allow_missing,
            )
        return self

    def save(
        self,
        sorting_npz: str | Path,
        save_h5_path: bool = True,
        pack_simple_features: bool = False,
        pack_extra_features: Sequence[str] | None = None,
    ):
        """Save to npz (usually dartsort_sorting.npz)

        Support persisting myself in non-h5-supportable cases
        Cases:
         - When there is no h5!
         - When I have new labels.
        This is done by saving to .npz, with a pointer (like a relative symlink)
        to the .h5 file if it exists.

        Parameters
        ----------
        sorting_npz: str or Path
            Path to save to
        save_h5_path: bool
            Whether to save the pointer to the hdf5 file.
        pack_simple_features: bool, optional
            If true, "simple features" (ie, 1d ones) will be stored
            in the npz.
        pack_extra_features: Sequence[str], optional
            Additional features to save directly in the npz.
        """
        sorting_npz = ensure_path(sorting_npz)
        logger.dartsortdebug(f"Saving {self} to {sorting_npz}.")
        data = dict(
            times_samples=self.times_samples,
            channels=self.channels,
            sampling_frequency=np.array(self.sampling_frequency),
        )
        if self.labels is not None:
            data["labels"] = self.labels
        if hasattr(self, "geom"):
            data["geom"] = self.geom
        do_hdf5 = save_h5_path and self.parent_h5_path is not None
        if do_hdf5:
            # path needs to be relative to npz path's parent in case user moves stuff
            h5p = ensure_path(self.parent_h5_path, strict=True)
            h5p = relative_to_walk_up(h5p, sorting_npz.parent)
            data["parent_h5_path"] = np.array(str(h5p))

        data.update(self._ephemeral_features)
        eph_keys = list(self._ephemeral_features.keys())
        streamed_keys = []
        unmasked = self.get_mask_indices() is None
        for k in pack_extra_features or []:
            eph_keys.append(k)
            if unmasked and k not in data and self.has_dataset_on_disk_not_loaded(k):
                streamed_keys.append(k)
            else:
                data[k] = getattr(self, k)
        if pack_simple_features:
            # ephemeral already stored so just need to check persistent
            for k in self._persistent_features:
                if k in data:
                    continue
                v = getattr(self, k)
                if 1 <= v.ndim <= 2 and v.shape[0] == self.times_samples.shape[0]:
                    data[k] = v
                    eph_keys.append(k)

        data["ephemeral_feature_names"] = np.array(eph_keys)
        data["loaded_persistent_features"] = np.array(
            list(self._persistent_features.keys())
        )
        pack_hdf5_to_npz(
            sorting_npz,
            self.parent_h5_path,
            dataset_names=[*data.keys(), *streamed_keys],
            loaded_datasets=data,
        )

    @classmethod
    def load(
        cls,
        sorting_npz: str | Path,
        additional_persistent_features=None,
        load_ephemeral_feature_names=None,
        load_persistent_feature_names=None,
        low_memory: bool = False,
    ) -> Self:
        """Load from npz (usually dartsort_sorting.npz).

        In low_memory=True mode, some returned properties of this object are memmap
        arrays (read-only).
        """
        sorting_npz = ensure_path(sorting_npz, strict=True)
        with (
            nullcontext(npz_memmaps(sorting_npz))
            if low_memory
            else np.load(sorting_npz) as data
        ):
            times_samples = data["times_samples"]
            channels = data["channels"]
            labels = data.get("labels", None)
            sampling_frequency = data["sampling_frequency"]
            geom = data.get("geom", None)

            if isinstance(sampling_frequency, np.ndarray):
                sampling_frequency = sampling_frequency.item()
            parent_h5_path = data.get("parent_h5_path", None)
            if "ephemeral_feature_names" in data:
                if load_ephemeral_feature_names is None:
                    load_ephemeral_feature_names = data["ephemeral_feature_names"]
                ephemeral_features = {k: data[k] for k in load_ephemeral_feature_names}
            else:
                ephemeral_features = {}
            if geom is not None:
                ephemeral_features["geom"] = geom
            if parent_h5_path is not None and not low_memory:
                loaded_persistent_features = data.get("loaded_persistent_features", [])
            else:
                loaded_persistent_features = []

        if parent_h5_path is not None:
            parent_h5_path = parent_h5_path.item()
            assert isinstance(parent_h5_path, str)
            parent_h5_path = sorting_npz.parent / Path(parent_h5_path)
            parent_h5_path = ensure_path(parent_h5_path, strict=True)
            if additional_persistent_features:
                loaded_persistent_features = set(
                    loaded_persistent_features + additional_persistent_features
                )
            if load_persistent_feature_names is None:
                load_persistent_feature_names = list(loaded_persistent_features)
            if low_memory:
                self = cls(
                    times_samples=times_samples,
                    channels=channels,
                    labels=None,
                    sampling_frequency=sampling_frequency,
                    parent_h5_path=parent_h5_path,
                )
                self.load_persistent_features(
                    load_feature_names=load_persistent_feature_names,
                    load_simple_features=False,
                )
            else:
                self = cls.from_peeling_hdf5(
                    parent_h5_path,
                    load_feature_names=load_persistent_feature_names,
                )
            if labels is not None:
                ephemeral_features["labels"] = labels
            return self.ephemeral_replace(
                times_samples=times_samples, channels=channels, **ephemeral_features
            )
        assert not len(loaded_persistent_features)

        return cls(
            times_samples=times_samples,
            channels=channels,
            labels=labels,
            sampling_frequency=sampling_frequency,
            parent_h5_path=parent_h5_path,
            ephemeral_features=ephemeral_features,
        )

    def get_mask_indices(self) -> np.ndarray | None:
        return self._ephemeral_features.get("mask_indices")

    def mask(self, mask: np.ndarray) -> Self:
        assert mask.ndim == 1
        if np.dtype(mask.dtype).kind == "b":
            assert mask.shape == (self.n_spikes,)
            mask = np.flatnonzero(mask)
        assert mask.max() < self.n_spikes

        if self.labels is None:
            labels = None
        else:
            labels = self.labels[mask]

        per = {}
        eph = {}
        for k in (*self._ephemeral_features, *self._persistent_features):
            assert k != "mask_indices"  # no recursion...
            v = getattr(self, k)
            if not self._no_check_needed(k):
                eph[k] = v[mask]
            elif k in self._persistent_features:
                per[k] = v
            else:
                eph[k] = v
        eph["mask_indices"] = mask

        return self.__class__(
            times_samples=self.times_samples[mask],
            channels=self.channels[mask],
            labels=labels,
            parent_h5_path=self.parent_h5_path,
            sampling_frequency=self.sampling_frequency,
            persistent_features=per,
            ephemeral_features=eph,
        )

    def ensure_no_missing(self) -> Self:
        assert self.labels is not None
        no_missing = np.all(self.labels >= 0)
        if "mask_indices" in self._ephemeral_features:
            assert no_missing
        if no_missing:
            return self
        else:
            return self.drop_missing()

    def drop_missing(self) -> Self:
        """Remove spikes with -1 labels."""
        assert self.labels is not None
        return self.mask(self.labels >= 0)

    def drop_doubles(self, return_kept_indices: bool = False):
        """Remove spikes detected at the exact same time assigned to the same unit."""
        assert self.labels is not None
        viol_ixs = []
        for uid in self.unit_ids:
            inu = np.flatnonzero(self.labels == uid)
            tu = self.times_samples[inu]
            ti = np.argsort(tu, kind="stable")
            # this has the first indices of each pair. +1 has the second indices.
            viol = np.flatnonzero(np.diff(tu[ti]) == 0)
            viol_ixs.append(ti[viol + 1])
        viol_ixs = np.concatenate(viol_ixs)
        if viol_ixs.size:
            logger.dartsortdebug(f"Dropping {viol_ixs.size} duplicates.")
            labels = self.labels.copy()
            labels[viol_ixs] = -1
            st = self.ephemeral_replace(labels=labels)
        else:
            st = self
        if not return_kept_indices:
            return st
        kept_indices = np.setdiff1d(np.arange(len(self)), viol_ixs)
        return st, kept_indices

    def flatten(
        self, *, include_gmm_properties: bool = True, in_place: bool = False
    ) -> Self:
        """Flatten the unit IDs so that there are no gaps in the sorted unique label set."""
        assert self.labels is not None

        old_unique, _, _ = pos_int_unique_and_counts(self.labels)
        old_K = old_unique.max() + 1 if old_unique.shape[0] > 0 else 0
        new_K = old_unique.shape[0]
        if np.array_equal(old_unique, np.arange(old_K)):
            new_labels = self.labels
            remap = np.arange(old_K)
        else:
            new_labels = self.labels if in_place else self.labels.copy()
            remap = flatten_remapping(old_unique)
            apply_label_remapping_in_place(new_labels, remap)

        if not include_gmm_properties:
            return self.ephemeral_replace(labels=new_labels)

        new_props: dict[str, np.ndarray] = dict(labels=new_labels)
        new_props.update(
            self.remap_gmm_properties(remap, new_K=new_K, in_place=in_place)
        )
        return self.ephemeral_replace(**new_props)

    def remap_gmm_properties(
        self, remap: np.ndarray, *, new_K: int, in_place: bool
    ) -> dict[str, np.ndarray]:
        """Apply `remap` to GMM candidates, optionally in-place

        Candidates not in [0, new_K) -- eg "ghost" units, which are not
        top candidates but still exist in the lower ranks -- have their
        probability added to the noise component.
        """
        if (
            in_place
            and self.get_mask_indices() is None
            and self.has_dataset_on_disk_not_loaded("gmm_candidates")
        ):
            assert self.parent_h5_path is not None
            _gmm_remap_on_disk(self.parent_h5_path, remap)
            return {}
        if not self.has_dataset("gmm_candidates"):
            return {}

        candidates = self.gmm_candidates
        resps = self.gmm_responsibilities
        logliks = self.gmm_log_liks
        if not in_place:
            candidates = candidates.copy()
            resps = resps.copy()
            logliks = logliks.copy()

        apply_label_remapping_in_place(candidates, remap, allow_over=True)
        vacuum_neg_candidate_prob(new_K, candidates, resps, logliks)

        return dict(
            gmm_candidates=candidates,
            gmm_responsibilities=resps,
            gmm_log_liks=logliks,
        )

    def __str__(self):
        name = self.__class__.__name__
        ns = self.n_spikes
        nu = self.n_units
        unit_str = f"{nu} unit" + "s" * (nu > 1)
        feat_str = " "
        if self._ephemeral_features:
            s = ", ".join(self._ephemeral_features)
            feat_str += f" Features: {s}."
        if self._persistent_features:
            s = ", ".join(self._persistent_features)
            feat_str += f" HDF5 features: {s}"
        h5_str = ""
        if self.parent_h5_path:
            h5_str = f" from {self.parent_h5_path}."
        if self.labels is not None:
            _, _, neg_count = pos_int_unique_and_counts(self.labels)
            noise_pct = 100 * neg_count / max(1, ns)
            noise_str = f" ({noise_pct:.2f}% noise)"
        else:
            noise_str = ""
        return f"{name}: {ns} spikes{noise_str}, {unit_str}.{feat_str}{h5_str}"

    def __repr__(self):
        return str(self)

    def __len__(self):
        return self.n_spikes

    @staticmethod
    def _is_geom_related(k) -> bool:
        return k == "geom" or k.endswith("channel_index")

    @staticmethod
    def _is_unit_related(k) -> bool:
        return k.startswith("unit")

    @staticmethod
    def _is_recording_related(k) -> bool:
        return k == "sampling_frequency"

    @classmethod
    def _no_check_needed(cls, k) -> bool:
        return (
            cls._is_geom_related(k)
            or cls._is_unit_related(k)
            or cls._is_recording_related(k)
        )

    def _check_shape(self, feature_name: str, feature: np.ndarray):
        if feature.shape[0] != self.n_spikes:
            raise ValueError(
                f"Feature {feature_name}'s shape {feature.shape} didn't agree with spike count {self.n_spikes}."
            )

    def has_dataset(self, dataset_name: str) -> bool:
        if dataset_name in self._ephemeral_features:
            return True
        if dataset_name in self._persistent_features:
            return True
        if self.parent_h5_path is None:
            return False
        if not self.parent_h5_path.exists():
            return False
        with h5py.File(self.parent_h5_path, "r", locking=False) as h5:
            return dataset_name in h5

    def has_dataset_on_disk_not_loaded(self, dataset_name: str) -> bool:
        if self.parent_h5_path is None:
            return False
        if not self.parent_h5_path.exists():
            return False
        with h5py.File(self.parent_h5_path, "r", locking=False) as h5:
            if dataset_name not in h5:
                return False
        # if we got here, dataset is on disk
        if dataset_name in self._ephemeral_features:
            return False
        if dataset_name in self._persistent_features:
            return False
        return True

    def load_dataset(self, dataset_name: str, sl=()) -> np.ndarray:
        if dataset_name in self._ephemeral_features:
            return self._ephemeral_features[dataset_name][sl]
        if dataset_name in self._persistent_features:
            return self._persistent_features[dataset_name][sl]
        assert self.parent_h5_path is not None
        with h5py.File(self.parent_h5_path, "r", locking=False) as h5:
            dset = h5[dataset_name]
            assert isinstance(dset, h5py.Dataset)
            if (m := self.get_mask_indices()) is not None:
                dset = batched_h5_read(dataset=dset, indices=m, show_progress=False)
            return dset[sl]

    def _yield_dataset(
        self, dataset_name: str, batch_size: int = 1024
    ) -> Generator[np.ndarray]:
        assert self.parent_h5_path is not None
        with h5py.File(self.parent_h5_path, "r", locking=False) as h5:
            dset = h5[dataset_name]
            assert isinstance(dset, h5py.Dataset)
            for _, chunk in yield_chunks(
                dset, fallback_chunk_length=batch_size, show_progress=False
            ):
                yield chunk

    def slice_feature_by_name(
        self,
        dataset_name: str,
        mask: np.ndarray | slice = slice(None),
    ) -> np.ndarray:
        if hasattr(self, dataset_name):
            return getattr(self, dataset_name)[mask]

        # otherwise, we don't have it loaded
        assert dataset_name not in self._ephemeral_features
        assert dataset_name not in self._persistent_features

        # but we can try to load it
        if self.parent_h5_path is None:
            raise ValueError(f"Can't load feature {dataset_name} with no HDF5.")
        if isinstance(mask, slice) and mask == slice(None):
            return self.load_dataset(dataset_name)

        # h5 direct read is fine for a few indices
        if isinstance(mask, np.ndarray) and mask.dtype.kind != "b":
            if mask.size <= 768:
                with h5py.File(self.parent_h5_path, "r", locking=False) as h5:
                    return cast(h5py.Dataset, h5[dataset_name])[mask]

        # mask needs to be boolean for _read_by_chunk
        if not isinstance(mask, np.ndarray) or mask.dtype.kind != "b":
            h5_mask = np.zeros(self.n_spikes, dtype=np.bool_)
            h5_mask[mask] = True
        else:
            h5_mask = mask

        with h5py.File(self.parent_h5_path, "r", locking=False) as h5:
            dset = h5[dataset_name]
            assert isinstance(dset, h5py.Dataset)
            assert dset.shape[0] == self.n_spikes == h5_mask.shape[0]
            return _read_by_chunk(h5_mask, dset, show_progress=False)


def load(
    f: str | Path, labels_stem: str | None = None, low_memory: bool = False
) -> DARTsortSorting:
    """Load a spike train from h5, npz, or folder."""
    f = ensure_path(f, strict=True)

    if f.name.endswith(".h5") and low_memory:
        raise ValueError(f"Can't load {f} in low-memory mode (no h5 memmap...)")
    elif f.name.endswith(".h5"):
        st = DARTsortSorting.from_peeling_hdf5(h5_path=f)
    elif f.name.endswith(".npz"):
        st = DARTsortSorting.load(f, low_memory=low_memory)
    elif f.is_dir() and (f / "dartsort_sorting.npz").exists():
        st = DARTsortSorting.load(f / "dartsort_sorting.npz", low_memory=low_memory)
    elif f.is_dir() and (f / "sorting.npz").exists():
        st = DARTsortSorting.load(f / "sorting.npz", low_memory=low_memory)
    else:
        raise ValueError(f"Not sure how to load '{f}'.")

    if labels_stem:
        if f.is_dir():
            labels_npy = f / f"{labels_stem}.npy"
        else:
            labels_npy = f.parent / f"{labels_stem}.npy"

        if not labels_npy.exists():
            parent = f if f.is_dir() else f.parent
            glb = list(parent.glob(f"*{labels_stem}*.npy"))
            if len(glb) < 1:
                raise ValueError(f"{labels_npy} not found.")
            elif len(glb) > 1:
                raise ValueError(f"Ambiguous {labels_stem=} matched {labels_npy}.")
            labels_npy = glb[0]
        labels = np.load(labels_npy, mmap_mode="r" if low_memory else None)
        if not labels.shape == st.channels.shape:
            raise ValueError(
                f"{labels_npy} shape {labels.shape} does not match channels shape {st.channels.shape}."
            )

        st = st.ephemeral_replace(labels=labels)

    return st


def try_get_model_dir(sorting: DARTsortSorting) -> Path | None:
    if sorting.parent_h5_path is None:
        return None
    h5_path = ensure_path(sorting.parent_h5_path)
    model_dir = h5_path.parent / f"{h5_path.stem}_models"
    if model_dir.exists():
        assert model_dir.is_dir()
        return model_dir
    else:
        return None


def try_get_denoising_pipeline(
    sorting: DARTsortSorting, denoising_pipeline_pt: Path | None = None
):
    m_dir = try_get_model_dir(sorting)
    if m_dir is None:
        return None, None, None

    if denoising_pipeline_pt is None:
        candidates = list(m_dir.glob("*denoising_pipeline.pt"))
        if len(candidates) == 0:
            return None, None, None
        elif len(candidates) > 1:
            raise ValueError(f"Not sure which to load of {candidates}.")
        assert len(candidates) == 1
        denoising_pipeline_pt = candidates[0]

    from dartsort.transform import WaveformPipeline

    geom = torch.asarray(sorting.geom)
    channel_index = torch.asarray(sorting.sub_channel_index)
    dn = WaveformPipeline.from_state_dict_pt(geom, denoising_pipeline_pt)
    dn = dn.eval()
    return dn, geom, channel_index


def _get_featurization_loading_meta(sorting):
    if isinstance(sorting, Path):
        base_dir = sorting.parent
        stem = sorting.stem
        # TODO how to type this better... don't understand.
        geom = channel_index = None
    else:
        assert isinstance(sorting, DARTsortSorting)
        if sorting.parent_h5_path is None:
            raise ValueError("Can't load featurization pipeline.")

        h5_path = ensure_path(sorting.parent_h5_path)
        base_dir = h5_path.parent
        stem = h5_path.stem

        geom = getattr(sorting, "geom", None)
        channel_index = getattr(sorting, "channel_index", None)

    if geom is None or channel_index is None:
        with h5py.File(base_dir / f"{stem}.h5", "r", locking=False) as h5:
            geom: np.ndarray = h5["geom"][:]
            channel_index: np.ndarray = h5["channel_index"][:]
    assert geom is not None
    assert channel_index is not None

    model_dir = base_dir / f"{stem}_models"
    return geom, channel_index, model_dir


def featurization_pipeline_path(
    model_dir: Path, waveform_kind: WaveformKind = "collisioncleaned"
) -> Path | None:
    pt = model_dir / f"{waveform_kind}_featurization_pipeline.pt"
    if pt.exists():
        return pt
    unprefixed = model_dir / "featurization_pipeline.pt"
    if waveform_kind == "collisioncleaned" and unprefixed.exists():
        return unprefixed
    return None


def _ensure_featurization_pipeline_pt(
    featurization_pipeline_pt, model_dir: Path, waveform_kind: WaveformKind
) -> Path:
    if featurization_pipeline_pt is None:
        featurization_pipeline_pt = featurization_pipeline_path(
            model_dir, waveform_kind
        )
    if featurization_pipeline_pt is None or not featurization_pipeline_pt.exists():
        raise ValueError(f"No {waveform_kind} pipeline in {model_dir}.")
    return featurization_pipeline_pt


def get_featurization_pipeline(
    sorting,
    featurization_pipeline_pt=None,
    motion=None,
    waveform_kind: WaveformKind = "collisioncleaned",
):
    """Look for the pipeline in the usual place."""
    from dartsort.transform import WaveformPipeline

    geom, _channel_index, model_dir = _get_featurization_loading_meta(sorting)
    featurization_pipeline_pt = _ensure_featurization_pipeline_pt(
        featurization_pipeline_pt, model_dir, waveform_kind
    )

    pipeline = WaveformPipeline.from_state_dict_pt(
        geom, featurization_pipeline_pt, motion
    )
    return pipeline


def get_tpca(
    sorting,
    name_prefix="collisioncleaned",
    featurization_pipeline_pt=None,
    waveform_kind: WaveformKind = "collisioncleaned",
):
    """Look for the TemporalPCAFeaturizer in the usual place."""
    from ..transform import transformers_by_class_name

    geom, channel_index, model_dir = _get_featurization_loading_meta(sorting)
    featurization_pipeline_pt = _ensure_featurization_pipeline_pt(
        featurization_pipeline_pt, model_dir, waveform_kind
    )

    d = torch.load(featurization_pipeline_pt, weights_only=True)
    kw = d["_extra_state"]["class_names_and_kwargs"]
    tpca_kw = [
        (ix, k, v)
        for ix, (k, v) in enumerate(kw)
        if k in ("TemporalPCA", "TemporalPCAFeaturizer")
        and v["name_prefix"] == name_prefix
    ]
    if len(tpca_kw) == 0:
        raise ValueError(f"No TPCA found in {featurization_pipeline_pt}.")
    assert len(tpca_kw) == 1
    ix, clsname, kw = tpca_kw[0]
    tpca = transformers_by_class_name[clsname](
        geom=geom, channel_index=channel_index, **kw
    )
    prefix = f"transformers.{ix}."
    params = {k.removeprefix(prefix): v for k, v in d.items() if k.startswith(prefix)}
    for k, v in params.items():
        if k == "_extra_state":
            tpca.spike_length_samples = v["spike_length_samples"]
            tpca._needs_fit = v["needs_fit"]
            tpca.rank = v["rank"]
            assert len(v) == 3
            continue
        tpca.register_buffer(k, v)
    tpca.initialize_spike_length_dependent_params()

    return tpca


def load_stored_tsvd(
    sorting,
    tsvd_name="collisioncleaned_basis",
    to_sklearn=True,
    trim_rank_to: int | None = None,
):
    from ..transform import BaseTemporalPCA

    if not isinstance(sorting, Path) and sorting.parent_h5_path is None:
        logger.info("Couldn't load stored basis.")
        return None
    pipeline = get_featurization_pipeline(sorting)
    tsvd = pipeline.get_transformer(tsvd_name)
    assert tsvd is not None
    assert tsvd.name == tsvd_name
    assert isinstance(tsvd, BaseTemporalPCA)
    if to_sklearn:
        tsvd = tsvd.to_sklearn(trim_rank_to=trim_rank_to)
    else:
        assert not trim_rank_to
    logger.info(
        "Loaded stored basis from %s (components shape: %s).",
        tsvd_name,
        tsvd.components_.shape,
    )
    return tsvd


def sorting_from_spike_train(
    times_samples: np.ndarray,
    labels: np.ndarray,
    sampling_frequency: float = 30_000.0,
    recording: BaseRecording | None = None,
    motion: "MotionInfo | None" = None,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    infer_channels: bool = True,
    computation_cfg=None,
    workers=4,
):
    if recording is not None:
        sampling_frequency = recording.sampling_frequency
        times_s = recording.sample_index_to_time(times_samples)
    else:
        times_s = times_samples / sampling_frequency
    st = DARTsortSorting(
        times_samples=times_samples,
        labels=labels,
        channels=np.zeros_like(labels),
        sampling_frequency=sampling_frequency,
        ephemeral_features=dict(times_seconds=times_s),
    )
    if not infer_channels:
        return st, None
    assert recording is not None

    from ..templates.templib import quick_mean_templates

    computation_cfg = ensure_computation_config(computation_cfg)
    if motion is None:
        from .motion import MotionInfo

        motion = MotionInfo.static(recording.get_channel_locations())

    qmt = quick_mean_templates(
        recording=recording,
        sorting=st,
        motion=motion,
        waveform_cfg=waveform_cfg,
        computation_cfg=computation_cfg,
    )
    channels = qmt.main_channels()[labels]
    amplitudes = np.ptp(qmt.templates, axis=1).max(1)[labels]
    x, z = motion.rgeom[channels].T
    if motion is not None and motion.drifting:
        # displaced channels
        z = motion.uncorrect_s(times_s, z)
        _, channels = motion.geom_kdt.query(np.c_[x, z], workers=workers)
    pos = np.c_[x, 0 * x, z, 0 * z]
    st = st.ephemeral_replace(
        channels=channels, amplitudes=amplitudes, point_source_localizations=pos
    )
    return st, qmt


def sorting_from_spikeinterface(
    si_sorting: BaseSorting,
    recording: BaseRecording | None = None,
    motion: "MotionInfo | None" = None,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    infer_channels: bool = True,
    computation_cfg=None,
    workers=4,
):
    sv = si_sorting.to_spike_vector()
    return sorting_from_spike_train(
        times_samples=sv["sample_index"],  # type: ignore
        labels=sv["unit_index"],  # type: ignore
        recording=recording,
        motion=motion,
        waveform_cfg=waveform_cfg,
        infer_channels=infer_channels,
        computation_cfg=computation_cfg,
        workers=workers,
    )


def concatenate_sortings(
    sortings: Sequence[DARTsortSorting], sort_times: bool = True
) -> DARTsortSorting:
    """Concatenate sortings and check that the result is sorted

    Another approach here would be to use HDF5 virtual datasets. That is
    implemented by virtual_concatenate_sorting_h5s below. You can dartsort.load()
    the target h5 there to get the virtually-backed sorting.

    This function concatenates only the loaded features in memory, so it is
    complementary to the virtual version.

    This returns an hdf5-less sorting object. Its features are "ephemeral".
    You probably will want to .save() it to a .npz file.

    Parameters
    ----------
    sortings: Sequence[DARTsortSorting]
    check_sorted_times: bool, default=True

    Returns
    -------
    concatenated_sorting: DARTsortSorting
    """
    n_total = sum(map(len, sortings))
    out = {
        k: np.empty_like(v, shape=(n_total, *v.shape[1:]))
        for k, v in sortings[0].spike_feature_dict.items()
    }
    fixed_keys = ("times_samples", "channels", "labels")
    assert all(k in out for k in fixed_keys)

    i0 = 0
    for st in sortings:
        i1 = i0 + len(st)
        feats = st.spike_feature_dict
        if sort_times:
            order = np.argsort(feats[fixed_keys[0]], kind="stable")
        else:
            order = slice(None)
        for k, v in out.items():
            v[i0:i1] = feats[k][order]
        i0 = i1
    assert i0 == n_total

    if sort_times:
        # just checking chunk boundaries
        nbad = count_not_sorted(out[fixed_keys[0]])
        if nbad > 0:
            raise ValueError("times_samples were not sorted in concatenate_sortings")

    fixed = {k: out.pop(k) for k in fixed_keys}
    if hasattr(sortings[0], "geom"):
        out["geom"] = sortings[0].geom
    sampling_frequency = np.mean([st.sampling_frequency for st in sortings])

    return DARTsortSorting(
        **fixed,
        sampling_frequency=sampling_frequency,
        parent_h5_path=None,
        persistent_features=None,
        ephemeral_features=out,
    )


def virtual_concatenate_sorting_h5s(
    h5_paths_to_concatenate: Sequence[Path],
    output_h5_path: Path,
):
    """Virtually concatenate finished peeling hdf5 files

    Per-spike datasets are concatenated virtually along the n_spikes dimension,
    with source paths stored relative to the output's folder. Datasets that don't
    have an n_spikes dimension (per _no_check_needed) are copied from the first
    file. chunk_starts_samples is concatenated, and other datasets (e.g. residual
    snippets) are not carried over.
    """
    h5_paths_to_concatenate = [ensure_path(p) for p in h5_paths_to_concatenate]
    output_h5_path = ensure_path(output_h5_path)
    assert not output_h5_path.exists()

    # per-spike dataset shapes and dtypes, and fixed datasets, from the first file
    specs: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    fixed = {}
    with h5py.File(h5_paths_to_concatenate[0], "r", locking=False) as h5:
        n_spikes = cast(h5py.Dataset, h5["times_samples"]).shape[0]
        for name, dset in h5.items():
            assert isinstance(dset, h5py.Dataset)
            if DARTsortSorting._no_check_needed(name):
                fixed[name] = dset[()]
            elif name == "chunk_starts_samples":
                continue
            elif dset.ndim >= 1 and dset.shape[0] == n_spikes:
                specs[name] = (dset.shape[1:], dset.dtype)

    spike_counts = []
    chunk_starts = []
    for path in h5_paths_to_concatenate:
        with h5py.File(path, "r", locking=False) as h5:
            spike_counts.append(cast(h5py.Dataset, h5["times_samples"]).shape[0])
            chunk_starts.append(cast(h5py.Dataset, h5["chunk_starts_samples"])[:])
            last_chunk_index = cast(h5py.Dataset, h5["last_chunk_index"])[()]
            assert last_chunk_index == chunk_starts[-1].size - 1, f"{path} unfinished."
    chunk_starts = np.concatenate(chunk_starts)
    n_spikes_total = sum(spike_counts)

    output_dir = output_h5_path.parent.resolve()
    with h5py.File(output_h5_path, "w", libver="latest") as output_h5:
        for name, (shape_per_spike, dtype) in specs.items():
            layout = h5py.VirtualLayout((n_spikes_total, *shape_per_spike), dtype)
            i0 = 0
            for path, n in zip(h5_paths_to_concatenate, spike_counts, strict=True):
                if not n:
                    continue
                rel_path = relative_to_walk_up(path.resolve(), output_dir)
                shape = (n, *shape_per_spike)
                layout[i0 : i0 + n] = h5py.VirtualSource(rel_path, name, shape)
                i0 += n
            output_h5.create_virtual_dataset(name, layout)
        for name, value in fixed.items():
            output_h5.create_dataset(name, data=value)
        output_h5.create_dataset("chunk_starts_samples", data=chunk_starts)
        output_h5["last_chunk_start"] = np.int64(chunk_starts[-1])
        output_h5["last_chunk_index"] = np.int64(chunk_starts.size - 1)


def pack_hdf5_to_npz(
    npz_filename: str | Path,
    h5_filename: str | Path | None,
    dataset_names: Sequence[str],
    loaded_datasets: dict[str, np.ndarray] | None,
    chunks_per_batch: int = 8,
):
    npz_filename = ensure_path(npz_filename)
    assert npz_filename.suffix == ".npz"
    if loaded_datasets is None:
        loaded_datasets = {}
    need_h5 = any(name not in loaded_datasets for name in dataset_names)
    if need_h5:
        assert h5_filename is not None
        h5_filename = ensure_path(h5_filename, strict=True)

    with (
        zipfile.ZipFile(
            npz_filename, "w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as zf,
        h5py.File(h5_filename, "r", locking=False) if need_h5 else nullcontext() as h5,
    ):
        for name in dataset_names:
            with zf.open(f"{name}.npy", "w", force_zip64=True) as npy_file:
                if name in loaded_datasets:
                    np.lib.format.write_array(
                        npy_file,
                        np.asanyarray(loaded_datasets[name]),
                        allow_pickle=False,
                    )
                    continue

                assert h5 is not None
                dset = h5[name]
                assert isinstance(dset, h5py.Dataset)
                assert dset.ndim >= 1
                header = dict(
                    descr=np.lib.format.dtype_to_descr(dset.dtype),
                    fortran_order=False,
                    shape=dset.shape,
                )
                np.lib.format.write_array_header_1_0(npy_file, header)
                n = dset.shape[0]
                chunk_rows = 1024 if dset.chunks is None else dset.chunks[0]
                batch_size = chunks_per_batch * chunk_rows
                for i0 in range(0, n, batch_size):
                    i1 = min(n, i0 + batch_size)
                    npy_file.write(np.ascontiguousarray(dset[i0:i1]).tobytes())


def pack_peeling_hdf5_to_npz(h5_path: Path, npz_path: Path):
    h5_path = ensure_path(h5_path, strict=True, resolve=True)
    npz_path = ensure_path(npz_path, resolve=True)
    with h5py.File(h5_path, "r", locking=False) as h5:
        small = {
            k: cast(h5py.Dataset, h5[k])[()]
            for k in h5
            if DARTsortSorting._no_check_needed(k)
        }
        streamed = [k for k in ("times_samples", "channels", "labels") if k in h5]
    data = dict(
        parent_h5_path=np.array(str(relative_to_walk_up(h5_path, npz_path.parent))),
        ephemeral_feature_names=np.array(
            [k for k in small if k not in ("geom", "sampling_frequency")]
        ),
        loaded_persistent_features=np.array([]),
        **small,
    )
    pack_hdf5_to_npz(
        npz_path,
        h5_path,
        dataset_names=[*data.keys(), *streamed],
        loaded_datasets=data,
    )


def with_labels_in_memmap(
    sorting: DARTsortSorting, memmap_npy_path: Path
) -> DARTsortSorting:
    assert sorting.labels is not None
    labels = np.lib.format.open_memmap(
        memmap_npy_path,
        mode="w+",
        dtype=sorting.labels.dtype,
        shape=sorting.labels.shape,
    )
    labels[:] = sorting.labels
    return sorting.ephemeral_replace(labels=labels)


def npz_memmaps(npz_filename: Path) -> dict[str, np.ndarray]:
    memmaps = {}
    with np.load(npz_filename) as npz, npz_filename.open("rb") as raw:
        for name in npz.files:
            info = npz.zip.getinfo(f"{name}.npy")
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"Can't memmap {name} of {npz_filename} (compressed)")
            with npz.zip.open(info) as member:
                version = np.lib.format.read_magic(member)
                assert version in ((1, 0), (2, 0))
                if version == (1, 0):
                    header = np.lib.format.read_array_header_1_0(member)
                else:
                    header = np.lib.format.read_array_header_2_0(member)
                shape, fortran_order, dtype = header
                header_len = member.tell()

            if not shape or 0 in shape or dtype.kind not in "biuf":
                memmaps[name] = npz[name]
                continue

            raw.seek(info.header_offset)
            local_header = raw.read(30)
            name_len = int.from_bytes(local_header[26:28], "little")
            extra_len = int.from_bytes(local_header[28:30], "little")
            memmaps[name] = np.memmap(
                npz_filename,
                dtype=dtype,
                mode="r",
                shape=shape,
                offset=info.header_offset + 30 + name_len + extra_len + header_len,
                order="F" if fortran_order else "C",
            )
    return memmaps


def si_structured_localizations_array(locs: np.ndarray) -> np.ndarray:
    """Convert our localization format to SpikeInterface's"""
    # NB: spikeinterface's y is our z. I like theirs better, I'm sorry, it's not my fault.
    if locs.shape[1] >= 3:
        column_names = ["x", "y", "z"]
    elif locs.shape[1] == 2:
        column_names = ["x", "y"]
    else:
        raise ValueError(f"Unsupported {locs.shape=}")
    dtype = [(name, locs.dtype) for name in column_names]

    structured_array = np.zeros(len(locs), dtype=dtype)
    structured_array["x"] = locs[:, 0]
    if locs.shape[1] >= 3:
        structured_array["y"] = locs[:, 2]
        structured_array["z"] = locs[:, 1]
    elif locs.shape[1] == 2:
        structured_array["y"] = locs[:, 1]

    return structured_array


def filter_link_h5(in_h5_path: str | Path, out_h5_path: str | Path, keep_filter):
    in_h5_path = ensure_path(in_h5_path, strict=True)
    out_h5_path = ensure_path(out_h5_path)
    assert not out_h5_path.exists()

    with h5py.File(in_h5_path, "r", locking=False) as h5in:
        dset_keys = list(h5in.keys())

    dset_keys = [k for k in dset_keys if keep_filter(k)]
    assert dset_keys

    with h5py.File(out_h5_path, "w", locking=False) as h5out:
        for k in dset_keys:
            h5out[k] = h5py.ExternalLink(in_h5_path, k)


def get_labels(h5_path: str | Path) -> np.ndarray:
    with h5py.File(h5_path, "r") as h5:
        return h5["labels"][:]


def get_residual_snips(h5_path: str | Path) -> np.ndarray:
    with h5py.File(h5_path, "r", locking=False) as h5:
        nr = h5["n_residuals"][()]
        return h5["residual"][:nr]


def sorting_isis(sorting: DARTsortSorting):
    assert sorting.labels is not None
    isis_ms = np.zeros(len(sorting))
    for uid in sorting.unit_ids:
        inu = np.flatnonzero(sorting.labels == uid)
        t_ms = sorting.times_seconds[inu] * 1000
        isi = np.diff(t_ms)
        isi = np.concatenate([[np.inf], np.abs(isi), [np.inf]])
        isi = np.minimum(isi[1:], isi[:-1])
        isis_ms[inu] = isi
    return isis_ms


def get_gmm_scores(sorting: DARTsortSorting) -> "Scores":
    from ..clustering.mixture import Scores

    cand = getattr(sorting, "gmm_candidates", None)
    log_liks = getattr(sorting, "gmm_log_liks", None)
    resp = getattr(sorting, "gmm_responsibilities", None)

    if cand is None:
        raise AttributeError("No scores attached to sorting.")
    assert log_liks is not None
    assert resp is not None

    cand = torch.asarray(cand)
    log_liks = torch.asarray(log_liks)
    resp = torch.asarray(resp)

    scores = Scores(
        candidates=cand, log_liks=log_liks, responsibilities=resp, duties=None
    )
    return scores


def explode_soft_assignment_sorting(
    sorting: DARTsortSorting,
    responsibilities_key: str = "gmm_responsibilities",
    candidates_key: str = "gmm_candidates",
) -> DARTsortSorting:
    """Convert a hard-assigned sorting to a soft-assigned one

    Each spike will be represented multiple times, once in each
    unit that supports it in the soft assignment candidates array.
    There will be a "soft_assignment_weight" feature attached to
    the output sorting.
    """
    from .spiketorch import entropy

    t_s = sorting.times_seconds

    c = cast(np.ndarray, getattr(sorting, candidates_key))
    responsibilities = cast(np.ndarray, getattr(sorting, responsibilities_key))
    mergedr = responsibilities[:, : c.shape[1]]
    Klabel = c.max() + 1

    h = entropy(torch.asarray(mergedr), reduce_mean=False).numpy()

    # okay, having deduplicated, we are now ready to explode
    nz = mergedr > 0
    nz = np.logical_and(nz, c < Klabel, out=nz)
    nz = np.logical_and(nz, c >= 0, out=nz)
    spike_ix, candidate_ix = np.nonzero(nz)

    reorder = np.argsort(sorting.times_samples[spike_ix], kind="stable")
    spike_ix = spike_ix[reorder]
    candidate_ix = candidate_ix[reorder]
    times_samples = sorting.times_samples[spike_ix]

    # store weight as a feature
    feats = dict(
        soft_assignment_weight=mergedr[spike_ix, candidate_ix],
        times_seconds=t_s[spike_ix],
        noise_resp=responsibilities[:, -1][spike_ix],
        entropy=h[spike_ix],
    )

    return DARTsortSorting(
        times_samples=times_samples,
        channels=sorting.channels[spike_ix],
        labels=c[spike_ix, candidate_ix],
        sampling_frequency=sorting.sampling_frequency,
        ephemeral_features=feats,
    )


def check_recording(
    rec: BaseRecording,
    copy_flag: bool | None = None,
    threshold=5,
    dedup_spatial_radius=75,
    expected_value_range=1e4,
    count_spikes=True,
    too_few_spikes_per_sec=10,
    expected_spikes_per_sec=10_000,
    num_chunks_per_segment=25,
    max_std=10.0,
    min_std=0.1,
    dtype=torch.float,
    seed=0,
    log=True,
):
    """Sanity check spike detection rate and data range of input recording."""

    # grab random traces from throughout rec
    random_chunks = get_random_data_chunks(
        rec,
        num_chunks_per_segment=num_chunks_per_segment,
        chunk_size=min(rec.get_num_samples(), int(rec.sampling_frequency)),
        concatenated=False,
        seed=seed,
    )
    if count_spikes and dedup_spatial_radius:
        dedup_channel_index = make_channel_index(
            rec.get_channel_locations(), dedup_spatial_radius
        )
    else:
        dedup_channel_index = None

    # run detection and compute spike detection rate and data range
    spike_rates = []
    max_abs = -np.inf
    mads = []
    for chunk in random_chunks:
        if count_spikes:
            dres = detect_and_deduplicate(
                torch.tensor(chunk, dtype=dtype),
                threshold=threshold,
                peak_sign="both",
                dedup_neighborhoods=torch.tensor(dedup_channel_index),
            )
            times = dres[0]
            del dres
            chunk_len_s = rec.sampling_frequency / chunk.shape[0]
            spike_rates.append(times.shape[0] / chunk_len_s)
        max_abs = max(max_abs, np.max(chunk))
        mads.append(np.median(np.abs(chunk)))

    if count_spikes:
        avg_detections_per_second = np.mean(spike_rates)
    else:
        avg_detections_per_second = -1.0
    std = np.mean(mads).item() * 1.4826

    err_tail = (
        "You may want to check that your data has been preprocessed, "
        "including standardization (see the `preprocessing` flag in "
        "the config for some presets). If it seems right, then you may need to "
        "shrink the chunk_length_samples parameters in the configuration if "
        "you experience memory issues."
    )

    failed = False
    if count_spikes and avg_detections_per_second > expected_spikes_per_sec:
        if log:
            warnings.warn(
                f"Detected {avg_detections_per_second:0.1f} spikes/s, which is large. "
                + err_tail,
                RuntimeWarning,
                stacklevel=2,
            )
        failed = True
    if count_spikes and avg_detections_per_second < too_few_spikes_per_sec:
        if log:
            warnings.warn(
                f"Detected {avg_detections_per_second:0.1f} spikes/s, which is small."
                + err_tail,
                RuntimeWarning,
                stacklevel=2,
            )
        failed = True
    if max_abs > expected_value_range:
        if log:
            warnings.warn(
                f"Recording values exceed |{expected_value_range}|. " + err_tail,
                RuntimeWarning,
                stacklevel=2,
            )
        failed = True
    if std > max_std or std < min_std:
        if log:
            warnings.warn(
                f"Recording standard deviation {std:0.2f} was not in the generous "
                f"expected range [{min_std}, {max_std}]. " + err_tail,
                RuntimeWarning,
                stacklevel=2,
            )
        failed = True

    if log and not rec.binary_compatible_with(
        file_offset=0, time_axis=0, file_paths_length=1
    ):
        if copy_flag is not None and not copy_flag:
            warnings.warn(
                "Your (preprocessed) recording is not saved on disk in time-major "
                "format, so reading data could be slow. You could set the config "
                "flag copy_recording_to_tmpdir to keep it in a scratch folder "
                "while dartsort runs, or cache it long-term with its .save() method.",
                RuntimeWarning,
                stacklevel=2,
            )

    return failed, avg_detections_per_second, max_abs, std


def subsample_to_max_count(
    sorting: DARTsortSorting, max_spikes=256, seed: int | np.random.Generator = 0
) -> DARTsortSorting:
    assert sorting.labels is not None
    units, counts, _ = pos_int_unique_and_counts(sorting.labels)
    if counts.max() <= max_spikes:
        return sorting

    rg = np.random.default_rng(seed)
    new_labels = sorting.labels.copy()
    for u in units[counts > max_spikes]:
        in_u = np.flatnonzero(sorting.labels == u)
        new_labels[in_u] = -1
        in_u = rg.choice(in_u, size=max_spikes, replace=False)
        new_labels[in_u] = u

    return sorting.ephemeral_replace(labels=new_labels)


def restrict_to_valid_times(
    sorting: DARTsortSorting,
    recording: BaseRecording,
    waveform_cfg: WaveformConfig,
    pad=0,
) -> DARTsortSorting:
    if sorting.labels is None:
        return sorting
    trough = waveform_cfg.trough_offset_samples(recording.sampling_frequency)
    total = waveform_cfg.spike_length_samples(recording.sampling_frequency)
    t_min = trough + pad
    t_max = recording.get_total_samples() - (total - trough) - pad
    new_labels = sorting.labels.copy()
    new_labels[sorting.times_samples < t_min] = -1
    new_labels[sorting.times_samples > t_max] = -1
    return sorting.ephemeral_replace(labels=new_labels)


def subsample_by_count_and_valid_time(
    sorting: DARTsortSorting,
    *,
    max_spikes: int,
    seed: int | np.random.Generator = 0,
    recording,
    waveform_cfg,
) -> DARTsortSorting:
    # valid time mask
    trough = waveform_cfg.trough_offset_samples(recording.sampling_frequency)
    total = waveform_cfg.spike_length_samples(recording.sampling_frequency)
    t_min = trough
    t_max = recording.get_total_samples() - (total - trough)
    t_valid = sorting.times_samples == sorting.times_samples.clip(min=t_min, max=t_max)

    # build new labels by subsampling units within the mask
    new_labels = np.full_like(sorting.labels, -1)
    rg = np.random.default_rng(seed)
    for j in sorting.unit_ids:
        inj = np.flatnonzero(sorting.labels == j)
        inj = inj[t_valid[inj]]
        if inj.size <= max_spikes:
            new_labels[inj] = j
            continue
        inj = rg.choice(inj, size=max_spikes, replace=False)
        inj.sort()
        new_labels[inj] = j

    return sorting.ephemeral_replace(labels=new_labels)


def subset_sorting_by_time_samples(
    sorting: DARTsortSorting,
    start_sample=0,
    end_sample=np.inf,
    reference_to_start_sample=True,
) -> DARTsortSorting:
    assert sorting.labels is not None
    new_times = sorting.times_samples.copy()
    new_labels = sorting.labels.copy()

    in_range = (new_times >= start_sample) & (new_times < end_sample)
    new_labels[~in_range] = -1

    if reference_to_start_sample:
        new_times -= start_sample

    return sorting.ephemeral_replace(labels=new_labels, times_samples=new_times)


def subset_sorting_by_time_seconds(
    sorting: DARTsortSorting, t_start=0.0, t_end=np.inf
) -> DARTsortSorting:
    assert sorting.labels is not None
    new_labels = sorting.labels.copy()
    t_s = sorting.times_seconds
    in_range = t_s == t_s.clip(t_start, t_end)
    new_labels[~in_range] = -1

    return sorting.ephemeral_replace(labels=new_labels)


def time_chunk_sortings(
    sorting, recording=None, chunk_length_samples=None, chunk_time_ranges_s=None
):
    if chunk_time_ranges_s is None:
        chunk_time_ranges_s = chunk_time_ranges(recording, chunk_length_samples)
    chunk_sortings = [
        subset_sorting_by_time_seconds(sorting, *tt) for tt in chunk_time_ranges_s
    ]
    return chunk_time_ranges_s, chunk_sortings


# -- timing


def chunk_time_ranges(recording, chunk_length_samples=None):
    if chunk_length_samples is None or chunk_length_samples == np.inf:
        n_chunks = 1
    else:
        n_chunks = recording.get_num_samples() / chunk_length_samples
        # we'll count the remainder as a chunk if it's at least 2/3 of one
        n_chunks = np.floor(n_chunks) + (n_chunks - np.floor(n_chunks) > 0.66)
        n_chunks = int(max(1, n_chunks))

    # evenly divide the recording into chunks
    assert recording.get_num_segments() == 1
    start_time_s, end_time_s = recording._recording_segments[0].sample_index_to_time(
        np.array([0, recording.get_num_samples() - 1])
    )
    chunk_times_s = np.linspace(start_time_s, end_time_s, num=n_chunks + 1)
    chunk_time_ranges_s = list(pairwise(chunk_times_s))

    return chunk_time_ranges_s


# -- hdf5 util


def batched_h5_read(
    dataset: h5py.Dataset,
    indices: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    show_progress: bool = False,
) -> np.ndarray:
    if mask is None:
        assert slice is not None
        mask = np.zeros(len(dataset), dtype=bool)
        mask[indices] = 1
    return _read_by_chunk(mask, dataset, show_progress=show_progress)


def _read_by_chunk(
    mask: np.ndarray, dataset: h5py.Dataset, show_progress=True
) -> np.ndarray:
    """
    mask : boolean array of shape dataset.shape[:1]
    dataset : chunked h5py.Dataset
    """
    assert mask.dtype.kind == "b"
    assert mask.shape[0] == dataset.shape[0]
    out = np.empty((mask.sum(), *dataset.shape[1:]), dtype=dataset.dtype)
    n = 0
    for sli, dsli in yield_chunks(dataset, show_progress):
        m = np.flatnonzero(mask[sli])
        nm = m.size
        if not nm:
            continue
        x = dsli[m]
        out[n : n + nm] = x
        n += nm
    return out


def yield_chunks(
    dataset: h5py.Dataset | np.ndarray,
    show_progress=True,
    desc_prefix: str | None = None,
    fallback_chunk_length=4096,
) -> Generator[tuple[slice, np.ndarray], None, None]:
    """Iterate chunks of an h5py dataset (or np.ndarray)

    The dataset can either not be chunked or chunked only on the first axis.
    """
    if not hasattr(dataset, "chunks") or dataset.chunks is None:
        chunks = (
            slice(s, min(s + fallback_chunk_length, len(dataset)))
            for s in range(0, len(dataset), fallback_chunk_length)
        )
    else:
        assert isinstance(dataset, h5py.Dataset)
        for c, s in zip(dataset.chunks[1:], dataset.shape[1:], strict=True):
            if c == s:
                continue
            raise ValueError(
                f"Dataset {dataset} can only be chunked on the first axis. "
                f"Found {dataset.chunks=} with {dataset.shape=}."
            )

        chunks = dataset.iter_chunks()
        # throw away slices along other axes
        chunks = (chunk[0] for chunk in chunks)

    if show_progress:
        desc = getattr(dataset, "name", "")
        if desc_prefix:
            desc = f"{desc_prefix} {desc}".strip()
        if getattr(dataset, "chunks", None) is None:
            n_chunks = int(np.ceil(dataset.shape[0] / fallback_chunk_length))
        else:
            assert isinstance(dataset, h5py.Dataset)
            n_chunks = int(np.ceil(dataset.shape[0] / dataset.chunks[0]))
        chunks = progbar(chunks, total=n_chunks, desc=desc)

    for sli in chunks:
        yield sli, dataset[sli]


def yield_masked_chunks(
    mask: np.ndarray | None,
    dataset: h5py.Dataset | np.ndarray,
    show_progress: bool = True,
    desc_prefix=None,
) -> Generator[tuple[slice, np.ndarray], None, None]:
    offset = 0
    if mask is not None:
        assert mask.dtype.kind == "b"
    for sli, data in yield_chunks(
        dataset, show_progress=show_progress, desc_prefix=desc_prefix
    ):
        if mask is not None:
            source_ixs = np.flatnonzero(mask[sli])
            nsrc = source_ixs.size
            data = data[source_ixs]
        else:
            nsrc = data.shape[0]
        dest_ixs = slice(offset, offset + nsrc)
        yield dest_ixs, data
        offset += nsrc


# -- misc


def reconstruct_amplitude_vectors(
    sorting: DARTsortSorting,
    tpca_dataset="collisioncleaned_tpca_features",
    out_dataset="amplitude_vectors",
    kind="ptp",
    show_progress: bool = True,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
):
    from .spiketorch import ptp

    pca = get_tpca(sorting=sorting)
    with h5py.File(sorting.parent_h5_path, "r+") as h5:
        ind = h5[tpca_dataset]
        outd = h5.require_dataset(
            out_dataset, shape=(ind.shape[0], ind.shape[2]), dtype=ind.dtype
        )
        for sli, x in yield_chunks(
            ind, show_progress=show_progress, desc_prefix=out_dataset
        ):
            x = torch.as_tensor(x)
            y = pca.force_reconstruct(x)
            if kind == "peak":
                z = y.abs().amax(dim=1)
            elif kind == "ptp":
                z = ptp(y, dim=1)
            else:
                panic(kind)
            outd[sli] = z


def get_tpca_norms(
    sorting: DARTsortSorting,
    tpca_dataset="collisioncleaned_tpca_features",
    out_dataset: str | None = "collisioncleaned_tpca_rms",
    show_progress: bool = False,
):
    mode = "r+" if out_dataset is not None else "r"
    with h5py.File(sorting.parent_h5_path, mode) as h5:
        ind = h5[tpca_dataset]
        if out_dataset is not None:
            outd = h5.create_dataset(
                out_dataset, shape=(ind.shape[0],), dtype=ind.dtype
            )
        else:
            outd = np.empty(shape=(ind.shape[0],), dtype=ind.dtype)
        for sli, x in yield_chunks(
            ind, show_progress=show_progress, desc_prefix=out_dataset
        ):
            x = torch.asarray(x)
            nna = x[:, 0, :].isfinite().sum(1)
            ms = x.square_().sum(1).nan_to_num_().sum(1).div_(nna)
            outd[sli] = ms.sqrt_()
    return outd


def interpolate_main_channel_amplitudes(
    sorting: DARTsortSorting,
    motion: "MotionInfo",
    amplitude_vectors_dataset="amplitude_vectors",
    out_dataset="motion_corrected_amplitudes",
    interp_params: InterpolationParams | None = None,
    motion_depth_mode: Literal["channel", "localization"] = "channel",
    computation_cfg: ComputationConfig | None = None,
    show_progress: bool = True,
):
    from .drift_util import get_stable_channels
    from .interpolation_util import StableFeaturesInterpolator, pad_geom
    from .multiprocessing_util import handle_negative_jobs
    from .waveform_util import single_channel_index

    computation_cfg = ensure_computation_config(computation_cfg)
    if interp_params is None:
        interp_params = default_clustering_features_cfg.interp_params
    device = computation_cfg.actual_device()

    shifts, n_pitches_shift = motion.pitch_shifts(
        sorting=sorting, motion_depth_mode=motion_depth_mode
    )
    mainchan_ci = single_channel_index(len(motion.geom))
    _, workers = handle_negative_jobs(computation_cfg.n_jobs_small)
    target_channels, *_ = get_stable_channels(
        motion=motion,
        channels=sorting.channels,
        channel_index=mainchan_ci,
        n_pitches_shift=n_pitches_shift,
        workers=workers,
    )
    target_channels = torch.as_tensor(target_channels)
    assert target_channels.shape == (len(sorting), 1)  # just one channel here
    channels = torch.as_tensor(sorting.channels)

    with h5py.File(sorting.parent_h5_path, "r+") as h5:
        ind = h5[amplitude_vectors_dataset]
        outd = h5.create_dataset(out_dataset, shape=(ind.shape[0],), dtype=ind.dtype)
        dtype = torch.from_numpy(np.empty((), dtype=ind.dtype)).dtype
        erp = StableFeaturesInterpolator(
            source_geom=pad_geom(motion.geom, dtype=dtype, device=device),
            target_geom=pad_geom(motion.rgeom, dtype=dtype, device=device),
            channel_index=torch.as_tensor(
                cast(h5py.Dataset, h5["channel_index"])[:], device=device
            ),
            params=interp_params,
        )
        shifts = torch.as_tensor(shifts, dtype=dtype)
        for sli, x in yield_chunks(
            ind, show_progress=show_progress, desc_prefix=out_dataset
        ):
            # kernel interpolation wants a feature dim, so add a singleton one
            x = torch.asarray(x, device=device, dtype=dtype)[:, None]
            y = erp.interp(
                features=x,
                source_main_channels=channels[sli].to(device),
                target_channels=target_channels[sli],
                source_shifts=shifts[sli].to(device),
                allow_destroy=True,
            )
            outd[sli] = y[:, 0, 0].numpy(force=True)


# -- residual


def extract_random_snips(
    rg: int | np.random.Generator,
    chunk: np.ndarray | torch.Tensor,
    n: int,
    sniplen: int,
) -> tuple[np.ndarray | torch.Tensor, np.ndarray]:
    """Grab n (or as many as can fit) random non-overlapping snips from chunk."""
    rg = np.random.default_rng(rg)

    # we can extract at most this many snips
    n = min(n, chunk.shape[0] // sniplen)
    if not n:
        if torch.is_tensor(chunk):
            chunk = chunk.numpy(force=True)
        r_empty = np.empty((0, sniplen, chunk.shape[1]), dtype=chunk.dtype)
        t_empty = np.empty((0,), dtype=np.int64)
        return r_empty, t_empty

    # how many samples will not be covered
    empty_len = chunk.shape[0] - sniplen * n
    assert empty_len >= 0

    # sample points spaced by sniplen + deltaj, where sum of
    # delta is <= empty_len. use an extra slack diff for the <.
    if empty_len == 0:
        delta = np.zeros((n + 1,), dtype=np.int64)
    else:
        delta = rg.integers(0, empty_len, size=n + 1)
    delta.sort()
    delta = np.diff(delta)[:n]
    times = np.cumsum(delta + sniplen) - sniplen
    tixs = times[:, None] + np.arange(sniplen)
    return chunk[tixs], times


# -- dataset subsampling


def subsample_waveforms(
    hdf5_filename: str | Path | None = None,
    fit_sampling: Literal["random", "amp_reweighted"] = "random",
    random_state: int | np.random.Generator = 0,
    n_waveforms_fit=10_000,
    voltages_dataset_name="collisioncleaned_voltages",
    waveforms_dataset_name: str | Sequence[str] = "collisioncleaned_waveforms",
    fit_max_reweighting=4.0,
    log_voltages=True,
    subsample_by_weighting=False,
    fixed_property_keys=("channels", "times_seconds"),
    replace=True,
    h5=None,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Subsample waveform datasets, returning them keyed by dataset name.

    Multiple dataset names may be passed, in which case they are all read at the
    same subsampled indices, so that they correspond to each other and to the
    returned fixed properties.
    """
    random_state = np.random.default_rng(random_state)
    if isinstance(waveforms_dataset_name, str):
        waveforms_dataset_name = [waveforms_dataset_name]

    need_open = h5 is None
    if need_open and hdf5_filename is not None:
        hdf5_filename = ensure_path(hdf5_filename, strict=True)
        h5 = h5py.File(hdf5_filename)
    elif need_open:
        raise ValueError("Need h5 or hdf5_filename.")
    assert h5 is not None

    try:
        channels: np.ndarray = h5["channels"][:]
        n_wf = channels.shape[0]
        if not n_wf:
            emptyi = torch.tensor([], dtype=torch.long)
            empty = {k: torch.zeros(h5[k].shape) for k in waveforms_dataset_name}
            return empty, dict(channels=emptyi)
        weights = fit_reweighting(
            h5=h5,
            log_voltages=log_voltages,
            fit_sampling=fit_sampling,
            fit_max_reweighting=fit_max_reweighting,
            voltages_dataset_name=voltages_dataset_name,
        )
        for k in fixed_property_keys:
            assert k in h5, k
        if n_wf > n_waveforms_fit and not subsample_by_weighting:
            choices = random_state.choice(
                n_wf, p=weights, size=n_waveforms_fit, replace=replace
            )
            if not replace:
                choices.sort()
                waveforms = {
                    k: batched_h5_read(h5[k], choices, show_progress=True)
                    for k in waveforms_dataset_name
                }
                if weights is not None:
                    weights = weights[choices]
                fixed_properties = {
                    k: batched_h5_read(h5[k], choices) for k in fixed_property_keys
                }
            else:
                uchoices, ichoices = np.unique(choices, return_inverse=True)
                waveforms = {
                    k: batched_h5_read(h5[k], uchoices, show_progress=True)[ichoices]
                    for k in waveforms_dataset_name
                }
                if weights is not None:
                    weights = weights[uchoices[ichoices]]
                fixed_properties = {
                    k: batched_h5_read(h5[k], uchoices) for k in fixed_property_keys
                }
                fixed_properties = {k: v[ichoices] for k, v in fixed_properties.items()}
        else:
            waveforms = {k: h5[k][:] for k in waveforms_dataset_name}
            fixed_properties = {k: h5[k][:] for k in fixed_property_keys}
    finally:
        if need_open:
            h5.close()
        del h5

    device = torch.device(device)
    waveformsr = {k: torch.as_tensor(v) for k, v in waveforms.items()}
    n = len(next(iter(waveformsr.values())))
    fixed_properties = {
        k: torch.as_tensor(v, device=device) for k, v in fixed_properties.items()
    }
    if subsample_by_weighting and weights is not None:
        fixed_properties["weights"] = torch.as_tensor(weights, device=device)
    elif subsample_by_weighting:
        fixed_properties["weights"] = torch.ones(n, device=device)

    return waveformsr, fixed_properties


def fit_reweighting(
    voltages: np.ndarray | torch.Tensor | None = None,
    h5: h5py.File | None = None,
    hdf5_path=None,
    log_voltages=True,
    fit_sampling: Literal["random", "amp_reweighted"] = "random",
    fit_max_reweighting=4.0,
    voltages_dataset_name="voltages",
) -> np.ndarray | None:
    if fit_sampling == "random":
        return None
    assert fit_sampling == "amp_reweighted"

    if voltages is None:
        if h5 is not None:
            voltages: np.ndarray = h5[voltages_dataset_name][:]
        elif hdf5_path is not None:
            with h5py.File(hdf5_path) as h5:  # noqa: PLR1704
                voltages: np.ndarray = h5[voltages_dataset_name][:]
        else:
            panic()
    assert isinstance(voltages, np.ndarray)

    from ..clustering.density import get_smoothed_density

    if isinstance(voltages, torch.Tensor):
        v = voltages.numpy(force=True)
    else:
        v = voltages
    del voltages

    if log_voltages:
        sign = np.sign(v)
        v = sign * np.log(np.abs(v) + 1e-5)
    v = np.nan_to_num(v)
    sigma = 1.06 * v.std() * np.power(len(v), -0.2)
    assert np.isfinite(sigma)
    dens: np.ndarray = get_smoothed_density(v[:, None], sigma=sigma)
    assert isinstance(dens, np.ndarray)
    sample_p = dens.mean() / dens
    sample_p = sample_p.clip(1.0 / fit_max_reweighting, fit_max_reweighting)
    sample_p = sample_p.astype(np.float64)  # ensure double before normalizing
    sample_p /= sample_p.sum()
    return sample_p


def divide_randomly(
    n_things: int,
    n_bins: int,
    rg: int | np.random.Generator,
    pad_to_more_bins: int | None = None,
    bin_limit: int | None = None,
) -> np.ndarray:
    """Randomly divide n_things among n_bins, with optional zero padding on the right."""
    things_per_bin = np.zeros(n_bins, dtype=np.int64)
    n_even_split = n_things // n_bins
    things_per_bin += n_even_split
    n_things_remaining = n_things - n_bins * n_even_split
    assert n_things_remaining >= 0
    if n_things_remaining:
        rg = np.random.default_rng(rg)
        choices = rg.choice(n_bins, size=n_things_remaining)
        np.add.at(things_per_bin, choices, 1)
    assert things_per_bin.sum() == n_things

    if not pad_to_more_bins:
        return things_per_bin
    assert pad_to_more_bins >= n_bins
    pad = pad_to_more_bins - n_bins
    if not pad:
        return things_per_bin

    if bin_limit:
        # if we missed some things, spread them over the pad bins
        things_per_bin = np.minimum(things_per_bin, bin_limit)
        remaining = n_things - things_per_bin.sum()
        padding = divide_randomly(remaining, pad, rg)
        things_per_bin = np.concatenate([things_per_bin, padding])
    else:
        things_per_bin = np.pad(things_per_bin, [(0, pad)])

    assert things_per_bin.shape == (pad_to_more_bins,)
    assert things_per_bin.sum() == n_things

    return things_per_bin


def _gmm_remap_on_disk(hdf5_path: Path, remap: np.ndarray, default_len=4096 * 64):
    """Remap the gmm_* and labels datasets in place, chunk by chunk

    Before remapping, labels must be the top candidate wherever they're >= 0, and this is checked.
    """
    new_K = remap.max() + 1
    with h5py.File(hdf5_path, "r+") as h5:
        cd = h5["gmm_candidates"]
        ld = h5["gmm_log_liks"]
        rd = h5["gmm_responsibilities"]
        labd = h5["labels"]

        chunk_len = default_len
        for dd in (cd, ld, rd, labd):
            if dd.chunks is None:
                continue
            for c, s in zip(dd.chunks[1:], dd.shape[1:], strict=True):
                if c != s:
                    raise ValueError(f"{dd.shape=} {dd.chunks=}")
            chunk_len = max(dd.chunks[0], chunk_len)
            if chunk_len % dd.chunks[0]:
                logger.warning(f"Unaligned {chunk_len=} {dd.chunks=}")

        n = cd.shape[0]
        assert n == ld.shape[0] == rd.shape[0] == labd.shape[0]
        for i0 in range(0, n, chunk_len):
            i1 = min(i0 + chunk_len, n)
            labels = labd[i0:i1]
            labeled = labels >= 0
            if not np.array_equal(labels[labeled], cd[i0:i1, 0][labeled]):
                raise ValueError(
                    f"{hdf5_path}'s labels are not its top gmm_candidates, so "
                    "they are in different unit ID spaces and can't be remapped."
                )

        for i0 in range(0, n, chunk_len):
            i1 = min(i0 + chunk_len, n)

            cand = cd[i0:i1]
            apply_label_remapping_in_place(cand, remap, allow_over=True)
            resp = rd[i0:i1]
            loglik = ld[i0:i1]
            vacuum_neg_candidate_prob(new_K, cand, resp, loglik)
            labels = labd[i0:i1]
            apply_label_remapping_in_place(labels, remap)

            cd[i0:i1] = cand
            rd[i0:i1] = resp
            ld[i0:i1] = loglik
            labd[i0:i1] = labels


@numba.njit(parallel=True)
def vacuum_neg_candidate_prob(
    n_units: int, cand: np.ndarray, resp: np.ndarray, loglik: np.ndarray
):
    for s in numba.prange(cand.shape[0]):
        spike_cand = cand[s]
        # vacuum into noise component
        # this is partly to handle stuff that was missed before getting here
        # from flatten, for example
        for j in range(cand.shape[1]):
            if 0 <= spike_cand[j] < n_units:
                continue
            rsj = resp[s, j]
            resp[s, -1] += rsj
            resp[s, j] = 0.0
            loglik[s, j] = -np.inf


def pos_int_unique_and_counts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """np.unique specialized to integer data

    Counts only entries >= 0 (i.e. ignores -1s, but also returns
    their count separately).

    Arguments
    ---------
    x: integer array

    Returns
    -------
    unique: np.ndarray
    counts: np.ndarray
    neg_count: int
    """
    assert x.dtype.kind in ("i", "u")
    if not x.size:
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty, 0
    if x.ndim > 1:
        assert x.flags.c_contiguous
        x = x.ravel()
    counts, neg_count = _pos_int_counts(x)
    unique = np.flatnonzero(counts)
    counts = counts[unique]
    return unique, counts, neg_count


@numba.njit(nogil=True, parallel=True)
def _pos_int_counts(x: np.ndarray) -> tuple[np.ndarray, int]:
    K = int(x.max() + 1)

    if K <= 0:
        return np.zeros((K,), dtype=np.int64), x.shape[0]

    num_threads = numba.get_num_threads()
    # Create an isolated accumulation space for every thread
    tcounts = np.zeros((num_threads, K), dtype=np.int64)
    neg_count = 0
    for i in numba.prange(x.shape[0]):
        xi = x[i]
        if xi < 0:
            neg_count += 1
            continue

        ti = numba.get_thread_id()
        tcounts[ti, xi] += 1

    counts = tcounts.sum(0)
    return counts, neg_count


def flatten_remapping(units: np.ndarray, K: int | None = None) -> np.ndarray:
    """The array which (when indexed by >=0 labels) flattens the ID space."""
    if K is None:
        K = int(units.max() + 1)
    dtype = units.dtype if units.dtype.kind == "i" else np.int64
    remap = np.full((K,), -1, dtype=dtype)
    remap[units] = np.arange(len(units))
    return remap


@numba.njit(nogil=True, parallel=True)
def count_not_sorted(x: np.ndarray) -> int:
    count = 0
    for i in numba.prange(x.shape[0] - 1):
        if x[i] > x[i + 1]:
            count += 1
    return count


def apply_label_remapping_in_place(
    labels: np.ndarray, remapping: np.ndarray, allow_over: bool = False
):
    """Remap a label space in place

    Ignores -1s in labels.

    If remapping is shorter than some large entries of labels,
    that is allowed if allow_over, but beware those will map
    to -1 (which is the intended behavior of the caller if they
    are using that flag).

    Arguments
    ---------
    labels : np.ndarray
        Any shape. Will be flattened internally.
    remapping: np.ndarray
        labels[j] <- remapping[labels[j]]
        So, remapping should be -1 to delete something.
        If labels[j] was <0 or >remapping.shape[0]-1, result will be -1.
    allow_over: bool
        If False, raise if there were invalid positive indices
    """
    if not labels.flags.c_contiguous:
        raise NotImplementedError()
    over_count = _apply_remapping_and_count_over(labels.ravel(), remapping)
    if not allow_over and over_count > 0:
        raise ValueError(f"Found {over_count} too-big labels.")


@numba.njit(nogil=True, parallel=True)
def _apply_remapping_and_count_over(labels: np.ndarray, remapping: np.ndarray) -> int:
    over_count = 0
    K = remapping.shape[0]
    for i in numba.prange(labels.shape[0]):
        li = labels[i]
        if li < 0:
            continue
        if li >= K:
            over_count += 1
            labels[i] = -1
            continue
        labels[i] = remapping[li]
    return over_count


@numba.njit(nogil=True)
def welford_by_label_1d(
    labels: np.ndarray, x: np.ndarray, mean: np.ndarray, count: np.ndarray
):
    # deliberately not parallel!
    for i in range(labels.shape[0]):
        li = labels[i]
        if li < 0:
            continue
        xi = float(x[i])

        cli = count[li]
        cli += 1.0
        count[li] = cli
        mean[li] += (xi - mean[li]) / cli
