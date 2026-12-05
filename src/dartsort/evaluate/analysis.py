"""Deeper object-oriented interaction with sorter data

This is meant to make implementing plotting code easier: this
code becomes the model in a MVC framework, and vis/unit.py can
implement a view and controller.

This should also make it easier to compute drift-aware metrics
(e.g., d' using registered templates and shifted waveforms).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import spikeinterface.core as sc
import torch
from sklearn.decomposition import PCA

from ..clustering.agglomerate import HAVE_KDEPY, QDAResult, qda, template_distances
from ..templates import TemplateData
from ..util import job_util, logging_util
from ..util.data_util import (
    DARTsortSorting,
    get_tpca,
    sorting_isis,
    try_get_model_dir,
)
from ..util.drift_util import (
    get_stable_channels,
    get_waveforms_on_static_channels,
)
from ..util.internal_config import (
    ClusteringFeaturesConfig,
    ComputationConfig,
    TemplateConfig,
    TemplateMergeConfig,
    default_clustering_features_cfg,
    raw_template_cfg,
)
from ..util.interpolation_util import StableFeaturesInterpolator, pad_geom
from ..util.motion import MotionInfo
from ..util.py_util import databag, panic
from ..util.spikeio import read_waveforms_channel_index
from ..util.waveform_util import make_channel_index

logger = logging_util.get_logger(__name__)
vis_distance_merge_cfg = TemplateMergeConfig(min_spatial_cosine=0.8)


@dataclass
class DARTsortAnalysis:
    """Stores all relevant properties for a drift-aware waveform analysis"""

    sorting: DARTsortSorting
    recording: sc.BaseRecording
    quality_df: pd.DataFrame
    template_data: TemplateData | None
    coarse_template_data: TemplateData | None
    motion: MotionInfo
    merge_distances: np.ndarray | None
    merge_lags: np.ndarray | None
    merge_r2: np.ndarray | None
    geom: np.ndarray
    registered_geom: np.ndarray
    extract_channel_index: np.ndarray | None
    vis_channel_index: np.ndarray
    read_channel_index: np.ndarray
    xyza: np.ndarray | None
    x: np.ndarray | None
    z: np.ndarray | None
    registered_z: np.ndarray | None
    shifting: bool
    probe_disp: np.ndarray | None
    stable_vis_channels: np.ndarray | None
    times_seconds: np.ndarray | None
    amplitudes: np.ndarray | None
    unit_ids: np.ndarray
    spike_counts: np.ndarray
    amplitude_vectors: np.ndarray | None
    erp: StableFeaturesInterpolator | None
    qda: QDAResult | None
    sklearn_tpca: PCA | None
    tpca_temporal_slice: slice
    name: str | None = None
    vis_radius: float = 50.0
    trough_offset_samples: int = 42
    spike_length_samples: int = 121
    tpca_features_dset: str = "collisioncleaned_tpca_features"

    @classmethod
    def from_sorting(
        cls,
        recording: sc.BaseRecording,
        sorting: DARTsortSorting,
        motion: MotionInfo | None = None,
        name: str | None = None,
        template_data: TemplateData | None = None,
        template_cfg: TemplateConfig | None = raw_template_cfg,
        template_merge_cfg: TemplateMergeConfig = vis_distance_merge_cfg,
        clustering_features_cfg: ClusteringFeaturesConfig = default_clustering_features_cfg,
        computation_cfg: ComputationConfig | None = None,
        allow_qda: bool = True,
        vis_radius: float = 50.0,
        vis_neighborhood_p: float = np.inf,
        featurization_pipeline_pt=None,
        try_backup_localization=(
            "point_source_localizations",
            "localizations",
            "positions",
        ),
        compute_extensions=("correlograms",),
        estimate_si_sparsity=False,
        try_backup_amplitudes=("amplitudes", "ptp_amplitudes"),
        quality_metrics=(
            "sliding_rp_violation",
            "isi_violation",
            "presence_ratio",
            "firing_rate",
            "num_spikes",
        ),
    ):
        """Try to re-load as much info as possible from the sorting itself

        Templates are re-computed if labels are not the same as in h5
        or if the template npz does not exist.
        """
        computation_cfg = job_util.ensure_computation_config(computation_cfg)
        has_hdf5 = sorting.parent_h5_path is not None

        if motion is None:
            # no-drift motion
            motion = MotionInfo.from_motion_est(geom=recording.get_channel_locations())

        if has_hdf5:
            try:
                tpca = get_tpca(
                    sorting, featurization_pipeline_pt=featurization_pipeline_pt
                )
            except (ValueError, FileNotFoundError):
                tpca = None
        else:
            tpca = None
        if has_hdf5 and vis_radius and tpca is not None:
            sklearn_tpca = tpca.to_sklearn()
            tpca_temporal_slice = sklearn_tpca.temporal_slice
        else:
            sklearn_tpca = None
            tpca_temporal_slice = slice(None)

        model_dir = try_get_model_dir(sorting)
        if template_data is not None:
            pass
        elif has_hdf5 and model_dir is not None:
            template_npz = model_dir / "template_data.npz"
            can_reload = sorting.has_persistent_labels()
            if can_reload and sorting.has_dataset("template_inds"):
                assert sorting.labels is not None
                can_reload = np.array_equal(sorting.labels, sorting.template_inds)
            if can_reload and template_npz.exists():
                logger.info(f"Reloading templates from {template_npz}...")
                template_data = TemplateData.from_npz(template_npz)

        if template_data is None and template_cfg is not None:
            template_data = TemplateData.from_config(
                recording=recording,
                sorting=sorting,
                template_cfg=template_cfg,
                overwrite=False,
                motion=motion,
                computation_cfg=computation_cfg,
            )

        if template_data is not None:
            coarse_template_data = template_data.coarsen()
            dres = template_distances(
                sorting=sorting,
                recording=recording,
                motion=motion,
                template_data=coarse_template_data,
                template_merge_cfg=template_merge_cfg,
                template_cfg=template_cfg,
                computation_cfg=computation_cfg,
                allow_whitening_fail=True,
            )
            merge_distances = dres.distances
            merge_lags = dres.shifts
            merge_r2 = dres.r2
            trough_offset_samples = template_data.trough_offset_samples
            spike_length_samples = template_data.spike_length_samples
        else:
            trough_offset_samples = spike_length_samples = 0
            coarse_template_data = merge_distances = merge_lags = merge_r2 = None

        if (
            allow_qda
            and HAVE_KDEPY
            and template_data is not None
            and hasattr(sorting, "gmm_candidates")
        ):
            assert sorting.labels is not None
            c0 = sorting.gmm_candidates[:, 0]
            lk = np.flatnonzero(sorting.labels >= 0)
            is_gmm = np.array_equal(c0[lk], sorting.labels[lk])
            if is_gmm:
                logger.info("Analyze GMM.")
                assert merge_distances is not None
                qdares = qda(
                    mask=None,
                    sorting=sorting,
                    computation_cfg=computation_cfg,
                    show_progress=True,
                )
            else:
                qdares = None
        else:
            qdares = None

        channel_index = getattr(sorting, "channel_index", None)
        amplitudes = xyza = None
        for adn in [clustering_features_cfg.amplitudes_dataset_name] + list(
            try_backup_amplitudes
        ):
            amplitudes = getattr(sorting, adn, None)
            if amplitudes is not None:
                break
        amplitude_vecs = getattr(
            sorting, clustering_features_cfg.amplitude_vectors_dataset_name, None
        )
        for ldn in [clustering_features_cfg.localizations_dataset_name] + list(
            try_backup_localization
        ):
            xyza = getattr(sorting, ldn, None)
            if xyza is not None and xyza.shape[1] == 2:
                x, z = xyza.T
                xyza = np.c_[x, np.zeros_like(x), z, np.zeros_like(x)]
            if xyza is not None:
                break
        tpca_features_dset = clustering_features_cfg.pca_dataset_name
        times_seconds = getattr(sorting, "times_seconds", None)
        assert times_seconds is not None
        if xyza is not None:
            x = xyza[:, 0]
            z = xyza[:, 2]
            reg_z = motion.correct_s(times_seconds, z)
        else:
            x = z = reg_z = None

        vis_channel_index = make_channel_index(
            geom=motion.rgeom,
            radius=vis_radius,
            p=vis_neighborhood_p,
            to_torch=False,
        )
        probe_disp, n_pitches_shift = motion.pitch_shifts(sorting=sorting)

        device = computation_cfg.actual_device()
        if vis_radius and channel_index is not None:
            erp = StableFeaturesInterpolator(
                source_geom=pad_geom(motion.geom, device=device),
                target_geom=pad_geom(motion.rgeom, device=device),
                channel_index=torch.asarray(channel_index, device=device),
                params=clustering_features_cfg.interp_params,
            )
            schan_res = get_stable_channels(
                motion=motion,
                channels=sorting.channels,
                channel_index=channel_index,
                core_radius=vis_radius,
                n_pitches_shift=n_pitches_shift,
            )
            stable_vis_channels = schan_res[3]
        else:
            erp = None
            stable_vis_channels = None

        orig_geom_vis_channel_index = make_channel_index(
            geom=motion.geom,
            radius=vis_radius,
            p=vis_neighborhood_p,
            to_torch=False,
        )
        if channel_index is None:
            channel_index = orig_geom_vis_channel_index

        if channel_index.shape[1] < orig_geom_vis_channel_index.shape[1]:
            read_channel_index = orig_geom_vis_channel_index
        else:
            read_channel_index = channel_index

        unit_ids, spike_counts = np.unique(sorting.labels, return_counts=True)  # type: ignore
        spike_counts = spike_counts[unit_ids >= 0]
        unit_ids = unit_ids[unit_ids >= 0]

        analyzer = sorting.to_sorting_analyzer(
            recording=recording,
            template_data=template_data,
            motion=motion,
            features_cfg=clustering_features_cfg,
            compute_extensions_if_templates=None,
            compute_extensions=compute_extensions,
            estimate_si_sparsity=estimate_si_sparsity,
        )
        analyzer.compute("quality_metrics", metric_names=quality_metrics)
        qc_df = analyzer.get_extension("quality_metrics").get_data()
        qc_df = qc_df.fillna({"sliding_rp_violation": 0.0})

        return cls(
            sorting=sorting,
            recording=recording,
            template_data=template_data,
            quality_df=qc_df,
            coarse_template_data=coarse_template_data,
            motion=motion,
            merge_distances=merge_distances,
            merge_lags=merge_lags,
            merge_r2=merge_r2,
            geom=motion.geom,
            registered_geom=motion.rgeom,
            extract_channel_index=channel_index,
            vis_channel_index=vis_channel_index,
            read_channel_index=read_channel_index,
            probe_disp=probe_disp,
            stable_vis_channels=stable_vis_channels,
            xyza=xyza,
            x=x,
            z=z,
            registered_z=reg_z,
            shifting=motion.drifting,
            times_seconds=times_seconds,
            amplitudes=amplitudes,
            amplitude_vectors=amplitude_vecs,
            erp=erp,
            qda=qdares,
            sklearn_tpca=sklearn_tpca,
            tpca_temporal_slice=tpca_temporal_slice,
            name=name,
            vis_radius=vis_radius,
            trough_offset_samples=trough_offset_samples,
            spike_length_samples=spike_length_samples,
            tpca_features_dset=tpca_features_dset,
            unit_ids=unit_ids,
            spike_counts=spike_counts,
        )

    def in_unit(self, unit_id, at_most: int | None = None):
        assert self.sorting.labels is not None
        m = np.flatnonzero(np.isin(self.sorting.labels, unit_id))
        if bool(at_most) and (at_most < m.shape[0]):
            m = np.random.default_rng(0).choice(m, size=at_most, replace=False)
            m.sort()
        return m

    def in_template(self, template_index):
        template_indices = getattr(self.sorting, "template_inds", None)
        assert template_indices is not None
        return np.flatnonzero(np.isin(template_indices, template_index))

    def unit_template_indices(self, unit_id):
        assert self.template_data is not None
        return np.flatnonzero(self.template_data.unit_ids == unit_id)

    def unit_amplitudes(self, unit_id=None):
        assert self.template_data is not None
        if unit_id is not None:
            return np.ptp(self.template_data.unit_templates(unit_id))
        amplitudes = np.zeros(self.sorting.unit_ids.shape)
        for j, u in enumerate(self.sorting.unit_ids):
            temps = self.template_data.unit_templates(u)
            amplitudes[j] = np.ptp(np.nan_to_num(temps))
        return amplitudes

    def firing_rates(self):
        assert self.sorting.labels is not None
        assert np.array_equal(self.unit_ids, self.sorting.unit_ids)
        frs = self.spike_counts / self.recording.get_duration()
        return frs

    def named_feature(self, fname: str, which: slice | np.ndarray):
        if hasattr(self, fname):
            return getattr(self, fname)[which]
        else:
            return self.sorting.slice_feature_by_name(fname, mask=which)

    def has_localizations(self):
        return self.x is not None

    def has_pca(self):
        return self.sorting.has_dataset(self.tpca_features_dset)

    def summary_df(self):
        if hasattr(self, "_summary_df"):
            return self._summary_df
        df = self.quality_df.copy()
        uids = self.sorting.unit_ids
        if self.template_data is not None:
            df["ds_unit_amplitudes"] = pd.Series(
                index=uids, data=self.unit_amplitudes()
            )
        df["ds_firing_rates"] = pd.Series(index=uids, data=self.firing_rates())
        self._summary_df = df
        return df

    # cluster-dependent feature loading methods

    def unit_raw_waveforms(
        self,
        unit_id: int | None = None,
        which: np.ndarray | None = None,
        template_index: int | None = None,
        max_count=250,
        main_channel=None,
        random_seed=0,
        dtype=np.float32,
        to_main_channel=False,
    ) -> "WaveformsBag | None":
        """Load raw waveforms for visualization"""
        if which is not None:
            pass
        elif template_index is not None:
            assert template_index in self.unit_template_indices(unit_id)
            which = self.in_template(template_index)
        elif unit_id is not None:
            which = self.in_unit(unit_id)
        else:
            panic()

        if max_count is not None and which.size > max_count:
            rg = np.random.default_rng(random_seed)
            which = rg.choice(which, size=max_count, replace=False)
            which.sort()

        times = self.sorting.times_samples[which]
        mnt = self.trough_offset_samples
        mxt = self.recording.get_num_samples() - self.spike_length_samples
        which = which[times == times.clip(mnt, mxt)]

        if not which.size:
            return None

        # read waveforms from disk
        read_chans = self.sorting.channels[which]
        waveforms = read_waveforms_channel_index(
            recording=self.recording,
            times_samples=self.sorting.times_samples[which],
            channel_index=self.read_channel_index,
            main_channels=read_chans,
            trough_offset_samples=self.trough_offset_samples,
            spike_length_samples=self.spike_length_samples,
            fill_value=np.nan,
        )
        waveforms = waveforms.astype(dtype)

        if to_main_channel:
            waveforms, main_channel = self.unit_select_channels(
                unit_id=unit_id,
                which=which,
                waveforms=waveforms,
                read_chans=read_chans,
                main_channel=main_channel,
            )
            channels = self.vis_channel_index[main_channel]
            channels = np.broadcast_to(
                channels[None], (waveforms.shape[0], waveforms.shape[2])
            )
        else:
            channels = self.read_channel_index[read_chans]
            if main_channel is None:
                main_channel = self.unit_max_channel(unit_id)
        return WaveformsBag(
            which=which,
            waveforms=waveforms,
            main_channel=main_channel,
            geom=self.registered_geom,
            channel_index=self.vis_channel_index,
            temporal_slice=None,
            channels=channels,
        )

    def tpca_features(self, which: np.ndarray):
        assert self.erp is not None
        assert self.stable_vis_channels is not None
        assert self.probe_disp is not None
        features = self.sorting.slice_feature_by_name(
            self.tpca_features_dset, mask=which
        )
        device = self.erp.b.source_geom.device
        channels = torch.asarray(self.sorting.channels[which], device=device)
        shifts = torch.asarray(self.probe_disp[which], device=device)
        targ_chans = torch.asarray(self.stable_vis_channels[which], device=device)
        features = self.erp.interp(
            features=torch.asarray(features, device=device),
            source_main_channels=channels,
            target_channels=targ_chans,
            source_shifts=shifts.float(),
        )
        return features.numpy(force=True), targ_chans.numpy(force=True)

    def unit_tpca_waveforms(
        self,
        unit_id,
        which: np.ndarray | None = None,
        template_index=None,
        max_count=250,
        random_seed=0,
    ) -> "WaveformsBag | None":
        assert self.sklearn_tpca is not None
        if which is not None:
            pass
        elif template_index is not None:
            assert template_index in self.unit_template_indices(unit_id)
            which = self.in_template(template_index)
        elif unit_id is not None:
            which = self.in_unit(unit_id)
        else:
            panic()

        if max_count is not None and which.size > max_count:
            rg = np.random.default_rng(random_seed)
            which = rg.choice(which, size=max_count, replace=False)
            which.sort()

        if not which.size:
            return None

        tpca_embeds, channels = self.tpca_features(which=which)
        n, rank, c = tpca_embeds.shape
        tpca_embeds = tpca_embeds.transpose(0, 2, 1).reshape(n * c, rank)
        waveforms = np.full(
            (n * c, self.sklearn_tpca.components_.shape[1]),
            np.nan,
            dtype=tpca_embeds.dtype,
        )
        valid = np.flatnonzero(np.isfinite(tpca_embeds[:, 0]))
        waveforms[valid] = self.sklearn_tpca.inverse_transform(tpca_embeds[valid])
        t = waveforms.shape[1]
        waveforms = waveforms.reshape(n, c, t).transpose(0, 2, 1)

        return WaveformsBag(
            which=which,
            waveforms=waveforms,
            main_channel=self.unit_max_channel(unit_id),
            geom=self.registered_geom,
            channel_index=self.vis_channel_index,
            temporal_slice=self.tpca_temporal_slice,
            channels=channels,
        )

    def unit_pca_features(
        self,
        unit_id,
        rank=2,
        random_seed=0,
        max_count=500,
        max_wfs_fit=10_000,
        random_state=0,
    ):
        tpca_waves = self.unit_tpca_waveforms(
            unit_id,
            random_seed=random_seed,
            max_count=max_count,
        )
        if tpca_waves is None:
            return None, None

        waveforms = tpca_waves.waveforms
        if self.motion.drifting:
            assert tpca_waves.channels is not None
            uchans, cinv = np.unique(tpca_waves.channels, return_inverse=True)
            w = np.full_like(
                waveforms, shape=(*waveforms.shape[:2], uchans.size), fill_value=np.nan
            )
            np.put_along_axis(w, cinv[:, None], waveforms, axis=2)
            waveforms = w

        # remove chans with too little signal
        not_entirely_nan_channels = np.flatnonzero(
            np.isfinite(waveforms[:, 0]).mean(axis=0) > 0.05
        )
        if (
            not_entirely_nan_channels.size
            and not_entirely_nan_channels.size < waveforms.shape[2]
        ):
            waveforms = waveforms[:, :, not_entirely_nan_channels]

        waveforms = waveforms.reshape(len(waveforms), -1)
        no_nan = np.flatnonzero(~np.isnan(waveforms).any(axis=1))

        features = np.full((len(waveforms), rank), np.nan, dtype=waveforms.dtype)
        if no_nan.size < rank:
            return tpca_waves.which, features

        pca = PCA(rank, random_state=random_seed, whiten=True)
        if no_nan.size > max_wfs_fit:
            rg = np.random.default_rng(random_state)
            choices = rg.choice(no_nan, size=max_wfs_fit, replace=False)
            choices.sort()
            pca.fit(waveforms[choices])
            # features[no_nan] = pca.transform(waveforms[no_nan])
        else:
            # features[no_nan] = pca.fit_transform(waveforms[no_nan])
            pca.fit(waveforms[no_nan])
        features = pca.transform(
            np.where(np.isfinite(waveforms), waveforms, pca.mean_[None])
        )
        return tpca_waves.which, features

    def unit_max_channel(self, unit_id) -> int:
        assert self.coarse_template_data is not None
        temp = self.coarse_template_data.unit_templates(unit_id)
        assert temp.ndim == 3, f"{self.name}: {unit_id=} {temp.shape=}"
        assert temp.shape[0] == np.atleast_1d(unit_id).size, (
            f"{self.name}: {unit_id=} {temp.shape=}"
        )

        which = self.in_unit(unit_id)
        if self.motion.drifting and hasattr(self.sorting, "channel_index"):
            assert self.z is not None
            assert self.registered_z is not None
            times_seconds = getattr(self.sorting, "times_seconds", None)
            assert times_seconds is not None
            _, n_pitches_shift = self.motion.pitch_shifts(
                depths_um=self.z[which],
                reg_depths_um=self.registered_z[which],
            )
            covered_chans = get_stable_channels(
                motion=self.motion,
                channels=self.sorting.channels[which],
                channel_index=self.sorting.channel_index,
                n_pitches_shift=n_pitches_shift,
            )[0]
        else:
            covered_chans = self.vis_channel_index[self.sorting.channels[which]]
        covered_chans = np.unique(covered_chans)
        covered_chans = covered_chans[covered_chans < len(self.vis_channel_index)]
        amp_vec = np.ptp(temp.mean(0), 0)
        max_chan = covered_chans[amp_vec[covered_chans].argmax()]
        return max_chan.item()

    def unit_select_channels(
        self,
        unit_id,
        which,
        waveforms,
        read_chans=None,
        main_channel=None,
    ):
        if read_chans is None:
            read_chans = self.sorting.channels[which]
        if main_channel is None:
            main_channel = self.unit_max_channel(unit_id)

        show_chans = self.vis_channel_index[main_channel]
        show_valid = show_chans < len(self.registered_geom)
        show_chans = show_chans[show_valid]

        if self.shifting:
            assert self.z is not None
            assert self.registered_z is not None
            times_seconds = getattr(self.sorting, "times_seconds", None)
            assert times_seconds is not None
            _, n_pitches_shift = self.motion.pitch_shifts(
                depths_um=self.z[which],
                reg_depths_um=self.registered_z[which],
            )
        else:
            n_pitches_shift = None

        waveforms_valid = get_waveforms_on_static_channels(
            waveforms=waveforms,
            geom=self.geom,
            n_pitches_shift=n_pitches_shift,
            main_channels=read_chans,
            channel_index=self.read_channel_index,
            target_channels=show_chans,
            registered_geom=self.registered_geom,
        )
        waveforms = np.full_like(
            waveforms_valid,
            shape=(*waveforms_valid.shape[:2], show_valid.size),
            fill_value=np.nan,
        )
        waveforms[:, :, show_valid] = waveforms_valid

        return waveforms, main_channel

    def nearby_coarse_templates(self, unit_id, n_neighbors=5):
        td = self.coarse_template_data
        assert td is not None
        assert self.merge_distances is not None

        unit_ix = np.flatnonzero(td.unit_ids == unit_id)
        assert unit_ix.shape[0] == 1
        unit_ix = unit_ix[0]
        unit_dists = self.merge_distances[unit_ix]
        distance_order = np.argsort(unit_dists)
        distance_order = np.concatenate(
            ([unit_ix], distance_order[distance_order != unit_ix])
        )
        # assert distance_order[0] == unit_ix
        neighb_ixs = distance_order[:n_neighbors]
        neighb_ids = td.unit_ids[neighb_ixs]
        neighb_dists = self.merge_distances[neighb_ixs[:, None], neighb_ixs[None, :]]
        neighb_coarse_templates = td.templates[neighb_ixs]
        return neighb_ixs, neighb_ids, neighb_dists, neighb_coarse_templates

    def spike_isis(self):
        return sorting_isis(self.sorting)

    def viol_rate(self, dt_ms=0.8):
        viol_rates = np.zeros(self.unit_ids.shape)
        for j, uid in enumerate(self.unit_ids):
            inu = self.in_unit(uid)
            if not inu.size > 1:
                continue
            t_ms = self.sorting.times_seconds[inu] * 1000
            isi = np.diff(t_ms)
            viol_rates[j] = (np.abs(isi) < dt_ms).mean()
        return viol_rates


@databag
class WaveformsBag:
    temporal_slice: slice | None
    which: np.ndarray
    waveforms: np.ndarray
    main_channel: int
    geom: np.ndarray
    channel_index: np.ndarray
    channels: np.ndarray | None
