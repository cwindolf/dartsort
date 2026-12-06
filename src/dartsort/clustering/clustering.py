import gc
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
import sklearn.cluster
import torch
from spikeinterface.core import BaseRecording

from ..util.data_util import DARTsortSorting, chunk_time_ranges, fit_reweighting
from ..util.internal_config import (
    ClusteringConfig,
    ComputationConfig,
    FitSamplingConfig,
    RefinementConfig,
    WaveformConfig,
    default_waveform_cfg,
)
from ..util.job_util import ensure_computation_config
from ..util.main_util import ds_save_intermediate_labels
from ..util.motion import MotionInfo
from ..util.multiprocessing_util import handle_negative_jobs
from ..util.torch_util import cleanup_and_log_gpu_usage
from . import (
    agglomerate,
    cluster_util,
    density,
    forward_backward,
    forward_mixture,
    kmeans,
    mixture,
    refine_util,
)
from .clustering_features import SimpleMatrixFeatures, StableWaveformFeatures

if TYPE_CHECKING:
    from ..transform.temporal_pca import BaseTemporalPCA

clustering_strategies: dict[str, "type[Clusterer]"] = {}
refinement_strategies: dict[str, "type[Refinement]"] = {}


def get_clusterer(
    clustering_cfg: ClusteringConfig | None = None,
    refinement_cfgs: Sequence[RefinementConfig | None] | None = None,
    computation_cfg: ComputationConfig | None = None,
    waveform_cfg: WaveformConfig = default_waveform_cfg,
    save_cfg=None,
    save_labels_dir=None,
    initial_name=None,
    refine_labels_fmt=None,
):
    if clustering_cfg is not None:
        if clustering_cfg.cluster_strategy not in clustering_strategies:
            raise ValueError(
                f"Unknown cluster_strategy={clustering_cfg.cluster_strategy}. "
                f"Options are: {', '.join(clustering_strategies.keys())}."
            )
        clus_strategy = clustering_cfg.cluster_strategy
    else:
        clus_strategy = "none"

    saving_labels = save_labels_dir is not None and (
        save_cfg is None or save_cfg.save_intermediate_labels
    )
    if not saving_labels:
        save_labels_dir = save_cfg = None

    C = clustering_strategies[clus_strategy]
    init_fmt = initial_name if (saving_labels and clustering_cfg is not None) else None
    clusterer = C.from_config(
        clustering_cfg,
        labels_fmt=init_fmt,
        computation_cfg=computation_cfg,
        waveform_cfg=waveform_cfg,
        save_labels_dir=save_labels_dir,
        save_cfg=save_cfg,
    )

    refinement_cfgs = refinement_cfgs or []
    for j, r_cfg in enumerate(refinement_cfgs):
        if r_cfg is None:
            continue

        strat = r_cfg.refinement_strategy
        if strat not in refinement_strategies:
            raise ValueError(
                f"Unknown refinement_strategy={strat}. "
                f"Options are: {', '.join(refinement_strategies.keys())}."
            )

        R = refinement_strategies[strat]
        rsave = saving_labels and strat != "none"
        if rsave and refine_labels_fmt is not None:
            stepfmt = f"_{j}_{strat}_{{stepname}}"
            r_fmt = refine_labels_fmt.format(stepname=stepfmt)
        else:
            r_fmt = None

        clusterer = R(
            clusterer,
            refinement_cfg=r_cfg,
            labels_fmt=r_fmt,
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_labels_dir=save_labels_dir,
            save_cfg=save_cfg,
        )

    return clusterer


class Clusterer:
    _needs_stable_features = False
    _needs_simple_features = False
    _needs_interpolated_features = False

    def __init__(
        self,
        computation_cfg: ComputationConfig | None = None,
        sampling_cfg: FitSamplingConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ):
        self.computation_cfg = computation_cfg
        self.sampling_cfg = sampling_cfg
        self.waveform_cfg = waveform_cfg
        self.computation_cfg = ensure_computation_config(computation_cfg)
        self.save_cfg = save_cfg
        self.save_labels_dir = save_labels_dir
        self.labels_fmt = labels_fmt

    def needs_simple_features(self):
        return self._needs_simple_features

    def needs_stable_features(self):
        return self._needs_stable_features

    def needs_interpolated_features(self):
        return self._needs_interpolated_features

    def __str__(self):
        return self.__class__.__name__

    @classmethod
    def from_config(
        cls,
        clustering_cfg: ClusteringConfig | None,
        computation_cfg: ComputationConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ) -> Self:
        if clustering_cfg is None:
            sampling_cfg = None
        else:
            sampling_cfg = clustering_cfg.sampling_cfg
        return cls(
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_cfg=save_cfg,
            save_labels_dir=save_labels_dir,
            labels_fmt=labels_fmt,
            sampling_cfg=sampling_cfg,
        )

    def handle_sampling(
        self, features: SimpleMatrixFeatures
    ) -> tuple[Literal[False], slice] | tuple[Literal[True], np.ndarray]:
        if features.keep_mask is not None:
            mask_ix = np.flatnonzero(features.keep_mask)
        else:
            mask_ix = None
        if self.sampling_cfg is None or features.n <= self.sampling_cfg.n_waveforms_fit:
            if mask_ix is not None:
                return True, mask_ix
            else:
                return False, slice(None)

        if mask_ix is not None:
            features = features.mask(mask_ix)

        weights = fit_reweighting(
            voltages=features.signed_amplitudes,
            fit_sampling=self.sampling_cfg.fit_sampling,
            fit_max_reweighting=self.sampling_cfg.fit_max_reweighting,
        )
        rg = np.random.default_rng(self.sampling_cfg.seed)
        ixs = rg.choice(
            features.n,
            size=self.sampling_cfg.n_waveforms_fit,
            p=weights,
            replace=False,
        )
        ixs.sort()
        if mask_ix is not None:
            ixs = mask_ix[ixs]
        return True, ixs

    def cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> DARTsortSorting:
        if features is None:
            assert not self.needs_simple_features()
        if stable_features is None:
            assert not self.needs_stable_features()
        labels = self._cluster(features, stable_features, sorting, recording, motion)
        sorting = sorting.ephemeral_replace(labels=labels)
        if self.labels_fmt and self.save_labels_dir is not None:
            assert "{" not in self.labels_fmt
            assert "}" not in self.labels_fmt
            ds_save_intermediate_labels(
                self.labels_fmt, sorting, self.save_labels_dir, self.save_cfg
            )
        return sorting

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        """Unused method but shows API."""
        del features, recording, motion
        if sorting.labels is None:
            return np.full_like(sorting.channels, -1)
        else:
            return sorting.labels


clustering_strategies["none"] = Clusterer


class RemoveLabelsClusterer(Clusterer):
    _needs_simple_features = False

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        del features, recording, motion
        return np.full_like(sorting.channels, -1)


clustering_strategies["remove_labels"] = RemoveLabelsClusterer


class ChannelSnapClusterer(Clusterer):
    _needs_simple_features = True

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        assert features is not None
        return cluster_util.closest_registered_channels(
            times_seconds=sorting.times_seconds,
            x=features.x,
            z_abs=features.z,
            z_reg=features.z_reg,
            motion=motion,
        )


clustering_strategies["channel_snap"] = ChannelSnapClusterer


class GridSnapClusterer(Clusterer):
    _needs_simple_features = True

    def __init__(self, grid_dx=15.0, grid_dz=15.0, **kwargs):
        super().__init__(**kwargs)
        self.grid_dx = grid_dx
        self.grid_dz = grid_dz

    @classmethod
    def from_config(
        cls,
        clustering_cfg: ClusteringConfig | None,
        computation_cfg: ComputationConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ) -> Self:
        assert clustering_cfg is not None
        return cls(
            grid_dx=clustering_cfg.grid_dx,
            grid_dz=clustering_cfg.grid_dz,
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_cfg=save_cfg,
            save_labels_dir=save_labels_dir,
            labels_fmt=labels_fmt,
            sampling_cfg=clustering_cfg.sampling_cfg,
        )

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        assert features is not None
        return cluster_util.grid_snap(
            times_seconds=sorting.times_seconds,
            x=features.x,
            z_abs=features.z,
            z_reg=features.z_reg,
            grid_dx=self.grid_dx,
            grid_dz=self.grid_dz,
            motion=motion,
        )


clustering_strategies["grid_snap"] = GridSnapClusterer


class DensityPeaksClusterer(Clusterer):
    _needs_simple_features = True

    def __init__(
        self,
        knn_k=None,
        sigma_local=5.0,
        sigma_regional: float | None = 25.0,
        n_neighbors_search=20,
        radius_search=25.0,
        remove_clusters_smaller_than=50,
        noise_density=0.0,
        outlier_radius=5.0,
        outlier_neighbor_count=5,
        workers=-1,
        uhdversion=False,
        random_seed=0,
        kmeans_cleanup=True,
        kmeans_max_sigma: float = 5.0,
        kmeans_iter=100,
        device=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.knn_k = knn_k
        self.uhdversion = uhdversion
        self.sigma_local = sigma_local
        self.sigma_regional = sigma_regional
        self.n_neighbors_search = n_neighbors_search
        self.radius_search = radius_search
        self.remove_clusters_smaller_than = remove_clusters_smaller_than
        self.noise_density = noise_density
        self.outlier_radius = outlier_radius
        self.outlier_neighbor_count = outlier_neighbor_count
        self.workers = workers
        self.uhdversion = uhdversion
        self.random_seed = random_seed
        self.kmeans_cleanup = kmeans_cleanup
        self.kmeans_max_sigma = kmeans_max_sigma
        self.kmeans_iter = kmeans_iter
        self.device = device

    @classmethod
    def from_config(
        cls,
        clustering_cfg: ClusteringConfig | None,
        computation_cfg: ComputationConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ) -> Self:
        assert clustering_cfg is not None
        computation_cfg = ensure_computation_config(computation_cfg)
        uhdversion = clustering_cfg.cluster_strategy == "density_peaks_uhdversion"
        workers = handle_negative_jobs(computation_cfg.n_jobs_small)[1]
        return cls(
            knn_k=clustering_cfg.knn_k,
            sigma_local=clustering_cfg.sigma_local,
            sigma_regional=clustering_cfg.sigma_regional,
            n_neighbors_search=clustering_cfg.n_neighbors_search,
            radius_search=clustering_cfg.radius_search,
            remove_clusters_smaller_than=clustering_cfg.min_cluster_size,
            noise_density=clustering_cfg.noise_density,
            random_seed=clustering_cfg.random_seed,
            outlier_radius=clustering_cfg.outlier_radius,
            outlier_neighbor_count=clustering_cfg.outlier_neighbor_count,
            workers=workers,
            device=computation_cfg.actual_device(),
            uhdversion=uhdversion,
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_cfg=save_cfg,
            save_labels_dir=save_labels_dir,
            labels_fmt=labels_fmt,
            sampling_cfg=clustering_cfg.sampling_cfg,
            kmeans_cleanup=clustering_cfg.dpc_kmeans_cleanup,
            kmeans_iter=clustering_cfg.kmeans_iter,
            kmeans_max_sigma=clustering_cfg.gmmdpc_max_sigma,
        )

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        assert features is not None
        labels, _ = self._cluster_extra(
            features=features,
            stable_features=stable_features,
            sorting=sorting,
            recording=recording,
            motion=motion,
        )
        return labels

    def _cluster_extra(
        self,
        features: SimpleMatrixFeatures,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> tuple[np.ndarray, dict]:
        subsampling, ixs = self.handle_sampling(features)
        X = features.features
        X_fit = X[ixs]
        assert self.computation_cfg is not None

        if not self.uhdversion:
            res = density.density_peaks(
                X_fit,
                knn_k=self.knn_k,
                sigma_local=self.sigma_local,
                sigma_regional=self.sigma_regional,
                n_neighbors_search=self.n_neighbors_search,
                radius_search=self.radius_search,
                remove_clusters_smaller_than=0,
                noise_density=self.noise_density,
                outlier_radius=self.outlier_radius,
                outlier_neighbor_count=self.outlier_neighbor_count,
                workers=self.workers,
                device=self.computation_cfg.actual_device(),
            )
        else:
            res = density.density_peaks_fancy(
                features.xyza,
                features.amplitudes,
                sorting,
                motion,
                motion.geom,
                sigma_local=self.sigma_local,
                sigma_regional=self.sigma_regional,
                n_neighbors_search=self.n_neighbors_search,
                radius_search=self.radius_search,
                remove_clusters_smaller_than=self.remove_clusters_smaller_than,
                noise_density=self.noise_density,
                outlier_radius=self.outlier_radius,
                outlier_neighbor_count=self.outlier_neighbor_count,
                workers=self.workers,
            )

        if subsampling:
            kdtree = res["kdtree"]
            assert isinstance(ixs, np.ndarray)
            rest = np.setdiff1d(np.arange(len(X)), ixs)
            Xr = X[rest]
            isna = np.isnan(Xr).any(axis=1)
            np.nan_to_num(Xr, copy=False)
            other_labels = density.nearest_neighbor_assign(
                kdtree,
                res["labels"],
                Xr,
                radius_search=self.radius_search,
                workers=self.workers,
            )
            labels = cluster_util.combine_disjoint(
                ixs, res["labels"], rest, other_labels
            )
            labels[rest[isna]] = -1
        else:
            kdtree = None
            labels = res["labels"]

        if self.kmeans_cleanup:
            kres = kmeans.truncated_kmeans_from_labels(
                X=X,
                labels=labels,
                device=self.device,
                max_sigma=self.kmeans_max_sigma,
                n_iter=self.kmeans_iter,
            )
            assert kres.labels is not None
            labels = kres.labels.numpy(force=True)
            del kres
            cleanup_and_log_gpu_usage(self.computation_cfg, "DPC->kmeans")

        labels = cluster_util.decrumb_labels(
            labels, min_size=self.remove_clusters_smaller_than, in_place=True
        )

        return labels, dict(dpc_res=res, kdtree=kdtree, ixs=ixs)


clustering_strategies["dpc"] = DensityPeaksClusterer
clustering_strategies["density_peaks_uhdversion"] = DensityPeaksClusterer


class GMMDensityPeaksClusterer(Clusterer):
    _needs_simple_features = True

    def __init__(
        self,
        outlier_neighbor_count=10,
        outlier_radius=25.0,
        remove_clusters_smaller_than=50,
        workers=-1,
        n_initializations=5,
        n_iter=50,
        max_components_per_channel=20,
        min_spikes_per_component=10,
        random_state=0,
        use_hellinger=True,
        kmeanspp_min_dist=5.0,
        hellinger_cutoff=0.8,
        hellinger_strong=0.0,
        hellinger_weak=0.0,
        mop=False,
        n_neighbors_search=20,
        max_sigma=5.0,
        max_samples=2_000_000,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.outlier_neighbor_count = outlier_neighbor_count
        self.outlier_radius = outlier_radius
        self.remove_clusters_smaller_than = remove_clusters_smaller_than
        self.workers = workers
        self.n_initializations = n_initializations
        self.n_iter = n_iter
        self.max_components_per_channel = max_components_per_channel
        self.min_spikes_per_component = min_spikes_per_component
        self.random_state = random_state
        self.use_hellinger = use_hellinger
        self.hellinger_cutoff = hellinger_cutoff
        self.hellinger_strong = hellinger_strong
        self.hellinger_weak = hellinger_weak
        self.mop = mop
        self.max_samples = max_samples
        self.n_neighbors_search = n_neighbors_search

        # unconfigured params
        self.kmeanspp_min_dist = kmeanspp_min_dist
        self.max_sigma = max_sigma

    @classmethod
    def from_config(
        cls,
        clustering_cfg: ClusteringConfig | None,
        computation_cfg: ComputationConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ) -> Self:
        assert clustering_cfg is not None
        computation_cfg = ensure_computation_config(computation_cfg)
        workers = handle_negative_jobs(computation_cfg.actual_n_jobs(small=True))[1]
        return cls(
            outlier_neighbor_count=clustering_cfg.outlier_neighbor_count,
            outlier_radius=clustering_cfg.outlier_radius,
            remove_clusters_smaller_than=clustering_cfg.min_cluster_size,
            workers=workers,
            n_initializations=clustering_cfg.kmeanspp_initializations,
            n_iter=clustering_cfg.kmeans_iter,
            max_components_per_channel=clustering_cfg.components_per_channel,
            random_state=clustering_cfg.random_seed,
            use_hellinger=clustering_cfg.use_hellinger,
            hellinger_cutoff=clustering_cfg.component_overlap,
            hellinger_strong=clustering_cfg.hellinger_strong,
            hellinger_weak=clustering_cfg.hellinger_weak,
            mop=clustering_cfg.mop,
            max_sigma=clustering_cfg.gmmdpc_max_sigma,
            max_samples=clustering_cfg.sampling_cfg.n_waveforms_fit,
            n_neighbors_search=clustering_cfg.n_neighbors_search,
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_cfg=save_cfg,
            save_labels_dir=save_labels_dir,
            labels_fmt=labels_fmt,
            sampling_cfg=clustering_cfg.sampling_cfg,
        )

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        assert features is not None
        res = density.gmm_density_peaks(
            X=features.features,
            channels=sorting.channels,
            outlier_neighbor_count=self.outlier_neighbor_count,
            outlier_radius=self.outlier_radius,
            remove_clusters_smaller_than=self.remove_clusters_smaller_than,
            workers=self.workers,
            n_initializations=self.n_initializations,
            n_iter=self.n_iter,
            max_components_per_channel=self.max_components_per_channel,
            min_spikes_per_component=self.min_spikes_per_component,
            random_state=self.random_state,
            kmeanspp_min_dist=self.kmeanspp_min_dist,
            use_hellinger=self.use_hellinger,
            hellinger_cutoff=self.hellinger_cutoff,
            hellinger_strong=self.hellinger_strong,
            hellinger_weak=self.hellinger_weak,
            n_neighbors_search=self.n_neighbors_search,
            mop=self.mop,
            max_sigma=self.max_sigma,
            max_samples=self.max_samples,
        )
        return res["labels"]


clustering_strategies["gmmdpc"] = GMMDensityPeaksClusterer


class RecursiveHDBSCANClusterer(Clusterer):
    _needs_simple_features = True

    def __init__(
        self,
        min_cluster_size=25,
        min_samples=25,
        cluster_selection_epsilon=1,
        recursive=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.recursive = recursive

    @classmethod
    def from_config(
        cls,
        clustering_cfg: ClusteringConfig | None,
        computation_cfg: ComputationConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ) -> Self:
        assert clustering_cfg is not None
        return cls(
            min_cluster_size=clustering_cfg.min_cluster_size,
            min_samples=clustering_cfg.min_samples,
            cluster_selection_epsilon=clustering_cfg.cluster_selection_epsilon,
            recursive=clustering_cfg.recursive,
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_cfg=save_cfg,
            save_labels_dir=save_labels_dir,
            labels_fmt=labels_fmt,
            sampling_cfg=clustering_cfg.sampling_cfg,
        )

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        assert features is not None
        return cluster_util.recursive_hdbscan_clustering(
            features.features,
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            recursive=self.recursive,
        )


class ScikitLearnClusterer(Clusterer):
    _needs_simple_features = True

    def __init__(self, sklearn_class_name="DBSCAN", sklearn_kwargs=None, **kwargs):
        super().__init__(**kwargs)
        self.sklearn_class_name = sklearn_class_name
        self.sklearn_kwargs = sklearn_kwargs or {}

    @classmethod
    def from_config(
        cls,
        clustering_cfg: ClusteringConfig | None,
        computation_cfg: ComputationConfig | None = None,
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        save_cfg=None,
        save_labels_dir=None,
        labels_fmt=None,
    ) -> Self:
        assert clustering_cfg is not None
        return cls(
            sklearn_class_name=clustering_cfg.sklearn_class_name,
            sklearn_kwargs=clustering_cfg.sklearn_kwargs,
            computation_cfg=computation_cfg,
            waveform_cfg=waveform_cfg,
            save_cfg=save_cfg,
            save_labels_dir=save_labels_dir,
            labels_fmt=labels_fmt,
            sampling_cfg=clustering_cfg.sampling_cfg,
        )

    def _cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ) -> np.ndarray:
        assert features is not None
        skcls = getattr(sklearn.cluster, self.sklearn_class_name)
        clus = skcls(**self.sklearn_kwargs)
        return clus.fit_predict(features.features)


clustering_strategies["sklearn"] = ScikitLearnClusterer


class Refinement(Clusterer):
    def __init__(
        self, clusterer: Clusterer, refinement_cfg: RefinementConfig, **kwargs
    ):
        super().__init__(**kwargs)
        self.clusterer = clusterer
        self.refinement_cfg = refinement_cfg
        self.sampling_cfg = refinement_cfg.sampling_cfg

    def needs_simple_features(self):
        return self.clusterer.needs_simple_features() or self._needs_simple_features

    def needs_stable_features(self):
        return self.clusterer.needs_stable_features() or self._needs_stable_features

    def needs_interpolated_features(self):
        return (
            self.clusterer.needs_interpolated_features()
            or self._needs_interpolated_features
        )

    def __str__(self):
        return f"{self.clusterer!s}, {self.__class__.__name__}"

    def cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        sorting = self.clusterer.cluster(
            features, stable_features, sorting, recording, motion
        )
        sorting = self.refine(features, stable_features, sorting, recording, motion)
        return sorting

    def _refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        del features, recording, motion
        return sorting

    def refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        sorting = self._refine(features, stable_features, sorting, recording, motion)
        if self.labels_fmt and self.save_labels_dir is not None:
            labels_fmt = self.labels_fmt.format(stepname="")
            ds_save_intermediate_labels(
                labels_fmt, sorting, self.save_labels_dir, self.save_cfg
            )
        return sorting


refinement_strategies["none"] = Refinement


class TMMRefinement(Refinement):
    _needs_stable_features = True
    _needs_interpolated_features = True

    def _demix(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        motion: MotionInfo,
        skip_final_assign_and_return_mix_data=False,
        tpca: "BaseTemporalPCA | None" = None,
    ):
        res = mixture.tmm_demix(
            sorting=sorting,
            motion=motion,
            tpca=tpca,
            refinement_cfg=self.refinement_cfg,
            computation_cfg=self.computation_cfg,
            stable_features=stable_features,
            save_step_labels_format=self.labels_fmt,
            save_step_labels_dir=self.save_labels_dir,
            save_cfg=self.save_cfg,
            seed=self.refinement_cfg.sampling_cfg.seed,
            skip_final_assign_and_return_mix_data=skip_final_assign_and_return_mix_data,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return res

    def _refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        return self._demix(
            features=features,
            stable_features=stable_features,
            sorting=sorting,
            motion=motion,
        )

    def get_model(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        motion: MotionInfo,
        tpca: "BaseTemporalPCA",
    ):
        sorting = self.clusterer.cluster(
            features=features,
            stable_features=stable_features,
            sorting=sorting,
            motion=motion,
            recording=None,
        )
        mix_data = self._demix(
            features=features,
            stable_features=stable_features,
            sorting=sorting,
            motion=motion,
            skip_final_assign_and_return_mix_data=True,
            tpca=tpca,
        )
        return mix_data


refinement_strategies["tmm"] = TMMRefinement


class ForwardRefinement(TMMRefinement):
    _needs_interpolated_features = False

    def _demix(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        motion: MotionInfo,
        skip_final_assign_and_return_mix_data=False,
        tpca: "BaseTemporalPCA | None" = None,
    ):
        del features
        assert stable_features is not None
        res = forward_mixture.forward_demix(
            sorting=sorting,
            motion=motion,
            tpca=tpca,
            refinement_cfg=self.refinement_cfg,
            stable_features=stable_features,
            computation_cfg=self.computation_cfg,
            save_step_labels_format=self.labels_fmt,
            save_step_labels_dir=self.save_labels_dir,
            save_cfg=self.save_cfg,
            seed=self.refinement_cfg.sampling_cfg.seed,
            skip_final_assign_and_return_mix_data=skip_final_assign_and_return_mix_data,
        )
        gc.collect()
        torch.cuda.empty_cache()
        return res


refinement_strategies["forward"] = ForwardRefinement


class PCMergeRefinement(Refinement):
    _needs_stable_features = True

    def _refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        assert stable_features is not None
        return refine_util.pc_merge(
            sorting=sorting,
            stable_features=stable_features,
            refinement_cfg=self.refinement_cfg,
            motion=motion,
            computation_cfg=self.computation_cfg,
        ).sorting


refinement_strategies["pcmerge"] = PCMergeRefinement


class AgglomerateRefinement(Refinement):
    def _refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        assert recording is not None
        del features, stable_features
        return agglomerate.agglomerate(
            recording=recording,
            sorting=sorting,
            template_merge_cfg=None,
            refinement_cfg=self.refinement_cfg,
            motion=motion,
            computation_cfg=self.computation_cfg,
            waveform_cfg=self.waveform_cfg,
        ).agglomerated_sorting


refinement_strategies["agglomerate"] = AgglomerateRefinement


class CleanRefinement(Refinement):
    def _refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        del features, stable_features, recording
        sorting, _ = agglomerate.clean_final_sorting(
            sorting, motion=motion, dedup_ms=self.refinement_cfg.dedup_ms
        )
        return sorting


refinement_strategies["clean"] = CleanRefinement


class FilterRefinement(Refinement):
    """Runs various filters as specified in cfg"""

    def needs_stable_features(self):
        return super().needs_stable_features() or bool(
            self.refinement_cfg.collision_cleaning_error_threshold is not None
        )

    def _refine(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        assert recording is not None

        cc_error_active = (
            self.refinement_cfg.collision_cleaning_error_threshold is not None
            or self.refinement_cfg.max_cc_flag_rate < 1.0
        )
        if cc_error_active:
            sorting = refine_util.collision_cleaning_error_filter(
                sorting=sorting,
                recording=recording,
                stable_features=stable_features,
                refinement_cfg=self.refinement_cfg,
                motion=motion,
                computation_cfg=self.computation_cfg,
            ).sorting

        if self.refinement_cfg.gmm_isolation_threshold:
            sorting = refine_util.gmm_isolation_filter(
                sorting=sorting,
                refinement_cfg=self.refinement_cfg,
                computation_cfg=self.computation_cfg,
            ).sorting

        return sorting


refinement_strategies["filter"] = FilterRefinement


class ForwardBackwardEnsembler(Refinement):
    """If there are more time chunk ones, make a new ABC with this logic."""

    _needs_simple_features = True

    def cluster(
        self,
        features: SimpleMatrixFeatures | None,
        stable_features: StableWaveformFeatures | None,
        sorting: DARTsortSorting,
        recording: BaseRecording | None,
        motion: MotionInfo,
    ):
        assert recording is not None
        chunk_length_samples = (
            recording.sampling_frequency * self.refinement_cfg.chunk_size_s
        )
        chunk_time_ranges_s = chunk_time_ranges(recording, chunk_length_samples)
        times_seconds = sorting.times_seconds
        assert features is not None

        chunk_sortings = []
        for lo, hi in chunk_time_ranges_s:
            mask = np.flatnonzero(times_seconds == times_seconds.clip(lo, hi))
            s = sorting.mask(mask)
            f = features.mask(mask)
            ll = self.clusterer._cluster(f, stable_features, s, recording, motion)
            labels = np.full_like(sorting.labels, -1)
            labels[mask] = ll
            chunk_sortings.append(sorting.ephemeral_replace(labels=labels))

        labels = forward_backward.forward_backward(
            chunk_time_ranges_s,
            chunk_sortings,
            log_c=self.refinement_cfg.log_c,
            feature_scales=self.refinement_cfg.feature_scales,
            adaptive_feature_scales=self.refinement_cfg.adaptive_feature_scales,
            motion=motion,
        )
        sorting = sorting.ephemeral_replace(labels=labels)
        return sorting


refinement_strategies["forwardbackward"] = ForwardBackwardEnsembler
