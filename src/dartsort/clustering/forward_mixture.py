import math
from typing import TYPE_CHECKING, Self

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import KDTree
from torch import Tensor

from ..util.data_util import DARTsortSorting, get_tpca
from ..util.drift_util import (
    combine_shifted_geometries,
    get_stable_channels,
    superres_registered_geometry,
)
from ..util.internal_config import ClusteringFeaturesConfig, RefinementConfig
from ..util.interpolation_util import SpikeNeighborhoods, pad_geom
from ..util.motion import MotionInfo
from ..util.noise_util import KroneckerNoise
from ..util.py_util import databag, panic
from ..util.torch_util import BModule
from .cluster_util import decrumb
from .mixture import (
    NeighborhoodCovariance,
    StreamingSpikeData,
    TruncatedSpikeData,
    _pick_search_size,
    _pinned_copy,
    _whiten_and_noise_score,
    noise_huber_quantile,
    train_val_split,
)

if TYPE_CHECKING:
    from ..transform.temporal_pca import BaseTemporalPCA


def matern_nu1(r: Tensor, kernel_length_scale_um: float) -> Tensor:
    x = r * (math.sqrt(2) / kernel_length_scale_um)
    k = x * torch.special.modified_bessel_k1(x)
    k = torch.where(x > 0, k, 1.0)
    return k


def matern_kriging_weights(
    source_pos: Tensor,
    target_pos: Tensor,
    kernel_length_scale_um: float,
    radius_um: float,
) -> Tensor:
    """Matern kriging matrix truncated to sources within radius_um for each target."""
    assert source_pos.dtype == target_pos.dtype == torch.float64
    dist = torch.cdist(
        target_pos, source_pos, compute_mode="donot_use_mm_for_euclid_dist"
    )
    near = (dist <= radius_um + 1e-6).to(torch.float64)
    assert near.any(dim=1).all()
    target_kernels = matern_nu1(dist, kernel_length_scale_um).mul_(near)[:, :, None]
    del dist

    dist = torch.cdist(
        source_pos, source_pos, compute_mode="donot_use_mm_for_euclid_dist"
    )
    source_kernels = matern_nu1(dist, kernel_length_scale_um) * near[:, :, None]
    source_kernels.mul_(near[:, None, :])
    del dist
    source_kernels.diagonal(dim1=-2, dim2=-1).add_(1.0 - near)
    chol = torch.linalg.cholesky(source_kernels)
    del source_kernels
    kriging_weights = torch.cholesky_solve(target_kernels, chol)[:, :, 0]
    return kriging_weights


def padded_srgeom(
    geom: np.ndarray,
    registered_geom: np.ndarray,
    pitch: float,
    kernel_truncation_radius_um: float,
) -> np.ndarray:
    """Superres geom, but padded to keep all neighborhoods the same (so they can cache)."""
    geom = geom.astype(np.float64)
    registered_geom = registered_geom.astype(np.float64)
    n_pitches_pad = int(np.ceil((kernel_truncation_radius_um + pitch / 2) / pitch))
    padded_rgeom = combine_shifted_geometries(
        registered_geom, pitch * np.arange(-n_pitches_pad, n_pitches_pad + 1)
    )
    srgeom = superres_registered_geometry(geom, padded_rgeom)
    assert srgeom is not None
    return srgeom


class DriftNeighborhoods(BModule):
    def __init__(
        self,
        *,
        stable_neighb_ids: Tensor,
        probe_neighb_ids: Tensor,
        n_pitches_shift: Tensor,
        lut: Tensor,
    ):
        super().__init__()
        self.n_drift = stable_neighb_ids.shape[0]
        assert probe_neighb_ids.shape == (self.n_drift,)
        assert n_pitches_shift.shape == (self.n_drift,)
        self.register_buffer("stable_neighb_ids", stable_neighb_ids)
        self.register_buffer("probe_neighb_ids", probe_neighb_ids)
        self.register_buffer("n_pitches_shift", n_pitches_shift)
        # lut[stable_neighb_ids, probe_neighb_ids] = arange(n_drift)
        # everything else is n_drift
        self.register_buffer("lut", lut)

    @classmethod
    def from_spikes(
        cls,
        *,
        stable_neighb_ids: Tensor,
        probe_neighb_ids: Tensor,
        n_pitches_shift: Tensor,
        n_stable_neighbs: int,
        n_probe_neighbs: int,
    ) -> tuple[Self, Tensor]:
        assert stable_neighb_ids.ndim == 1
        assert probe_neighb_ids.shape == stable_neighb_ids.shape
        assert n_pitches_shift.shape == stable_neighb_ids.shape
        uniq, drift_neighb_ids = torch.unique(
            torch.stack([stable_neighb_ids, probe_neighb_ids], dim=1),
            dim=0,
            return_inverse=True,
        )
        stable_neighb_ids, probe_neighb_ids = uniq.T
        del uniq
        n_drift = stable_neighb_ids.shape[0]

        shifts = n_pitches_shift.new_zeros(n_drift)
        shifts[drift_neighb_ids] = n_pitches_shift
        assert torch.equal(shifts[drift_neighb_ids], n_pitches_shift)

        device = stable_neighb_ids.device
        lut = torch.full((n_stable_neighbs, n_probe_neighbs), n_drift, device=device)
        lut[stable_neighb_ids, probe_neighb_ids] = torch.arange(n_drift, device=device)
        drift_neighbs = cls(
            stable_neighb_ids=stable_neighb_ids,
            probe_neighb_ids=probe_neighb_ids,
            n_pitches_shift=shifts,
            lut=lut,
        )
        return drift_neighbs, drift_neighb_ids


class NeighborhoodMaternKernel(BModule):
    """Holds precomputed kernel stuff which depends only on neighborhoods and binned drift phase."""

    def __init__(
        self,
        *,
        srgeom: Tensor,
        kernel_length_scale_um: float,
        kernel_phase_bins: int,
        phase_bin_edges: Tensor,
        kriging_weights: Tensor,
        srgeom_trunc_neighbs: Tensor,
    ):
        super().__init__()
        self.kernel_length_scale_um = kernel_length_scale_um
        self.kernel_phase_bins = kernel_phase_bins
        assert phase_bin_edges.shape == (kernel_phase_bins + 1,)
        assert kriging_weights.ndim == 4
        assert kriging_weights.shape[1] == kernel_phase_bins + 1
        assert srgeom_trunc_neighbs.shape[1] == kriging_weights.shape[3]
        self.register_buffer("srgeom", srgeom)
        self.register_buffer("phase_bin_edges", phase_bin_edges)
        self.register_buffer("kriging_weights", kriging_weights)
        self.register_buffer("srgeom_trunc_neighbs", srgeom_trunc_neighbs)

    @classmethod
    def from_geometry(
        cls,
        *,
        geom: np.ndarray,
        srgeom: np.ndarray,
        pitch: float,
        probe_neighbs: SpikeNeighborhoods,
        drift_neighbs: DriftNeighborhoods,
        kernel_length_scale_um: float,
        kernel_truncation_radius_um: float,
        kernel_phase_bins: int,
    ) -> Self:
        n_chans = len(geom)
        assert probe_neighbs.n_channels == n_chans
        n_srgeom = len(srgeom)
        srgeom_pos = torch.as_tensor(srgeom, dtype=torch.float64)

        # source/target dists and truncation
        # targets (i.e. orig drifting probe channels) are spread out a half pitch
        # up and down, so these truncation sets are conservatively covering them
        dx = srgeom[:, None, 0] - geom[None, :, 0]
        dy = np.abs(srgeom[:, None, 1] - geom[None, :, 1])
        dy -= pitch / 2
        np.maximum(dy, 0.0, out=dy)
        dist = np.hypot(dx, dy, out=dx)
        del dx, dy
        near = torch.from_numpy(dist <= kernel_truncation_radius_um + 1e-6)
        del dist
        indicators = probe_neighbs.b.indicators.cpu()
        near = (indicators.T @ near.T.to(indicators)) > 0
        del indicators
        max_n_srgeom_trunc_neighbs = int(near.sum(1).max())
        probe_trunc_neighbs = torch.where(near, torch.arange(n_srgeom), n_srgeom)
        probe_trunc_neighbs = probe_trunc_neighbs.sort(dim=1).values[
            :, :max_n_srgeom_trunc_neighbs
        ]

        # compute kriging weights
        phase_bin_edges = torch.linspace(
            -0.5, 0.5, kernel_phase_bins + 1, dtype=torch.float64
        )
        phase_offsets = torch.stack(
            [torch.zeros_like(phase_bin_edges), pitch * phase_bin_edges], dim=1
        )[:, None]
        probe_neighb_chans = probe_neighbs.b.neighborhoods.numpy(force=True)
        n_probe_neighbs, max_probe_nc = probe_neighb_chans.shape
        krig_shape = (
            n_probe_neighbs,
            kernel_phase_bins + 1,
            max_probe_nc,
            max_n_srgeom_trunc_neighbs,
        )
        kriging_weights = torch.zeros(krig_shape)
        for p, chans in enumerate(probe_neighb_chans):
            valid = chans < n_chans
            gp = torch.as_tensor(geom[chans[valid]], dtype=torch.float64)
            targets = gp[None] + phase_offsets
            (inear,) = near[p].nonzero(as_tuple=True)
            kriging_weights[p, :, torch.from_numpy(valid), : inear.numel()] = (
                matern_kriging_weights(
                    srgeom_pos[inear],
                    targets.view(-1, 2),
                    kernel_length_scale_um,
                    kernel_truncation_radius_um,
                )
                .view(kernel_phase_bins + 1, -1, inear.numel())
                .to(torch.float32)
            )
            del targets
        del near

        # srgeom chans for each drift neighb id (stable/probe id pair)
        srgeom_trunc_neighbs = probe_trunc_neighbs[
            drift_neighbs.b.probe_neighb_ids.cpu()
        ]
        in_trunc = srgeom_trunc_neighbs < n_srgeom
        shifted_pos = F.pad(srgeom_pos, (0, 0, 0, 1))[srgeom_trunc_neighbs]
        shifted_pos[:, :, 1] += pitch * drift_neighbs.b.n_pitches_shift.cpu()[:, None]
        dist, srgeom_ixs = KDTree(srgeom).query(shifted_pos[in_trunc].numpy())
        assert dist.max() <= 1e-6, "Srgeom periodicity fail"
        del dist, shifted_pos
        srgeom_trunc_neighbs[in_trunc] = torch.from_numpy(srgeom_ixs)

        neighb_kernel = cls(
            srgeom=srgeom_pos,
            kernel_length_scale_um=kernel_length_scale_um,
            kernel_phase_bins=kernel_phase_bins,
            phase_bin_edges=phase_bin_edges.to(torch.float32),
            kriging_weights=kriging_weights,
            srgeom_trunc_neighbs=srgeom_trunc_neighbs,
        )
        return neighb_kernel

    def drift_phase_bins(self, drift_phases: Tensor) -> tuple[Tensor, Tensor]:
        edges = self.b.phase_bin_edges
        phase_bin = torch.bucketize(drift_phases, edges[1:-1], right=True)
        phase_bin_position = (drift_phases - edges[phase_bin]) * self.kernel_phase_bins
        return phase_bin, phase_bin_position


@databag
class ForwardDatasets:
    noise: KroneckerNoise
    probe_neighbs: SpikeNeighborhoods
    probe_neighb_cov: NeighborhoodCovariance
    drift_neighbs: DriftNeighborhoods
    train_data: TruncatedSpikeData
    val_data: TruncatedSpikeData | None
    full_data: StreamingSpikeData
    train_ixs: Tensor
    val_ixs: Tensor


def get_forward_datasets(
    *,
    sorting: DARTsortSorting,
    motion: MotionInfo,
    tpca: "BaseTemporalPCA | None",
    clustering_features_cfg: ClusteringFeaturesConfig,
    refinement_cfg: RefinementConfig,
    device: torch.device,
    rg: int | np.random.Generator,
) -> ForwardDatasets:
    """Analogy to get_truncated_datasets

    TODO: figure out how to merge these functions. Document this one or the merged thing.

    This one is basically the same as the other one but it keeps everything on the original
    drifting probe and stores phases and other forward model stuff.
    """
    rg = np.random.default_rng(rg)
    rank = clustering_features_cfg.feature_rank
    geom = motion.geom
    channel_index = sorting.channel_index
    channels = sorting.channels

    # get pitch shifts and stable srgeom / original probe neighborhoods
    probe_disp, n_pitches_shift = motion.pitch_shifts(
        sorting=sorting, motion_depth_mode=clustering_features_cfg.motion_depth_mode
    )
    drift_phases = torch.from_numpy(probe_disp / motion.pitch - n_pitches_shift)
    drift_phases = drift_phases.to(device=device, dtype=torch.float32)
    _, stable_neighborhoods, stable_neighb_ids = get_stable_channels(
        motion=motion,
        channels=channels,
        channel_index=channel_index,
        n_pitches_shift=n_pitches_shift,
        device=device,
    )[:3]
    stable_neighbs = SpikeNeighborhoods(
        n_channels=motion.rgeom.shape[0],
        neighborhood_ids=stable_neighb_ids,
        neighborhoods=stable_neighborhoods,
        device=device,
    )
    del stable_neighborhoods, stable_neighb_ids
    probe_neighbs = SpikeNeighborhoods.from_channels(
        torch.from_numpy(channel_index[channels]), n_channels=len(geom), device=device
    )
    drift_neighbs, drift_neighb_ids = DriftNeighborhoods.from_spikes(
        stable_neighb_ids=stable_neighbs.b.neighborhood_ids,
        probe_neighb_ids=probe_neighbs.b.neighborhood_ids,
        n_pitches_shift=torch.from_numpy(n_pitches_shift).to(device, torch.long),
        n_stable_neighbs=stable_neighbs.n_neighborhoods,
        n_probe_neighbs=probe_neighbs.n_neighborhoods,
    )

    # estimate noise on the original probe neighborhoods
    if tpca is None:
        tpca = get_tpca(sorting)
    assert tpca is not None
    tpca = tpca.to(device)
    assert sorting.parent_h5_path is not None
    with h5py.File(sorting.parent_h5_path, "r", locking=False) as h5:
        resid_snips = torch.from_numpy(h5["residual"][: h5["n_residuals"][()]])
    if tpca.temporal_slice is not None:
        resid_snips = resid_snips[:, tpca.temporal_slice]
    resid_snips = resid_snips.to(device=device, dtype=tpca.b.components.dtype)
    resid_snips = tpca.force_embed(resid_snips)[:, :rank]
    noise = KroneckerNoise.estimate(
        resid_snips,
        cov_kind=refinement_cfg.cov_kind,
        zero_radius=refinement_cfg.cov_radius,
    )
    del resid_snips
    noise.to(device=device)
    probe_neighb_cov = NeighborhoodCovariance.from_noise_and_neighborhoods(
        prgeom=pad_geom(geom, device=device),
        noise=noise,
        neighborhoods=probe_neighbs,
        neighb_overlap=refinement_cfg.neighb_overlap,
        huber_quantile=noise_huber_quantile(refinement_cfg),
    )
    assert torch.equal(probe_neighb_cov.b.obs_ix, probe_neighbs.b.neighborhoods)

    x0 = getattr(sorting, clustering_features_cfg.pca_dataset_name)
    x0 = torch.from_numpy(np.asarray(x0))
    assert x0.shape[0] == len(channels)
    assert x0.shape[1] >= rank
    assert x0.shape[2] == channel_index.shape[1]
    x0 = x0[:, :rank].nan_to_num().reshape(len(channels), -1)

    train_ixs, val_ixs, train_weights, val_weights = train_val_split(
        sorting=sorting,
        neighborhood_ids=stable_neighbs.b.neighborhood_ids,
        refinement_cfg=refinement_cfg,
        rg=rg,
    )
    # order train spikes by drift neighborhood
    # this is v important! some reductions would take a ton of memory and be
    # quite slow if they didn't hit only a few neighborhoods at a time. this
    # sorting makes that happen.
    train_order = drift_neighb_ids.numpy(force=True)[train_ixs.numpy()]
    train_order = torch.from_numpy(np.argsort(train_order, kind="stable"))
    train_ixs = train_ixs[train_order]
    if train_weights is not None:
        train_weights = train_weights[train_order]
    del train_order, drift_neighb_ids

    sorting = decrumb(sorting, min_size=refinement_cfg.min_count, flatten=True)
    assert sorting.n_units
    assert sorting.labels is not None
    labels = torch.from_numpy(sorting.labels).to(device)
    n_candidates, n_search, n_explore, max_candidates, max_search, max_explore = (
        _pick_search_size(n_units=sorting.n_units, refinement_cfg=refinement_cfg)
    )
    if refinement_cfg.spike_storage == "device":
        pin = False
    elif refinement_cfg.spike_storage == "cpu":
        pin = device.type != "cpu"
    else:
        panic(refinement_cfg.spike_storage)

    full_data = StreamingSpikeData(
        n_candidates=n_candidates,
        max_n_candidates=max_candidates,
        x=x0,
        neighborhoods=stable_neighbs,
        device=device,
        batch_size=refinement_cfg.eval_batch_size,
        neighb_cov=probe_neighb_cov,
        probe_neighb_ids=probe_neighbs.b.neighborhood_ids,
        drift_phases=drift_phases,
    )

    train_x = x0[train_ixs].to(device)
    _t_whitenedx, _t_noise_logliks = _whiten_and_noise_score(
        x=train_x,
        neighborhoods=probe_neighbs.slice(train_ixs),
        neighb_cov=probe_neighb_cov,
    )
    _t_probe_neighb_ids = probe_neighbs.b.neighborhood_ids[train_ixs]
    _t_drift_phases = drift_phases[train_ixs]
    if pin:
        _t_whitenedx = _pinned_copy(_t_whitenedx)
        _t_noise_logliks = _pinned_copy(_t_noise_logliks)
        _t_probe_neighb_ids = _pinned_copy(_t_probe_neighb_ids)
        _t_drift_phases = _pinned_copy(_t_drift_phases)
    train_data = TruncatedSpikeData.initialize_from_labels(
        n_candidates=n_candidates,
        n_search=n_search,
        n_explore=n_explore,
        max_n_candidates=max_candidates,
        max_n_search=max_search,
        max_n_explore=max_explore,
        search_adj=refinement_cfg.search_adj,
        dense_slice_size_per_unit=refinement_cfg.n_spikes_fit,
        labels=labels[train_ixs],
        x=train_x,
        sample_weights=None if train_weights is None else train_weights.to(device),
        neighborhoods=stable_neighbs.slice(train_ixs),
        neighb_cov=probe_neighb_cov,
        neighb_overlap=refinement_cfg.neighb_overlap,
        explore_neighb_steps=refinement_cfg.explore_neighb_steps,
        seed=rg,
        batch_size=refinement_cfg.train_batch_size,
        whitenedx=_t_whitenedx,
        noise_logliks=_t_noise_logliks,
        probe_neighb_ids=_t_probe_neighb_ids,
        drift_phases=_t_drift_phases,
    )
    del train_x, _t_whitenedx, _t_noise_logliks, _t_probe_neighb_ids, _t_drift_phases

    val_data = None
    if refinement_cfg.hold_out_criterion:
        val_n_candidates = min(
            sorting.n_units, max(refinement_cfg.merge_group_size, n_candidates)
        )
        val_x = x0[val_ixs].to(device)
        _v_whitenedx, _v_noise_logliks = _whiten_and_noise_score(
            x=val_x,
            neighborhoods=probe_neighbs.slice(val_ixs),
            neighb_cov=probe_neighb_cov,
        )
        _v_probe_neighb_ids = probe_neighbs.b.neighborhood_ids[val_ixs]
        _v_drift_phases = drift_phases[val_ixs]
        if pin:
            _v_whitenedx = _pinned_copy(_v_whitenedx)
            _v_noise_logliks = _pinned_copy(_v_noise_logliks)
            _v_probe_neighb_ids = _pinned_copy(_v_probe_neighb_ids)
            _v_drift_phases = _pinned_copy(_v_drift_phases)
        val_data = TruncatedSpikeData.initialize_from_labels(
            n_candidates=val_n_candidates,
            n_search=n_search,
            n_explore=0,
            max_n_candidates=max(val_n_candidates, max_candidates),
            max_n_search=max_search,
            max_n_explore=0,
            dense_slice_size_per_unit=refinement_cfg.n_spikes_fit,
            labels=labels[val_ixs],
            explore_neighb_steps=0,
            x=val_x,
            neighborhoods=stable_neighbs.slice(val_ixs),
            sample_weights=None if val_weights is None else val_weights.to(device),
            neighb_cov=probe_neighb_cov,
            seed=rg,
            batch_size=refinement_cfg.eval_batch_size,
            allow_gaps=True,
            whitenedx=_v_whitenedx,
            noise_logliks=_v_noise_logliks,
            probe_neighb_ids=_v_probe_neighb_ids,
            drift_phases=_v_drift_phases,
        )
        del val_x, _v_whitenedx, _v_noise_logliks, _v_probe_neighb_ids, _v_drift_phases

    forward_datasets = ForwardDatasets(
        noise=noise,
        probe_neighbs=probe_neighbs,
        probe_neighb_cov=probe_neighb_cov,
        drift_neighbs=drift_neighbs,
        train_data=train_data,
        val_data=val_data,
        full_data=full_data,
        train_ixs=train_ixs,
        val_ixs=val_ixs,
    )
    return forward_datasets
