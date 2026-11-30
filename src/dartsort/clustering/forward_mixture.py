import math
from typing import TYPE_CHECKING, Literal, Self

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
from ..util.spiketorch import spawn_torch_rg
from ..util.torch_util import BModule
from .cluster_util import decrumb
from .mixture import (
    BaseMixtureModel,
    NeighborhoodCovariance,
    NeighborhoodLUT,
    StreamingSpikeData,
    TMMParams,
    TruncatedSpikeData,
    _pick_search_size,
    _pinned_copy,
    _whiten_and_noise_score,
    noise_huber_quantile,
    tiny,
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
        space_whitened_kriging_weights: Tensor,
        srgeom_trunc_neighbs: Tensor,
    ):
        super().__init__()
        self.kernel_length_scale_um = kernel_length_scale_um
        self.kernel_phase_bins = kernel_phase_bins
        assert phase_bin_edges.shape == (kernel_phase_bins + 1,)
        assert space_whitened_kriging_weights.ndim == 4
        assert space_whitened_kriging_weights.shape[1] == kernel_phase_bins + 1
        assert srgeom_trunc_neighbs.shape[1] == space_whitened_kriging_weights.shape[3]
        self.register_buffer("srgeom", srgeom)
        self.register_buffer("phase_bin_edges", phase_bin_edges)
        self.register_buffer(
            "space_whitened_kriging_weights", space_whitened_kriging_weights
        )
        self.register_buffer("srgeom_trunc_neighbs", srgeom_trunc_neighbs)

    @classmethod
    def from_geometry(
        cls,
        *,
        geom: np.ndarray,
        srgeom: np.ndarray,
        pitch: float,
        probe_neighbs: SpikeNeighborhoods,
        probe_neighb_cov: NeighborhoodCovariance,
        drift_neighbs: DriftNeighborhoods,
        kernel_length_scale_um: float,
        kernel_truncation_radius_um: float,
        kernel_phase_bins: int,
    ) -> Self:
        n_chans = len(geom)
        assert probe_neighbs.n_channels == n_chans
        assert torch.equal(
            probe_neighb_cov.b.obs_ix.cpu(), probe_neighbs.b.neighborhoods.cpu()
        )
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
        spatial_whitener = probe_neighb_cov.b.spatial_whitener.cpu().double()
        space_whitened_kriging_weights = torch.zeros(krig_shape)
        for p, chans in enumerate(probe_neighb_chans):
            valid = chans < n_chans
            gp = torch.as_tensor(geom[chans[valid]], dtype=torch.float64)
            targets = gp[None] + phase_offsets
            (inear,) = near[p].nonzero(as_tuple=True)
            kriging_weights = srgeom_pos.new_zeros(krig_shape[1:3] + (inear.numel(),))
            kriging_weights[:, torch.from_numpy(valid)] = matern_kriging_weights(
                srgeom_pos[inear],
                targets.view(-1, 2),
                kernel_length_scale_um,
                kernel_truncation_radius_um,
            ).view(kernel_phase_bins + 1, -1, inear.numel())
            del targets
            space_whitened_kriging_weights[p, :, :, : inear.numel()] = (
                spatial_whitener[p] @ kriging_weights
            ).to(torch.float32)
            del kriging_weights
        del near, spatial_whitener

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
            space_whitened_kriging_weights=space_whitened_kriging_weights,
            srgeom_trunc_neighbs=srgeom_trunc_neighbs,
        )
        return neighb_kernel

    def drift_phase_bins(self, drift_phases: Tensor) -> tuple[Tensor, Tensor]:
        edges = self.b.phase_bin_edges
        phase_bin = torch.bucketize(drift_phases, edges[1:-1], right=True)
        phase_bin_position = (drift_phases - edges[phase_bin]) * self.kernel_phase_bins
        return phase_bin, phase_bin_position


MStepSolver = Literal["joint", "ecm"]


@databag
class ForwardMixtureParams:
    mean_prior_std: float
    basis_prior_std: float
    mstep_solver: MStepSolver
    ecm_sweeps: int


class ForwardLUTParams(BModule):
    """Forward model LUT-dependent parameters

    LUT ID is a unit x drift neighborhood pair.

    These also have phase bin dimensions. Stuff is computed at phase bin edges
    and read out by linear interpolation at intermediate phases.
    """

    def __init__(
        self,
        signal_rank: int,
        n_lut: int,
        whitened_probe_means: Tensor,
        mean_phase_edge_dots: Tensor,
        mean_phase_cross_dots: Tensor,
        whitened_probe_bases: Tensor | None,
        basis_mean_phase_edge_dots: Tensor | None,
        basis_mean_phase_cross_dots: Tensor | None,
        basis_phase_edge_dots: Tensor | None,
        basis_phase_cross_dots: Tensor | None,
    ):
        super().__init__()
        self.signal_rank = signal_rank
        self.n_lut = n_lut
        self.register_buffer(
            "whitened_probe_means", whitened_probe_means, persistent=False
        )
        self.register_buffer(
            "mean_phase_edge_dots", mean_phase_edge_dots, persistent=False
        )
        self.register_buffer(
            "mean_phase_cross_dots", mean_phase_cross_dots, persistent=False
        )
        self.register_buffer_or_none(
            "whitened_probe_bases", whitened_probe_bases, persistent=False
        )
        self.register_buffer_or_none(
            "basis_mean_phase_edge_dots", basis_mean_phase_edge_dots, persistent=False
        )
        self.register_buffer_or_none(
            "basis_mean_phase_cross_dots", basis_mean_phase_cross_dots, persistent=False
        )
        self.register_buffer_or_none(
            "basis_phase_edge_dots", basis_phase_edge_dots, persistent=False
        )
        self.register_buffer_or_none(
            "basis_phase_cross_dots", basis_phase_cross_dots, persistent=False
        )

    @classmethod
    def from_lut(
        cls,
        means: Tensor,
        bases: Tensor | None,
        neighb_kernel: NeighborhoodMaternKernel,
        drift_neighbs: DriftNeighborhoods,
        unit_drift_lut: NeighborhoodLUT,
        puff=1.0,
    ):
        signal_rank = 0 if bases is None else bases.shape[1]
        n_srgeom = neighb_kernel.b.srgeom.shape[0]
        _, n_phase_edges, max_probe_nc, _ = (
            neighb_kernel.b.space_whitened_kriging_weights.shape
        )
        self = cls._new_empty(
            unit_drift_lut.b.unit_ids.shape[0],
            signal_rank,
            n_phase_edges=n_phase_edges,
            dim_obs=(means.shape[1] // n_srgeom) * max_probe_nc,
            device=means.device,
            puff=puff,
        )
        self.update(means, bases, neighb_kernel, drift_neighbs, unit_drift_lut)
        return self

    def update(
        self,
        means: Tensor,
        bases: Tensor | None,
        neighb_kernel: NeighborhoodMaternKernel,
        drift_neighbs: DriftNeighborhoods,
        unit_drift_lut: NeighborhoodLUT,
        batch_size=256,
    ):
        self._resize_(unit_drift_lut.b.unit_ids.shape[0])
        for i0 in range(0, self.n_lut, batch_size):
            i1 = min(self.n_lut, i0 + batch_size)
            _update_forward_lut_mean_batch(
                self, i0, i1, means, unit_drift_lut, neighb_kernel, drift_neighbs
            )
            if self.signal_rank == 0:
                continue
            assert bases is not None
            _update_forward_lut_ppca_batch(
                self, i0, i1, bases, unit_drift_lut, neighb_kernel, drift_neighbs
            )

    @classmethod
    def _new_empty(
        cls,
        n_lut: int,
        signal_rank: int,
        n_phase_edges: int,
        dim_obs: int,
        device: torch.device,
        puff=1.0,
    ) -> Self:
        n0 = n_lut if puff == 1.0 else int(puff * n_lut)
        E = n_phase_edges
        M = signal_rank
        if signal_rank:
            wpb = torch.zeros((n0, E, M, dim_obs), device=device)
            bm_edge = torch.zeros((n0, E, M), device=device)
            bm_cross = torch.zeros((n0, E - 1, M), device=device)
            b_edge = torch.zeros((n0, E, M, M), device=device)
            b_cross = torch.zeros((n0, E - 1, M, M), device=device)
        else:
            wpb = bm_edge = bm_cross = b_edge = b_cross = None
        self = cls(
            signal_rank=signal_rank,
            n_lut=n0,
            whitened_probe_means=torch.zeros((n0, E, dim_obs), device=device),
            mean_phase_edge_dots=torch.zeros((n0, E), device=device),
            mean_phase_cross_dots=torch.zeros((n0, E - 1), device=device),
            whitened_probe_bases=wpb,
            basis_mean_phase_edge_dots=bm_edge,
            basis_mean_phase_cross_dots=bm_cross,
            basis_phase_edge_dots=b_edge,
            basis_phase_cross_dots=b_cross,
        )
        if n0 != n_lut:
            self._resize_(n_lut)
        return self

    def _resize_(self, n_lut_new: int):
        if n_lut_new == self.n_lut:
            return
        self.n_lut = n_lut_new
        names = [
            "whitened_probe_means",
            "mean_phase_edge_dots",
            "mean_phase_cross_dots",
        ]
        if self.signal_rank:
            names += [
                "whitened_probe_bases",
                "basis_mean_phase_edge_dots",
                "basis_mean_phase_cross_dots",
                "basis_phase_edge_dots",
                "basis_phase_cross_dots",
            ]
        for name in names:
            buf = getattr(self.b, name)
            buf.resize_(n_lut_new, *buf.shape[1:])
            buf.zero_()


def _update_forward_lut_mean_batch(
    lut_params: ForwardLUTParams,
    i0: int,
    i1: int,
    means: Tensor,
    unit_drift_lut: NeighborhoodLUT,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
):
    """Update the rank 0 precomputed LUT params

    We need to read out new: predicted whitened means on the original probe based on
    the truncated srgeom data ("whitened" means: spatially whitened kriging weights
    are applied). These are computed at each phase bin edge.

    Then the inner products at each bin edge and cross terms over bin edges are stored.
    """
    n = i1 - i0
    uu = unit_drift_lut.b.unit_ids[i0:i1]
    gg = unit_drift_lut.b.neighb_ids[i0:i1]
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    rank = means.shape[1] // n_srgeom

    means_trunc = F.pad(means[uu].view(n, rank, n_srgeom), (0, 1))
    trunc = neighb_kernel.b.srgeom_trunc_neighbs[gg]
    means_trunc = means_trunc.take_along_dim(trunc[:, None, :], dim=2)
    kriging_weights = neighb_kernel.b.space_whitened_kriging_weights[
        drift_neighbs.b.probe_neighb_ids[gg]
    ]
    wpm = torch.einsum("nqdg,nrg->nqrd", kriging_weights, means_trunc)
    wpm = wpm.reshape(n, wpm.shape[1], -1)
    lut_params.b.whitened_probe_means[i0:i1] = wpm

    edge_dots, cross_dots = _phase_edge_and_cross_dots(wpm[:, :, None], wpm[:, :, None])
    lut_params.b.mean_phase_edge_dots[i0:i1] = edge_dots[:, :, 0, 0]
    lut_params.b.mean_phase_cross_dots[i0:i1] = cross_dots[:, :, 0, 0]


def _update_forward_lut_ppca_batch(
    lut_params: ForwardLUTParams,
    i0: int,
    i1: int,
    bases: Tensor,
    unit_drift_lut: NeighborhoodLUT,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
):
    """Like the mean version but for the bases."""
    M = bases.shape[1]
    n = i1 - i0
    uu = unit_drift_lut.b.unit_ids[i0:i1]
    gg = unit_drift_lut.b.neighb_ids[i0:i1]
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    rank = bases.shape[2] // n_srgeom

    bases_trunc = F.pad(bases[uu].view(n, M, rank, n_srgeom), (0, 1))
    trunc = neighb_kernel.b.srgeom_trunc_neighbs[gg]
    bases_trunc = bases_trunc.take_along_dim(trunc[:, None, None, :], dim=3)
    kriging_weights = neighb_kernel.b.space_whitened_kriging_weights[
        drift_neighbs.b.probe_neighb_ids[gg]
    ]
    wpb = torch.einsum("nqdg,nmrg->nqmrd", kriging_weights, bases_trunc)
    wpb = wpb.reshape(n, wpb.shape[1], M, -1)
    assert lut_params.whitened_probe_bases is not None
    lut_params.b.whitened_probe_bases[i0:i1] = wpb

    wpm = lut_params.b.whitened_probe_means[i0:i1, :, None]
    edge_dots, cross_dots = _phase_edge_and_cross_dots(wpb, wpm)
    lut_params.b.basis_mean_phase_edge_dots[i0:i1] = edge_dots[..., 0]
    lut_params.b.basis_mean_phase_cross_dots[i0:i1] = cross_dots[..., 0]
    edge_dots, cross_dots = _phase_edge_and_cross_dots(wpb, wpb)
    lut_params.b.basis_phase_edge_dots[i0:i1] = edge_dots
    lut_params.b.basis_phase_cross_dots[i0:i1] = cross_dots


def _phase_edge_and_cross_dots(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Inner products, symmetric cross term dots across adjacent edges."""
    phase_edge_dots = a @ b.mT
    phase_cross_dots = a[:, :-1] @ b[:, 1:].mT
    phase_cross_dots += a[:, 1:] @ b[:, :-1].mT
    return phase_edge_dots, phase_cross_dots


class ForwardMixtureModel(BaseMixtureModel):
    LP_MIN = -1000.0

    def __init__(
        self,
        *,
        log_proportions: Tensor,
        means: Tensor,
        bases: Tensor | None,
        noise_log_prop: Tensor | None,
        probe_neighb_cov: NeighborhoodCovariance,
        noise: KroneckerNoise,
        neighb_kernel: NeighborhoodMaternKernel,
        drift_neighbs: DriftNeighborhoods,
        lut_puff: float = 1.5,
        known_lut: NeighborhoodLUT | None = None,
        seed: int | np.random.Generator | torch.Generator = 0,
        p: TMMParams,
        fp: ForwardMixtureParams,
    ):
        # TODO: friend_distance how?
        assert not p.whiten_dist
        super().__init__(
            unit_ids=torch.arange(means.shape[0], device=log_proportions.device),
            signal_rank=0 if bases is None else bases.shape[1],
            erp=None,
            neighb_cov=probe_neighb_cov,
            noise=noise,
            p=p,
        )
        self.fp = fp
        self.lut_puff = lut_puff
        self.neighb_kernel = neighb_kernel
        self.drift_neighbs = drift_neighbs
        if noise_log_prop is not None:
            assert (
                log_proportions.untyped_storage().data_ptr
                != noise_log_prop.untyped_storage().data_ptr
            )
        self.register_buffer("log_proportions", log_proportions)
        self.register_buffer_or_none("noise_log_prop", noise_log_prop)
        self.register_buffer("means", means)
        self.register_buffer_or_none("bases", bases)
        assert self.b.means.is_contiguous()
        assert means.shape[1] == noise.rank * neighb_kernel.b.srgeom.shape[0]
        if bases is not None:
            assert self.b.bases.is_contiguous()
            assert bases.shape[0] == self.n_units
            assert bases.shape[2] == means.shape[1]
        self.eps = torch.tensor(tiny, device=means.device)

        self.lut_params: ForwardLUTParams | None = None
        if known_lut is None:
            self.lut = NeighborhoodLUT(
                unit_ids=torch.arange(0),
                neighb_ids=torch.arange(0),
                lut=torch.arange(0)[None],
            )
        else:
            self.lut = known_lut
        self.unit_drift_lut = NeighborhoodLUT(
            unit_ids=torch.arange(0),
            neighb_ids=torch.arange(0),
            lut=torch.arange(0)[None],
        )
        self.rg = spawn_torch_rg(seed, device=means.device)

    def non_noise_log_proportion(self):
        return self.b.log_proportions.logsumexp(dim=0)

    @property
    def centroids(self) -> Tensor:
        return self.b.means

    def update_lut(
        self,
        lut: NeighborhoodLUT,
        *,
        no_parameter_changes: bool = False,
        puff: float | None = None,
    ):
        if no_parameter_changes and self.lut.eq(lut):
            return
        self.lut = lut
        self.unit_drift_lut = NeighborhoodLUT.from_mask(
            (lut.b.lut < lut.b.unit_ids.shape[0])[
                :, self.drift_neighbs.b.stable_neighb_ids
            ]
        )
        if self.lut_params is None:
            puff = puff if puff is not None else self.lut_puff
            self.lut_params = ForwardLUTParams.from_lut(
                self.b.means,
                self.b.bases,
                self.neighb_kernel,
                self.drift_neighbs,
                self.unit_drift_lut,
                puff=puff,
            )
        else:
            self.lut_params.update(
                self.b.means,
                self.b.bases,
                self.neighb_kernel,
                self.drift_neighbs,
                self.unit_drift_lut,
            )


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
