import math
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, NamedTuple, Self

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
from ..util.internal_config import (
    ClusteringFeaturesConfig,
    ComputationConfig,
    RefinementConfig,
)
from ..util.interpolation_util import SpikeNeighborhoods, pad_geom
from ..util.job_util import ensure_computation_config
from ..util.logging_util import progrange
from ..util.motion import MotionInfo
from ..util.noise_util import KroneckerNoise
from ..util.py_util import databag, panic
from ..util.spiketorch import spawn_torch_rg
from ..util.torch_util import BModule, torch_compiler
from .cluster_util import decrumb
from .mixture import (
    BaseMixtureModel,
    BatchLocalLUTs,
    EMResult,
    FullProposalDataView,
    NeighborhoodCovariance,
    NeighborhoodLUT,
    RobustnessStrategy,
    Scores,
    SparseCandidates,
    SpikeDataBatch,
    StreamingSpikeData,
    TMMParams,
    TruncatedSpikeData,
    _add_spike_elbos_,
    _count_batch,
    _huber_twicerho_and_weight,
    _pick_search_size,
    _pinned_copy,
    _sparse_candidate_batches,
    _whiten_and_noise_score,
    labels_from_scores_,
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


def matern_krigweights(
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
    krigweights = torch.cholesky_solve(target_kernels, chol)[:, :, 0]
    return krigweights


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
        swkrigweights: Tensor,
        srgeom_trunc_neighbs: Tensor,
    ):
        super().__init__()
        self.kernel_length_scale_um = kernel_length_scale_um
        self.kernel_phase_bins = kernel_phase_bins
        assert phase_bin_edges.shape == (kernel_phase_bins + 1,)
        assert swkrigweights.ndim == 4
        assert swkrigweights.shape[1] == kernel_phase_bins + 1
        assert srgeom_trunc_neighbs.shape[1] == swkrigweights.shape[3]
        self.register_buffer("srgeom", srgeom)
        self.register_buffer("phase_bin_edges", phase_bin_edges)
        self.register_buffer("swkrigweights", swkrigweights)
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
        swkrigweights = torch.zeros(krig_shape)
        for p, chans in enumerate(probe_neighb_chans):
            valid = chans < n_chans
            gp = torch.as_tensor(geom[chans[valid]], dtype=torch.float64)
            targets = gp[None] + phase_offsets
            (inear,) = near[p].nonzero(as_tuple=True)
            krigweights = matern_krigweights(
                srgeom_pos[inear],
                targets.view(-1, 2),
                kernel_length_scale_um,
                kernel_truncation_radius_um,
            ).view(kernel_phase_bins + 1, -1, inear.numel())
            del targets
            swkrigweights[p, :, :, : inear.numel()] = (
                spatial_whitener[p][:, torch.from_numpy(valid)] @ krigweights
            ).to(torch.float32)
            del krigweights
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
            swkrigweights=swkrigweights,
            srgeom_trunc_neighbs=srgeom_trunc_neighbs,
        )
        return neighb_kernel

    def drift_phase_bins(self, drift_phases: Tensor) -> tuple[Tensor, Tensor]:
        edges = self.b.phase_bin_edges
        phase_bin = torch.bucketize(drift_phases, edges[1:-1], right=True)
        phase_bin_offset = (drift_phases - edges[phase_bin]) * self.kernel_phase_bins
        return phase_bin, phase_bin_offset


MStepSolver = Literal["joint", "ecm"]


@databag
class ForwardMixtureParams:
    mean_prior_std: float = 3.0
    basis_prior_std: float = 0.5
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
        _, n_phase_edges, max_probe_nc, _ = neighb_kernel.b.swkrigweights.shape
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
        names = ["whitened_probe_means"]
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
    are applied), on top of working in a temporally-whitened parametrization.

    These are computed at each phase bin edge.
    """
    n = i1 - i0
    uu = unit_drift_lut.b.unit_ids[i0:i1]
    gg = unit_drift_lut.b.neighb_ids[i0:i1]
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    feat_rank = means.shape[1] // n_srgeom

    trunc = neighb_kernel.b.srgeom_trunc_neighbs[gg]
    means_trunc = F.pad(means[uu].view(n, feat_rank, n_srgeom), (0, 1))
    means_trunc = means_trunc.take_along_dim(trunc[:, None, :], dim=2)
    swkrigweights = neighb_kernel.b.swkrigweights[drift_neighbs.b.probe_neighb_ids[gg]]
    wpm = torch.einsum("nqdg,nrg->nqrd", swkrigweights, means_trunc)
    wpm = wpm.reshape(n, wpm.shape[1], -1)
    lut_params.b.whitened_probe_means[i0:i1] = wpm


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
    feat_rank = bases.shape[2] // n_srgeom

    trunc = neighb_kernel.b.srgeom_trunc_neighbs[gg]
    bases_trunc = F.pad(
        bases[uu].view(n, M, feat_rank, n_srgeom), (0, 1)
    ).take_along_dim(trunc[:, None, None, :], dim=3)
    swkrigweights = neighb_kernel.b.swkrigweights[drift_neighbs.b.probe_neighb_ids[gg]]
    wpb = torch.einsum("nqdg,nmrg->nqmrd", swkrigweights, bases_trunc)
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


class UnitFootprints(BModule):
    def __init__(
        self,
        *,
        in_footprint: Tensor,
        unit_srgeom_footprint: Tensor,
        trunc_footprint_ixs: Tensor,
        footprint_kernel_chol: Tensor,
        footprint_kernel_inv: Tensor,
    ):
        super().__init__()
        n_units, max_footprint = unit_srgeom_footprint.shape
        assert in_footprint.shape[0] == n_units
        assert footprint_kernel_chol.shape == (n_units, max_footprint, max_footprint)
        assert footprint_kernel_inv.shape == (n_units, max_footprint, max_footprint)
        self.register_buffer("in_footprint", in_footprint)
        self.register_buffer("unit_srgeom_footprint", unit_srgeom_footprint)
        self.register_buffer("trunc_footprint_ixs", trunc_footprint_ixs)
        self.register_buffer("footprint_kernel_chol", footprint_kernel_chol)
        self.register_buffer("footprint_kernel_inv", footprint_kernel_inv)

    @classmethod
    def from_lut(
        cls,
        unit_drift_lut: NeighborhoodLUT,
        neighb_kernel: NeighborhoodMaternKernel,
        n_units: int,
    ) -> Self:
        srgeom = neighb_kernel.b.srgeom
        n_srgeom = srgeom.shape[0]
        device = srgeom.device
        unit_ids = unit_drift_lut.b.unit_ids
        trunc = neighb_kernel.b.srgeom_trunc_neighbs[unit_drift_lut.b.neighb_ids]

        in_footprint = torch.zeros(
            (n_units, n_srgeom + 1), dtype=torch.bool, device=device
        )
        in_footprint[unit_ids[:, None], trunc] = True
        in_footprint[:, n_srgeom] = False
        max_footprint = int(in_footprint.sum(dim=1).max())
        footprint = torch.where(
            in_footprint[:, :n_srgeom], torch.arange(n_srgeom, device=device), n_srgeom
        )
        footprint = footprint.sort(dim=1).values[:, :max_footprint]

        positions = torch.where(
            in_footprint, in_footprint.cumsum(dim=1) - 1, max_footprint
        )
        trunc_footprint_ixs = positions[unit_ids[:, None], trunc]
        del positions

        valid = footprint < n_srgeom
        footprint_pos = F.pad(srgeom, (0, 0, 0, 1))[footprint]
        dff = torch.cdist(
            footprint_pos, footprint_pos, compute_mode="donot_use_mm_for_euclid_dist"
        )
        kernel = torch.where(
            torch.logical_and(valid[:, :, None], valid[:, None, :]),
            matern_nu1(dff, neighb_kernel.kernel_length_scale_um),
            torch.eye(max_footprint, dtype=dff.dtype, device=device),
        )
        del dff
        footprint_kernel_chol = torch.linalg.cholesky(kernel)
        del kernel
        footprint_kernel_inv = torch.cholesky_inverse(footprint_kernel_chol)
        return cls(
            in_footprint=in_footprint,
            unit_srgeom_footprint=footprint,
            trunc_footprint_ixs=trunc_footprint_ixs,
            footprint_kernel_chol=footprint_kernel_chol,
            footprint_kernel_inv=footprint_kernel_inv.to(torch.float32),
        )


def _gather_footprint_values(params: Tensor, footprint: Tensor) -> Tensor:
    return F.pad(params, (0, 1)).take_along_dim(footprint[:, None, :], dim=2)


def _scatter_footprint_values_(params: Tensor, values: Tensor, footprint: Tensor):
    padded = F.pad(params, (0, 1))
    padded.scatter_(2, footprint[:, None, :].expand_as(values), values)
    params.copy_(padded[:, :, :-1])


def _krige_new_footprint_channels_(
    *,
    means: Tensor,
    bases: Tensor | None,
    old_footprints: UnitFootprints,
    new_footprints: UnitFootprints,
    neighb_kernel: NeighborhoodMaternKernel,
):
    """Fill newly added srgeom chans by kriging imputation cond mean: K_new,old K_old,old^inv z"""
    srgeom = neighb_kernel.b.srgeom
    n_units = means.shape[0]
    n_srgeom = srgeom.shape[0]
    old_footprint = old_footprints.b.unit_srgeom_footprint
    new_footprint = new_footprints.b.unit_srgeom_footprint

    new_ixs = torch.where(
        old_footprints.b.in_footprint.take_along_dim(new_footprint, dim=1),
        n_srgeom,
        new_footprint,
    )

    srgeom_pos = F.pad(srgeom, (0, 0, 0, 1))
    cross_kernel = matern_nu1(
        torch.cdist(
            srgeom_pos[old_footprint],
            srgeom_pos[new_footprint],
            compute_mode="donot_use_mm_for_euclid_dist",
        ),
        neighb_kernel.kernel_length_scale_um,
    )
    krigweights = torch.cholesky_solve(
        cross_kernel, old_footprints.b.footprint_kernel_chol
    )
    del cross_kernel

    feat_rank = means.shape[1] // n_srgeom
    means = means.view(n_units, feat_rank, n_srgeom)
    values = _gather_footprint_values(means, old_footprint).double() @ krigweights
    _scatter_footprint_values_(means, values.to(means.dtype), new_ixs)
    if bases is None:
        return
    bases = bases.view(n_units, -1, n_srgeom)
    values = _gather_footprint_values(bases, old_footprint).double() @ krigweights
    _scatter_footprint_values_(bases, values.to(bases.dtype), new_ixs)


@databag
class ForwardSufficientStatistics:
    noise_N: Tensor | None
    resp_N: Tensor
    N: Tensor
    Nlut: Tensor
    R: Tensor
    Ulut_lerp_edge: Tensor
    Ulut_lerp_cross: Tensor

    @classmethod
    def zeros(
        cls,
        *,
        n_units: int,
        n_lut: int,
        n_srgeom: int,
        feature_rank: int,
        signal_rank: int,
        n_phase_edges: int,
        skip_noise: bool,
        device: torch.device,
        count_dtype=torch.double,
    ) -> Self:
        hat_dim = signal_rank + 1
        if skip_noise:
            noise_N = None
        else:
            noise_N = torch.zeros((), device=device, dtype=count_dtype)
        return cls(
            noise_N=noise_N,
            resp_N=torch.zeros((n_units,), device=device, dtype=count_dtype),
            N=torch.zeros((n_units,), device=device, dtype=count_dtype),
            Nlut=torch.zeros((n_lut,), device=device, dtype=count_dtype),
            R=torch.zeros((n_units, n_srgeom, hat_dim, feature_rank), device=device),
            Ulut_lerp_edge=torch.zeros(
                (n_lut, n_phase_edges, hat_dim, hat_dim), device=device
            ),
            Ulut_lerp_cross=torch.zeros(
                (n_lut, n_phase_edges - 1, hat_dim, hat_dim), device=device
            ),
        )

    def combine(self, other: "ForwardSufficientStatistics", eps: Tensor):
        self.resp_N += other.resp_N
        self.N += other.N
        w_N = other.N.div_(self.N.clamp(min=eps))
        self.Nlut += other.Nlut

        self.R += other.R.sub_(self.R).mul_(w_N[:, None, None, None])

        if self.noise_N is not None:
            assert other.noise_N is not None
            self.noise_N += other.noise_N

        w_Nlut = other.Nlut.div_(self.Nlut.clamp(min=eps))[:, None, None, None]
        du = other.Ulut_lerp_edge.sub_(self.Ulut_lerp_edge).mul_(w_Nlut)
        self.Ulut_lerp_edge += du
        du = other.Ulut_lerp_cross.sub_(self.Ulut_lerp_cross).mul_(w_Nlut)
        self.Ulut_lerp_cross += du


@databag
class ForwardEStepResult:
    candidates: Tensor
    stats: ForwardSufficientStatistics
    elbo: Tensor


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
                log_proportions.untyped_storage().data_ptr()
                != noise_log_prop.untyped_storage().data_ptr()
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
        self.rg = spawn_torch_rg(seed, device=means.device)

        srgeom = neighb_kernel.b.srgeom
        srgeom_kernel = matern_nu1(
            torch.cdist(srgeom, srgeom, compute_mode="donot_use_mm_for_euclid_dist"),
            neighb_kernel.kernel_length_scale_um,
        )
        self.srgeom_kernel_logdet = (
            torch.linalg.cholesky(srgeom_kernel).diagonal().log_().sum().mul_(2.0)
        )
        del srgeom_kernel

        self.lut_params: ForwardLUTParams | None = None
        self.footprints: UnitFootprints | None = None
        self.lut = self.unit_drift_lut = NeighborhoodLUT(
            unit_ids=torch.arange(0),
            neighb_ids=torch.arange(0),
            lut=torch.arange(0)[None],
        )

    def change_rank(
        self, new_signal_rank: int, train_data: TruncatedSpikeData, train_scores: Scores
    ):
        assert self.noise is not None
        assert self.signal_rank == 0
        assert self.footprints is not None
        assert self.lut_params is not None
        assert train_scores.responsibilities is not None
        if new_signal_rank == 0:
            return
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        footprint = self.footprints.b.unit_srgeom_footprint
        max_footprint = footprint.shape[1]
        footprint_bases = self.b.means.new_zeros(
            (self.n_units, new_signal_rank, self.noise.rank, max_footprint)
        )
        labels = labels_from_scores_(train_scores)
        units = labels.unique()
        for k in units[units >= 0].tolist():
            kdata = train_data.dense_slice_by_unit(k, gen=self.rg, labels=labels)
            assert kdata is not None
            assert kdata.drift_neighb_ids is not None
            assert kdata.drift_phases is not None
            assert (train_scores.candidates[kdata.indices, 0] == k).all()
            weights = train_scores.responsibilities[kdata.indices, 0]
            gram, prec = _unit_basis_moments(
                whitenedx=kdata.whitenedx,
                drift_neighb_ids=kdata.drift_neighb_ids,
                drift_phases=kdata.drift_phases,
                weights=weights,
                unit_id=k,
                unit_drift_lut=self.unit_drift_lut,
                lut_params=self.lut_params,
                footprints=self.footprints,
                neighb_kernel=self.neighb_kernel,
                drift_neighbs=self.drift_neighbs,
            )
            g = prec.shape[0]
            footprint_bases[k, :, :, :g] = _initialize_forward_bases(
                gram=gram,
                prec=prec,
                wsum=weights.sum(),
                footprint_kernel_inv=self.footprints.b.footprint_kernel_inv[k, :g, :g],
                basis_prior_std=self.fp.basis_prior_std,
                rank=new_signal_rank,
            )

        self.del_none_buffer("bases")
        self.register_buffer(
            "bases",
            self.b.means.new_zeros(
                (self.n_units, new_signal_rank, self.b.means.shape[1])
            ),
        )
        self.signal_rank = new_signal_rank
        _scatter_footprint_values_(
            self.b.bases.view(self.n_units, -1, n_srgeom),
            footprint_bases.view(self.n_units, -1, max_footprint),
            footprint,
        )
        self.lut_params = None
        self.update_lut(self.lut)

    @classmethod
    def initialize_from_data_with_labels(
        cls,
        *,
        data: TruncatedSpikeData,
        probe_neighb_cov: NeighborhoodCovariance,
        noise: KroneckerNoise,
        neighb_kernel: NeighborhoodMaternKernel,
        drift_neighbs: DriftNeighborhoods,
        seed: int | np.random.Generator | torch.Generator = 0,
        p: TMMParams,
        fp: ForwardMixtureParams,
    ) -> Self:
        assert data.candidates is not None
        labels = data.candidates[:, 0]
        n_units = int(labels.max()) + 1
        units, counts = labels[labels >= 0].unique(return_counts=True)
        log_props = labels.new_zeros((n_units + 1,), dtype=torch.float32)
        log_props[units] = counts.to(log_props.dtype)
        log_props[-1] = log_props[:n_units].mean()
        log_props = F.log_softmax(log_props.log_(), dim=0).clamp_(min=cls.LP_MIN)

        n_srgeom = neighb_kernel.b.srgeom.shape[0]
        self = cls(
            log_proportions=log_props[:n_units].clone(),
            means=log_props.new_zeros((n_units, noise.rank * n_srgeom)),
            bases=None,
            noise_log_prop=log_props[n_units].clone(),
            probe_neighb_cov=probe_neighb_cov,
            noise=noise,
            neighb_kernel=neighb_kernel,
            drift_neighbs=drift_neighbs,
            seed=seed,
            p=p,
            fp=fp,
        )
        label_lut = NeighborhoodLUT.from_candidates_and_neighborhoods(
            candidates=data.candidates[:, :1],
            neighborhoods=data.neighborhoods,
            neighb_supset=data.neighb_supset,
            n_units=n_units,
            neighborhood_ids=data.stable_neighb_ids,
        )
        self.update_lut(label_lut)

        assert self.lut_params is not None
        stats = ForwardSufficientStatistics.zeros(
            n_units=n_units,
            n_lut=self.lut_params.n_lut,
            n_srgeom=n_srgeom,
            feature_rank=noise.rank,
            signal_rank=0,
            n_phase_edges=neighb_kernel.kernel_phase_bins + 1,
            skip_noise=True,
            device=self.b.means.device,
        )
        for batch in data.batches():
            batch_labels = batch.candidates[:, :1]
            label_resp = (batch_labels >= 0).to(batch.whitenedx.dtype)
            label_scores = Scores(
                log_liks=torch.zeros_like(label_resp),
                responsibilities=label_resp,
                candidates=batch_labels,
                duties=None,
            )
            stats.combine(self.estep_stats_batch(batch, label_scores), eps=self.eps)
        self.m_step(stats, skip_proportions=True)
        self.update_lut(label_lut)
        return self

    def non_noise_log_proportion(self):
        return self.b.log_proportions.logsumexp(dim=0)

    @property
    def centroids(self) -> Tensor:
        """Zero-extended outside the footprint

        TODO: handle low-sample chans here or in unit_distances(). They will make distances weird.
        """
        assert self.footprints is not None
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        in_footprint = self.footprints.b.in_footprint[:, None, :n_srgeom]
        means = self.b.means.view(self.n_units, -1, n_srgeom)
        return (means * in_footprint).view(self.n_units, -1)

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
        footprints = UnitFootprints.from_lut(
            self.unit_drift_lut, self.neighb_kernel, self.n_units
        )
        if self.footprints is not None:
            _krige_new_footprint_channels_(
                means=self.b.means,
                bases=self.b.bases,
                old_footprints=self.footprints,
                new_footprints=footprints,
                neighb_kernel=self.neighb_kernel,
            )
        self.footprints = footprints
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

    def score_batch(
        self,
        batch: SpikeDataBatch,
        *,
        n_candidates: int,
        fixed_responsibilities: Tensor | None = None,
        skip_responsibility: bool = False,
        skip_noise: bool = False,
        scands: SparseCandidates | None = None,
        allow_blanks: bool = False,
        force_rank0: bool = False,
    ) -> Scores:
        assert self.lut_params is not None
        assert batch.probe_neighb_ids is not None
        assert batch.drift_neighb_ids is not None
        assert batch.drift_phases is not None
        # TODO: Huber constants (needs to be per unit?)
        assert self.p.robust_strategy == "none"
        phase_bin, phase_bin_offset = self.neighb_kernel.drift_phase_bins(
            batch.drift_phases
        )
        return _score_forward_batch(
            candidates=batch.candidates,
            drift_neighb_ids=batch.drift_neighb_ids,
            probe_neighb_ids=batch.probe_neighb_ids,
            phase_bin=phase_bin,
            phase_bin_offset=phase_bin_offset,
            n_candidates=n_candidates,
            whitenedx=batch.whitenedx,
            noise_logliks=batch.noise_logliks,
            log_proportions=self.b.log_proportions,
            noise_log_prop=self.b.noise_log_prop,
            lut_params=self.lut_params,
            unit_drift_lut=self.unit_drift_lut,
            lik_const=self.neighb_cov.b.lik_const,
            fixed_responsibilities=fixed_responsibilities,
            skip_responsibility=skip_responsibility,
            robust_strategy=self.p.robust_strategy,
            scands=scands,
            static_size=batch.candidate_count,
            allow_blanks=allow_blanks,
            skip_noise=skip_noise,
            force_rank0=force_rank0,
        )

    def estep_stats_batch(
        self,
        batch: SpikeDataBatch,
        scores: Scores,
        *,
        scands: SparseCandidates | None = None,
        local_luts: BatchLocalLUTs | None = None,
        allow_blanks: bool = False,
    ) -> ForwardSufficientStatistics:
        assert self.lut_params is not None
        assert batch.drift_neighb_ids is not None
        assert batch.drift_phases is not None
        assert scores.responsibilities is not None
        if scands is None:
            [(scands, local_luts)] = _sparse_candidate_batches(
                scores.candidates,
                batch.drift_neighb_ids,
                self.unit_drift_lut,
                batch_size=scores.candidates.shape[0],
                allow_blanks=allow_blanks,
            )
        else:
            assert local_luts is not None
        if self.p.robust_strategy == "huber":
            assert scores.duties is not None
            mstep_weights = scores.duties
        elif self.p.robust_strategy == "none":
            mstep_weights = None
        else:
            panic(self.p.robust_strategy)
        phase_bin, phase_bin_offset = self.neighb_kernel.drift_phase_bins(
            batch.drift_phases
        )
        return _stat_pass_forward_batch(
            whitenedx=batch.whitenedx,
            phase_bin=phase_bin,
            phase_bin_offset=phase_bin_offset,
            responsibilities=scores.responsibilities,
            mstep_weights=mstep_weights,
            sample_weights=batch.sample_weights,
            scands=scands,
            local_luts=local_luts,
            n_candidates=scores.candidates.shape[1],
            n_units=self.n_units,
            lut_params=self.lut_params,
            neighb_kernel=self.neighb_kernel,
            drift_neighbs=self.drift_neighbs,
            eps=self.eps,
        )

    def e_step(
        self,
        data: TruncatedSpikeData | FullProposalDataView,
        *,
        show_progress: bool = False,
        allow_blanks: bool = False,
    ) -> ForwardEStepResult:
        assert self.lut_params is not None
        candidates = torch.empty(
            (data.N, data.n_candidates), dtype=torch.long, device=data.device
        )
        stats = ForwardSufficientStatistics.zeros(
            n_units=self.n_units,
            n_lut=self.lut_params.n_lut,
            n_srgeom=self.neighb_kernel.b.srgeom.shape[0],
            feature_rank=self.neighb_cov.feat_rank,
            signal_rank=self.signal_rank,
            n_phase_edges=self.neighb_kernel.kernel_phase_bins + 1,
            device=self.b.means.device,
            skip_noise=False,
        )
        elbo_sum = torch.zeros((), device=self.b.means.device, dtype=torch.double)
        elbo_weight = torch.zeros_like(elbo_sum)
        for batch in data.batches(show_progress=show_progress, desc="E"):
            batch_scores = self.score_batch(
                batch, n_candidates=data.n_candidates, allow_blanks=allow_blanks
            )
            batch_stats = self.estep_stats_batch(
                batch, batch_scores, allow_blanks=allow_blanks
            )
            stats.combine(batch_stats, eps=self.eps)
            _add_spike_elbos_(elbo_sum, batch_scores, batch.sample_weights)
            if batch.sample_weights is None:
                elbo_weight += batch.whitenedx.shape[0]
            else:
                elbo_weight += batch.sample_weights.sum()
            candidates[batch.batch] = batch_scores.candidates
        assert self.footprints is not None
        elbo_sum += _forward_unit_log_priors(
            footprint_params=self._footprint_parameters(),
            footprint_kernel_chol=self.footprints.b.footprint_kernel_chol,
            mean_prior_std=self.fp.mean_prior_std,
            basis_prior_std=self.fp.basis_prior_std,
            srgeom_kernel_logdet=self.srgeom_kernel_logdet,
            n_srgeom=self.neighb_kernel.b.srgeom.shape[0],
        ).sum()
        return ForwardEStepResult(
            candidates=candidates, stats=stats, elbo=elbo_sum / elbo_weight
        )

    def m_step(
        self,
        stats: ForwardSufficientStatistics,
        *,
        skip_proportions: bool = False,
        solve_batch_size: int = 64,
    ):
        assert self.footprints is not None
        if not skip_proportions:
            assert stats.noise_N is not None
            lp = torch.concatenate([stats.resp_N, stats.noise_N[None]])
            lp = F.log_softmax(lp.log_(), dim=0).clamp_(min=self.LP_MIN)
            self.b.log_proportions.copy_(lp[:-1])
            self.b.noise_log_prop.fill_(lp[-1])

        footprint_params = self._footprint_parameters()
        for u0 in range(0, self.n_units, solve_batch_size):
            u1 = min(self.n_units, u0 + solve_batch_size)
            L, R_footprint = _assemble_forward_L(
                stats=stats,
                unit_drift_lut=self.unit_drift_lut,
                footprints=self.footprints,
                neighb_kernel=self.neighb_kernel,
                drift_neighbs=self.drift_neighbs,
                mean_prior_std=self.fp.mean_prior_std,
                basis_prior_std=self.fp.basis_prior_std,
                unit_start=u0,
                unit_end=u1,
            )
            max_footprint = R_footprint.shape[2]
            if self.fp.mstep_solver == "joint":
                soln = _solve_forward_joint(L, R_footprint)
            elif self.fp.mstep_solver == "ecm":
                soln = _solve_forward_ecm(
                    L,
                    R_footprint,
                    footprint_params[u0:u1, :, :max_footprint],
                    self.fp.ecm_sweeps,
                )
            else:
                panic(self.fp.mstep_solver)
            footprint_params[u0:u1, :, :max_footprint] = soln
            del L, R_footprint, soln
        self._set_footprint_parameters_(footprint_params)

    def em(
        self,
        data: TruncatedSpikeData,
        *,
        show_progress: int = 1,
        allow_blanks: bool = False,
        min_iters: int | None = None,
    ) -> EMResult:
        # TODO: share with TMM
        assert self.lut_params is not None
        if show_progress:
            iters = progrange(self.p.em_iters, desc="EM")
        else:
            iters = range(self.p.em_iters)
        if min_iters is None:
            min_iters = self.p.min_em_iters
        elbos = []
        for j in iters:
            if j and self.p.full_proposal_every and not j % self.p.full_proposal_every:
                step_data = data.full_proposal_view(self.lut)
            else:
                step_data = data
            eres = self.e_step(
                step_data, show_progress=show_progress > 2, allow_blanks=allow_blanks
            )
            elb = eres.elbo.cpu().item()
            assert math.isfinite(elb)
            elbos.append(elb)
            if show_progress:
                iters.set_description(f"EM(elbo={elb:.3f})")  # type: ignore
            self.m_step(eres.stats)
            lut_changed, lut = data.update(eres.candidates, self.unit_distance_matrix())
            del lut_changed
            self.update_lut(lut)
            if j > min_iters and elbos[-1] - elbos[-2] < self.p.elbo_atol:
                break
        assert not self.p.em_iters or elbos[-1] > elbos[0] - 1e-3
        return EMResult(elbos=elbos)

    def soft_assign(
        self, *, data: TruncatedSpikeData, show_progress: bool = False
    ) -> Scores:
        # TODO: share with TMM
        assert self.p.robust_strategy == "none"
        assert data.candidates is not None
        distances = self.unit_distance_matrix()
        data.update_adjacency(n_units=self.n_units, un_adj_lut=self.lut)
        target_data = data.full_proposal_view(self.lut)
        assert target_data.proposal_is_complete
        dev = data.candidates.device
        scores = Scores(
            log_liks=torch.empty((data.N, data.n_candidates + 1), device=dev),
            responsibilities=torch.empty((data.N, data.n_candidates + 1), device=dev),
            candidates=torch.full((data.N, data.n_candidates), -1, device=dev),
            duties=None,
        )
        assert scores.responsibilities is not None
        for batch in target_data.batches(show_progress=show_progress):
            batch_scores = self.score_batch(
                batch, n_candidates=data.n_candidates, allow_blanks=True
            )
            assert batch_scores.responsibilities is not None
            scores.candidates[batch.batch] = batch_scores.candidates.to(dev)
            scores.log_liks[batch.batch] = batch_scores.log_liks.to(dev)
            scores.responsibilities[batch.batch] = batch_scores.responsibilities.to(dev)
        lut_changed, lut = data.update(
            scores.candidates, distances, expand_lut=True, skip_explore=True
        )
        assert not lut_changed or lut.eq(self.lut)
        return scores

    def _footprint_parameters(self) -> Tensor:
        assert self.footprints is not None
        footprint = self.footprints.b.unit_srgeom_footprint
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        means = self.b.means.view(self.n_units, -1, n_srgeom)
        footprint_params = _gather_footprint_values(means, footprint)[:, None].mT
        if self.b.bases is None:
            return footprint_params
        bases = self.b.bases.view(self.n_units, -1, n_srgeom)
        bases = _gather_footprint_values(bases, footprint)
        bases = bases.view(self.n_units, self.signal_rank, means.shape[1], -1).mT
        return torch.cat([bases, footprint_params], dim=1)

    def _set_footprint_parameters_(self, footprint_params: Tensor):
        assert self.footprints is not None
        footprint = self.footprints.b.unit_srgeom_footprint
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        means = self.b.means.view(self.n_units, -1, n_srgeom)
        _scatter_footprint_values_(means, footprint_params[:, -1].mT, footprint)
        if self.b.bases is None:
            return
        bases = self.b.bases.view(self.n_units, -1, n_srgeom)
        values = footprint_params[:, :-1].mT.reshape(
            self.n_units, -1, footprint.shape[1]
        )
        _scatter_footprint_values_(bases, values, footprint)


def _score_forward_batch(
    *,
    candidates: Tensor,
    drift_neighb_ids: Tensor,
    probe_neighb_ids: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    n_candidates: int,
    whitenedx: Tensor,
    noise_logliks: Tensor,
    log_proportions: Tensor,
    noise_log_prop: Tensor,
    lut_params: ForwardLUTParams,
    unit_drift_lut: NeighborhoodLUT,
    lik_const: Tensor,
    robust_strategy: RobustnessStrategy,
    scands: SparseCandidates | None = None,
    static_size: int | None = None,
    fixed_responsibilities: Tensor | None = None,
    skip_responsibility: bool = False,
    skip_noise: bool = False,
    allow_blanks: bool = False,
    force_rank0: bool = False,
):
    n, Ctot = candidates.shape
    assert whitenedx.shape[0] == n
    assert noise_logliks.shape == (n,)
    not_fixed = fixed_responsibilities is None
    do_resp = not_fixed and not skip_responsibility
    if not not_fixed:
        assert skip_noise

    if scands is None:
        scands = SparseCandidates.from_candidates_and_neighborhood_ids(
            candidates,
            drift_neighb_ids,
            unit_drift_lut,
            static_size=static_size,
            allow_blanks=allow_blanks,
        )

    lls = whitenedx.new_full((n, Ctot + int(not skip_noise)), fill_value=-torch.inf)
    if not skip_noise:
        lls[:, -1] = noise_logliks
        lls[:, -1] += noise_log_prop

    probe_ixs = probe_neighb_ids[scands.spike_ixs]
    if lut_params.signal_rank and not force_rank0:
        assert lut_params.whitened_probe_bases is not None
        sparse_lls, sparse_weights = _calc_loglik_forward_ppca(
            whitenedx=whitenedx,
            log_proportions=log_proportions,
            spike_ixs=scands.spike_ixs,
            lut_ixs=scands.lut_ixs,
            unit_ixs=scands.unit_ixs,
            probe_ixs=probe_ixs,
            phase_bin=phase_bin,
            phase_bin_offset=phase_bin_offset,
            lik_const=lik_const,
            whitened_probe_means=lut_params.b.whitened_probe_means,
            whitened_probe_bases=lut_params.b.whitened_probe_bases,
            basis_mean_phase_edge_dots=lut_params.b.basis_mean_phase_edge_dots,
            basis_mean_phase_cross_dots=lut_params.b.basis_mean_phase_cross_dots,
            basis_phase_edge_dots=lut_params.b.basis_phase_edge_dots,
            basis_phase_cross_dots=lut_params.b.basis_phase_cross_dots,
            huber_k=None,
        )
    else:
        sparse_lls, sparse_weights = _calc_loglik_forward_rank0(
            whitenedx=whitenedx,
            log_proportions=log_proportions,
            spike_ixs=scands.spike_ixs,
            lut_ixs=scands.lut_ixs,
            unit_ixs=scands.unit_ixs,
            probe_ixs=probe_ixs,
            phase_bin=phase_bin,
            phase_bin_offset=phase_bin_offset,
            lik_const=lik_const,
            whitened_probe_means=lut_params.b.whitened_probe_means,
            huber_k=None,
        )
    del probe_ixs

    # TODO: share below with tmm?
    lls[scands.spike_ixs, scands.candidate_ixs] = sparse_lls
    del sparse_lls
    if sparse_weights is None:
        huber_weights = None
    else:
        huber_weights = whitenedx.new_zeros((n, Ctot))
        huber_weights[scands.spike_ixs, scands.candidate_ixs] = sparse_weights
    del sparse_weights

    if do_resp:
        n_top = min(n_candidates, Ctot)
        toplls, topinds = torch.topk(lls[:, :-1], n_top, dim=1)
        candidates = candidates.take_along_dim(indices=topinds, dim=1)
        if huber_weights is not None:
            huber_weights = huber_weights.take_along_dim(indices=topinds, dim=1)
        if n_top < n_candidates:
            n_pad = n_candidates - n_top
            toplls = F.pad(toplls, (0, n_pad), value=-torch.inf)
            candidates = F.pad(candidates, (0, n_pad), value=-1)
            if huber_weights is not None:
                huber_weights = F.pad(huber_weights, (0, n_pad), value=0.0)
        toplls = torch.concatenate((toplls, lls[:, -1:]), dim=1)
    else:
        toplls = lls
    del lls

    if robust_strategy == "huber":
        assert huber_weights is not None
        assert huber_weights.shape == candidates.shape
        candidate_duties = huber_weights
    elif robust_strategy == "none":
        assert huber_weights is None
        candidate_duties = None
    else:
        panic(robust_strategy)

    if do_resp:
        responsibilities = torch.softmax(toplls, dim=1)
    else:
        responsibilities = fixed_responsibilities

    return Scores(
        log_liks=toplls,
        responsibilities=responsibilities,
        candidates=candidates,
        duties=candidate_duties,
    )


def _lerp_phase(
    x: Tensor, lut_ixs: Tensor, phase_bin: Tensor, phase_bin_offset: Tensor
) -> Tensor:
    """For x with shape (n_lut, P+1, ...), lerp between bin edges at offset."""
    lerp = x[lut_ixs, phase_bin] * (1.0 - phase_bin_offset)
    lerp += x[lut_ixs, phase_bin + 1] * phase_bin_offset
    return lerp


def _lerp_phase_dots(
    phase_edge_dots: Tensor,
    phase_cross_dots: Tensor,
    lut_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
) -> Tensor:
    """Helper for dot product of lerped things, computed based on dots at edges and cross terms.

    phase_bin_offset needs to be broadcast by the caller to match phase_edge_dots indexing result.
    """
    t = phase_bin_offset
    lerp_dots = phase_edge_dots[lut_ixs, phase_bin] * (1.0 - t).square()
    lerp_dots += phase_cross_dots[lut_ixs, phase_bin] * (t * (1.0 - t))
    lerp_dots += phase_edge_dots[lut_ixs, phase_bin + 1] * t.square()
    return lerp_dots


@torch_compiler(fullgraph=False)
def _forward_woodbury_terms(
    *,
    whitenedxsp: Tensor,
    lut_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    whitened_probe_bases: Tensor,
    basis_mean_phase_edge_dots: Tensor,
    basis_mean_phase_cross_dots: Tensor,
    basis_phase_edge_dots: Tensor,
    basis_phase_cross_dots: Tensor,
) -> tuple[Tensor, Tensor]:
    """Handle lerping needed to get each spike/unit's capacitance Cholesky and whitened resid-basis product."""
    lerp_basis = _lerp_phase(
        whitened_probe_bases, lut_ixs, phase_bin, phase_bin_offset[:, None, None]
    )
    basis_x_dots = lerp_basis.bmm(whitenedxsp[:, :, None])[:, :, 0]
    basis_mean_dots = _lerp_phase_dots(
        basis_mean_phase_edge_dots,
        basis_mean_phase_cross_dots,
        lut_ixs,
        phase_bin,
        phase_bin_offset[:, None],
    )
    basis_dots = _lerp_phase_dots(
        basis_phase_edge_dots,
        basis_phase_cross_dots,
        lut_ixs,
        phase_bin,
        phase_bin_offset[:, None, None],
    )

    basis_resid_dots = basis_x_dots.sub_(basis_mean_dots)
    cap = basis_dots
    cap.diagonal(dim1=-2, dim2=-1).add_(1.0)
    cap_chol, _ = torch.linalg.cholesky_ex(cap)
    return basis_resid_dots, cap_chol


@torch_compiler(fullgraph=False)
def _accumulate_forward_Ulut(  # noqa: N802
    *,
    hatU: Tensor,
    lut_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    n_lut: int,
    n_phase_edges: int,
) -> tuple[Tensor, Tensor]:
    hat_dim = hatU.shape[1]
    t = phase_bin_offset[:, None, None]

    Ulut_lerp_edge = hatU.new_zeros((n_lut * n_phase_edges, hat_dim, hat_dim))
    iphase0 = torch.add(phase_bin, lut_ixs, alpha=n_phase_edges)
    Ulut_lerp_edge.index_add_(0, iphase0, hatU * (1.0 - t).square())
    Ulut_lerp_edge.index_add_(0, iphase0 + 1, hatU * t.square())

    Ulut_lerp_cross = hatU.new_zeros((n_lut * (n_phase_edges - 1), hat_dim, hat_dim))
    iphase2 = torch.add(phase_bin, lut_ixs, alpha=n_phase_edges - 1)
    Ulut_lerp_cross.index_add_(0, iphase2, hatU * (t * (1.0 - t)))

    Ulut_lerp_edge = Ulut_lerp_edge.view(n_lut, n_phase_edges, hat_dim, hat_dim)
    Ulut_lerp_cross = Ulut_lerp_cross.view(n_lut, n_phase_edges - 1, hat_dim, hat_dim)
    return Ulut_lerp_edge, Ulut_lerp_cross


# After whitening, we want to compute the likelihood of x' ~ N(m, I + V'V), where
# the dimensions of m and V are (RD,) and (M, RD). m and V are interpolated
# across phase bin edges to the spike's continuous offset and whitened.
#
# Woodbury says
#     (x' - m)' (I + V'V)^-1 (x' - m)
#         = (x' - m)' [I - V' cap^-1 V] (x' - m),     cap = I_M + VV' = LL'
#         = |x' - m|^2 - |L^-1 V (x' - m)|^2
#
# |x' - m|^2 is residnormsq.
#
# below, basis_resid_dots computes V(x' - m) = Vx' - Vm:
#  - Vm can be read out from the phase edge and cross dots after phase-lerping.
#  - Vx' is basis_x_dots of _forward_woodbury_terms
#
# The log|cap|=log|I+V'V| term is computed from cholesky diag in the ppca model.
#
# lik_const handles the rest in whitened probe space:
#   lik_const[p] = log|C_t (x) C_s,p| + RD log(2pi)
# (up to Huber stuff.)


@torch_compiler(fullgraph=False)
def _calc_loglik_forward_rank0(
    *,
    whitenedx: Tensor,
    log_proportions: Tensor,
    spike_ixs: Tensor,
    lut_ixs: Tensor,
    unit_ixs: Tensor,
    probe_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    lik_const: Tensor,
    whitened_probe_means: Tensor,
    huber_k: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    q = phase_bin[spike_ixs]
    t = phase_bin_offset[spike_ixs]
    lerp_mean = _lerp_phase(whitened_probe_means, lut_ixs, q, t[:, None])
    resid = whitenedx[spike_ixs].sub_(lerp_mean)
    ll = resid.square_().sum(dim=1)
    if huber_k is None:
        weight = None
    else:
        ll, weight = _huber_twicerho_and_weight(ll, huber_k[probe_ixs])
    ll += lik_const[probe_ixs]
    ll *= -0.5
    ll += log_proportions[unit_ixs]
    return ll, weight


@torch_compiler(fullgraph=False)
def _calc_loglik_forward_ppca(
    *,
    whitenedx: Tensor,
    log_proportions: Tensor,
    spike_ixs: Tensor,
    lut_ixs: Tensor,
    unit_ixs: Tensor,
    probe_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    lik_const: Tensor,
    whitened_probe_means: Tensor,
    whitened_probe_bases: Tensor,
    basis_mean_phase_edge_dots: Tensor,
    basis_mean_phase_cross_dots: Tensor,
    basis_phase_edge_dots: Tensor,
    basis_phase_cross_dots: Tensor,
    huber_k: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    q = phase_bin[spike_ixs]
    t = phase_bin_offset[spike_ixs]
    whitenedxsp = whitenedx[spike_ixs]
    basis_resid_dots, cap_chol = _forward_woodbury_terms(
        whitenedxsp=whitenedxsp,
        lut_ixs=lut_ixs,
        phase_bin=q,
        phase_bin_offset=t,
        whitened_probe_bases=whitened_probe_bases,
        basis_mean_phase_edge_dots=basis_mean_phase_edge_dots,
        basis_mean_phase_cross_dots=basis_mean_phase_cross_dots,
        basis_phase_edge_dots=basis_phase_edge_dots,
        basis_phase_cross_dots=basis_phase_cross_dots,
    )
    lerp_mean = _lerp_phase(whitened_probe_means, lut_ixs, q, t[:, None])
    resid = whitenedxsp.sub_(lerp_mean)
    del whitenedxsp
    residnormsq = resid.square_().sum(dim=1)
    z = torch.linalg.solve_triangular(
        cap_chol, basis_resid_dots[:, :, None], upper=False
    )[:, :, 0]
    ll = residnormsq.sub_(z.square().sum(dim=1))
    if huber_k is None:
        weight = None
    else:
        ll, weight = _huber_twicerho_and_weight(ll, huber_k[probe_ixs])
    ll += lik_const[probe_ixs]
    ll += cap_chol.diagonal(dim1=-2, dim2=-1).log().sum(dim=1).mul_(2.0)
    ll *= -0.5
    ll += log_proportions[unit_ixs]
    return ll, weight


def _stat_pass_forward_batch(
    *,
    whitenedx: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    responsibilities: Tensor,
    mstep_weights: Tensor | None,
    sample_weights: Tensor | None,
    scands: SparseCandidates,
    local_luts: BatchLocalLUTs,
    n_candidates: int,
    n_units: int,
    lut_params: ForwardLUTParams,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
    eps: Tensor,
) -> ForwardSufficientStatistics:
    n = responsibilities.shape[0]
    if mstep_weights is not None:
        assert mstep_weights.shape == (n, n_candidates)
    if sample_weights is not None:
        assert sample_weights.shape == (n,)
        responsibilities = responsibilities * sample_weights[:, None]
    if mstep_weights is None:
        weightsflat = None
    else:
        weightsflat = mstep_weights[scands.spike_ixs, scands.candidate_ixs]
    noise_N, resp_N, N, Nlut, Qnflat, Qnflatlut = _count_batch(
        responsibilities=responsibilities,
        weightsflat=weightsflat,
        n_candidates=n_candidates,
        spike_ixs=scands.spike_ixs,
        candidate_ixs=scands.candidate_ixs,
        unit_ixs=scands.unit_ixs,
        lut_ixs=scands.lut_ixs,
        n_units=n_units,
        n_lut=lut_params.n_lut,
        eps=eps,
    )
    n_phase_edges = neighb_kernel.kernel_phase_bins + 1
    q = phase_bin[scands.spike_ixs]
    t = phase_bin_offset[scands.spike_ixs]
    if lut_params.signal_rank:
        assert lut_params.whitened_probe_bases is not None
        Ulut_lerp_edge, Ulut_lerp_cross, coefficients = _stat_pass_forward_batch_ppca(
            whitenedx=whitenedx,
            spike_ixs=scands.spike_ixs,
            lut_ixs=scands.lut_ixs,
            phase_bin=q,
            phase_bin_offset=t,
            weightsflat=weightsflat,
            Qnflat=Qnflat,
            Qnflatlut=Qnflatlut,
            n_lut=lut_params.n_lut,
            n_phase_edges=n_phase_edges,
            whitened_probe_bases=lut_params.b.whitened_probe_bases,
            basis_mean_phase_edge_dots=lut_params.b.basis_mean_phase_edge_dots,
            basis_mean_phase_cross_dots=lut_params.b.basis_mean_phase_cross_dots,
            basis_phase_edge_dots=lut_params.b.basis_phase_edge_dots,
            basis_phase_cross_dots=lut_params.b.basis_phase_cross_dots,
        )
    else:
        Ulut_lerp_edge, Ulut_lerp_cross = _accumulate_forward_Ulut(
            hatU=Qnflatlut[:, None, None],
            lut_ixs=scands.lut_ixs,
            phase_bin=q,
            phase_bin_offset=t,
            n_lut=lut_params.n_lut,
            n_phase_edges=n_phase_edges,
        )
        coefficients = Qnflat[:, None]
    R = _accumulate_forward_R(
        whitenedx=whitenedx,
        coefficients=coefficients,
        spike_ixs=scands.spike_ixs,
        phase_bin=q,
        phase_bin_offset=t,
        batch_local_lut_ixs=local_luts.batch_local_lut_ixs,
        batch_local_lut_unit_ids=local_luts.unit_ids,
        batch_local_swkrigweights=neighb_kernel.b.swkrigweights[
            drift_neighbs.b.probe_neighb_ids[local_luts.neighb_ids]
        ],
        batch_local_srgeom_trunc_neighbs=neighb_kernel.b.srgeom_trunc_neighbs[
            local_luts.neighb_ids
        ],
        n_units=n_units,
        n_srgeom=neighb_kernel.b.srgeom.shape[0],
    )
    return ForwardSufficientStatistics(
        noise_N=noise_N,
        resp_N=resp_N,
        N=N,
        Nlut=Nlut,
        R=R,
        Ulut_lerp_edge=Ulut_lerp_edge,
        Ulut_lerp_cross=Ulut_lerp_cross,
    )


@torch_compiler(fullgraph=False)
def _stat_pass_forward_batch_ppca(
    *,
    whitenedx: Tensor,
    spike_ixs: Tensor,
    lut_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    weightsflat: Tensor | None,
    Qnflat: Tensor,
    Qnflatlut: Tensor,
    n_lut: int,
    n_phase_edges: int,
    whitened_probe_bases: Tensor,
    basis_mean_phase_edge_dots: Tensor,
    basis_mean_phase_cross_dots: Tensor,
    basis_phase_edge_dots: Tensor,
    basis_phase_cross_dots: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    basis_resid_dots, cap_chol = _forward_woodbury_terms(
        whitenedxsp=whitenedx[spike_ixs],
        lut_ixs=lut_ixs,
        phase_bin=phase_bin,
        phase_bin_offset=phase_bin_offset,
        whitened_probe_bases=whitened_probe_bases,
        basis_mean_phase_edge_dots=basis_mean_phase_edge_dots,
        basis_mean_phase_cross_dots=basis_mean_phase_cross_dots,
        basis_phase_edge_dots=basis_phase_edge_dots,
        basis_phase_cross_dots=basis_phase_cross_dots,
    )
    T = torch.cholesky_inverse(cap_chol)
    ubar = T.bmm(basis_resid_dots[:, :, None])[:, :, 0]
    hatubar = F.pad(ubar, (0, 1), value=1.0)

    # Huber weights multiply E[u^]E[u^]' not T!
    hatU = F.pad(T, (0, 1, 0, 1))
    if weightsflat is None:
        hatU.addcmul_(hatubar[:, :, None], hatubar[:, None, :])
    else:
        whatubar = hatubar * weightsflat[:, None]
        hatU.addcmul_(whatubar[:, :, None], hatubar[:, None, :])
    hatU *= Qnflatlut[:, None, None]

    Ulut_lerp_edge, Ulut_lerp_cross = _accumulate_forward_Ulut(
        hatU=hatU,
        lut_ixs=lut_ixs,
        phase_bin=phase_bin,
        phase_bin_offset=phase_bin_offset,
        n_lut=n_lut,
        n_phase_edges=n_phase_edges,
    )
    hatubar.mul_(Qnflat[:, None])
    return Ulut_lerp_edge, Ulut_lerp_cross, hatubar


@torch_compiler(fullgraph=False)
def _accumulate_forward_R(  # noqa: N802
    *,
    whitenedx: Tensor,
    coefficients: Tensor,
    spike_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    batch_local_lut_ixs: Tensor,
    batch_local_lut_unit_ids: Tensor,
    batch_local_swkrigweights: Tensor,
    batch_local_srgeom_trunc_neighbs: Tensor,
    n_units: int,
    n_srgeom: int,
) -> Tensor:
    n = whitenedx.shape[0]
    n_luts, n_phase_edges, max_probe_nc, max_trunc = batch_local_swkrigweights.shape
    hat_dim = coefficients.shape[1]
    feat_rank = whitenedx.shape[1] // max_probe_nc
    hat_ix = torch.arange(hat_dim, device=whitenedx.device)
    t = phase_bin_offset[:, None]
    S = whitenedx.new_zeros((n_luts, n_phase_edges, hat_dim, n))
    bix_ = batch_local_lut_ixs[:, None]
    pix_ = phase_bin[:, None]
    hix_ = hat_ix[None, :]
    six_ = spike_ixs[:, None]
    S.index_put_((bix_, pix_, hix_, six_), coefficients * (1.0 - t))
    S.index_put_((bix_, pix_ + 1, hix_, six_), coefficients * t)
    edge_sums = S.view(n_luts * n_phase_edges * hat_dim, n) @ whitenedx
    del S
    edge_sums = edge_sums.view(n_luts, n_phase_edges, hat_dim * feat_rank, max_probe_nc)
    deterped = (edge_sums @ batch_local_swkrigweights).sum(dim=1)
    deterped = deterped.view(n_luts, hat_dim, feat_rank, max_trunc)

    R = whitenedx.new_zeros((n_units * (n_srgeom + 1), hat_dim, feat_rank))
    R_ixs = torch.add(
        batch_local_srgeom_trunc_neighbs,
        batch_local_lut_unit_ids[:, None],
        alpha=n_srgeom + 1,
    )
    R.index_add_(
        0,
        R_ixs.view(-1),
        deterped.permute(0, 3, 1, 2).reshape(-1, hat_dim, feat_rank),
    )
    R = R.view(n_units, n_srgeom + 1, hat_dim, feat_rank)
    return R[:, :n_srgeom]


def _assemble_forward_L(  # noqa: N802
    *,
    stats: ForwardSufficientStatistics,
    unit_drift_lut: NeighborhoodLUT,
    footprints: UnitFootprints,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
    mean_prior_std: float,
    basis_prior_std: float,
    unit_start: int,
    unit_end: int,
    batch_size: int = 64,
) -> tuple[Tensor, Tensor]:
    # footprints in this unit batch -- trim to max footprint size
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    n_units = unit_end - unit_start
    footprint = footprints.b.unit_srgeom_footprint[unit_start:unit_end]
    nfoot = int((footprint < n_srgeom).sum(dim=1).max())
    footprint = footprint[:, :nfoot]
    hat_dim = stats.Ulut_lerp_edge.shape[2]
    nfootpad = nfoot + 1

    # get unit_drift_lut entries for this unit batch
    lut_unit_ids = unit_drift_lut.b.unit_ids
    assert (lut_unit_ids.diff() >= 0).all()
    e0, e1 = torch.searchsorted(
        lut_unit_ids, torch.tensor([unit_start, unit_end], device=lut_unit_ids.device)
    ).tolist()
    unit_ids = lut_unit_ids[e0:e1] - unit_start
    trunc_footprint_ixs = footprints.b.trunc_footprint_ixs[e0:e1].clamp(max=nfoot)
    N = stats.N[unit_start:unit_end]
    N = torch.where(N == 0, 1.0, N)
    Nlut_N = (stats.Nlut[e0:e1] / N[unit_ids]).to(stats.Ulut_lerp_edge.dtype)
    Ulut_lerp = torch.cat(
        [stats.Ulut_lerp_edge[e0:e1], stats.Ulut_lerp_cross[e0:e1]], dim=1
    )
    Ulut_lerp = Ulut_lerp.flatten(2).mul_(Nlut_N[:, None, None])

    # deterp noise precisions
    probe_ids = drift_neighbs.b.probe_neighb_ids[unit_drift_lut.b.neighb_ids[e0:e1]]
    uniq_probe_ids, probe_ixs = torch.unique(probe_ids, return_inverse=True)
    del probe_ids
    swkrigweights = neighb_kernel.b.swkrigweights[uniq_probe_ids].mT
    deterp_prec = torch.cat(
        _phase_edge_and_cross_dots(swkrigweights, swkrigweights), dim=1
    ).flatten(2)
    del swkrigweights

    # L is the coefficient matrix for the main solve
    # ordinary TMM could just use the "U" matrix for this, but here we also have
    # a spatial operator to deal with, which enters the system by drift neighborhood
    # on that neighborhood's srgeom truncation set
    hat_ix = torch.arange(hat_dim, device=footprint.device)
    L = stats.Ulut_lerp_edge.new_zeros(n_units * (hat_dim * nfootpad) ** 2)
    for i0 in range(0, unit_ids.shape[0], batch_size):
        i1 = min(unit_ids.shape[0], i0 + batch_size)
        blocks = Ulut_lerp[i0:i1].mT @ deterp_prec[probe_ixs[i0:i1]]
        trunc_ixs = trunc_footprint_ixs[i0:i1]
        L_ixs = unit_ids[i0:i1, None, None, None, None] * hat_dim
        L_ixs = L_ixs + hat_ix[:, None, None, None]
        L_ixs = L_ixs * nfootpad + trunc_ixs[:, None, None, :, None]
        L_ixs = L_ixs * hat_dim + hat_ix[:, None, None]
        L_ixs = L_ixs * nfootpad + trunc_ixs[:, None, None, None, :]
        L.index_add_(0, L_ixs.view(-1), blocks.view(-1))
    L = L.view(n_units, hat_dim, nfootpad, hat_dim, nfootpad)
    L = L[:, :, :-1, :, :-1]

    # prior term
    footprint_kernel_inv = footprints.b.footprint_kernel_inv[
        unit_start:unit_end, :nfoot, :nfoot
    ]
    prior_var = N.new_full((hat_dim,), basis_prior_std**2)
    prior_var[-1] = mean_prior_std**2
    for h in range(hat_dim):
        prior_scale = (prior_var[h] * N).reciprocal_().to(L.dtype)
        L[:, h, :, h, :] += footprint_kernel_inv * prior_scale[:, None, None]
    L = L.reshape(n_units, hat_dim * nfoot, hat_dim * nfoot)

    # data piece. hat-column major
    R_footprint = _gather_footprint_values(
        stats.R[unit_start:unit_end].flatten(2).mT, footprint
    )
    R_footprint = R_footprint.view(n_units, hat_dim, -1, nfoot).mT
    return L, R_footprint.contiguous()


def _solve_forward_joint(L: Tensor, R_footprint: Tensor) -> Tensor:
    n_units, hat_dim, max_footprint, feat_rank = R_footprint.shape
    L_chol, _ = torch.linalg.cholesky_ex(L)
    soln = torch.cholesky_solve(
        R_footprint.view(n_units, hat_dim * max_footprint, feat_rank), L_chol
    )
    return soln.view(n_units, hat_dim, max_footprint, feat_rank)


def _solve_forward_ecm(
    L: Tensor, R_footprint: Tensor, initial: Tensor, ecm_sweeps: int
) -> Tensor:
    n_units, hat_dim, max_footprint, _ = R_footprint.shape
    L = L.view(n_units, hat_dim, max_footprint, hat_dim, max_footprint)
    L_diag = L.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
    L_diag_chol, _ = torch.linalg.cholesky_ex(L_diag)
    soln = initial.clone()
    for _ in range(ecm_sweeps):
        for h in (hat_dim - 1, *range(hat_dim - 1)):
            rhs = R_footprint[:, h] - torch.einsum("nikj,nkjr->nir", L[:, h], soln)
            rhs += L_diag[:, h] @ soln[:, h]
            soln[:, h] = torch.cholesky_solve(rhs, L_diag_chol[:, h])
    return soln


def _forward_unit_log_priors(
    *,
    footprint_params: Tensor,
    footprint_kernel_chol: Tensor,
    mean_prior_std: float,
    basis_prior_std: float,
    srgeom_kernel_logdet: Tensor,
    n_srgeom: int,
) -> Tensor:
    n_units, hat_dim, max_footprint, feat_rank = footprint_params.shape
    x = footprint_params.double().permute(0, 2, 1, 3)
    x = x.reshape(n_units, max_footprint, hat_dim * feat_rank)
    z = torch.linalg.solve_triangular(footprint_kernel_chol, x, upper=False)
    quad = z.square().sum(dim=1).view(n_units, hat_dim, feat_rank).sum(dim=2)
    prior_var = quad.new_full((hat_dim,), basis_prior_std**2)
    prior_var[-1] = mean_prior_std**2
    log_prior = quad / prior_var
    log_prior += feat_rank * (n_srgeom * torch.log(math.tau * prior_var))
    log_prior += feat_rank * srgeom_kernel_logdet
    return log_prior.sum(dim=1).mul_(-0.5)


def _unit_basis_moments(
    *,
    whitenedx: Tensor,
    drift_neighb_ids: Tensor,
    drift_phases: Tensor,
    weights: Tensor,
    unit_id: int,
    unit_drift_lut: NeighborhoodLUT,
    lut_params: ForwardLUTParams,
    footprints: UnitFootprints,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
) -> tuple[Tensor, Tensor]:
    """Compute second moments of deterp resids and the deterp noise precisions"""
    lut_ixs = unit_drift_lut.b.lut[unit_id, drift_neighb_ids]
    assert (lut_ixs < lut_params.n_lut).all()
    phase_bin, phase_bin_offset = neighb_kernel.drift_phase_bins(drift_phases)
    lerp_mean = _lerp_phase(
        lut_params.b.whitened_probe_means, lut_ixs, phase_bin, phase_bin_offset[:, None]
    )
    probe_ixs = drift_neighbs.b.probe_neighb_ids[drift_neighb_ids]
    lerp_swkrigweights = _lerp_phase(
        neighb_kernel.b.swkrigweights,
        probe_ixs,
        phase_bin,
        phase_bin_offset[:, None, None],
    )
    n, max_probe_nc, _ = lerp_swkrigweights.shape
    resid = (whitenedx - lerp_mean).view(n, -1, max_probe_nc)
    deterped_residuals = resid.bmm(lerp_swkrigweights)
    spike_deterp_prec = lerp_swkrigweights.mT.bmm(lerp_swkrigweights)
    del resid, lerp_swkrigweights

    trunc_footprint_ixs = footprints.b.trunc_footprint_ixs[lut_ixs]
    max_footprint = footprints.b.unit_srgeom_footprint.shape[1]
    g = int(footprints.b.in_footprint[unit_id].sum())
    feat_rank = deterped_residuals.shape[1]
    deterped_residuals = deterped_residuals.new_zeros(
        (n, feat_rank, max_footprint + 1)
    ).scatter_(
        2,
        trunc_footprint_ixs[:, None, :].expand_as(deterped_residuals),
        deterped_residuals,
    )
    deterped_residuals = deterped_residuals[:, :, :g].reshape(n, feat_rank * g)
    gram = (deterped_residuals * weights[:, None]).T @ deterped_residuals

    prec = deterped_residuals.new_zeros(((max_footprint + 1) ** 2,))
    prec_ixs = torch.add(
        trunc_footprint_ixs[:, None, :],
        trunc_footprint_ixs[:, :, None],
        alpha=max_footprint + 1,
    )
    prec.index_add_(
        0,
        prec_ixs.view(-1),
        (spike_deterp_prec * weights[:, None, None]).view(-1),
    )
    prec = prec.view(max_footprint + 1, max_footprint + 1)[:g, :g]
    return gram, prec


def _initialize_forward_bases(
    *,
    gram: Tensor,
    prec: Tensor,
    wsum: Tensor,
    footprint_kernel_inv: Tensor,
    basis_prior_std: float,
    rank: int,
    eps: float = 1e-5,
) -> Tensor:
    """Initialize bases with a GEVP

    This solves a PPCA-like problem on "deterpolated" residuals with a ridge term
    from the Matern prior.
    """
    g = prec.shape[0]
    feat_rank = gram.shape[0] // g
    assert gram.shape == (feat_rank * g, feat_rank * g)
    dtype = gram.dtype
    eye_feat = torch.eye(feat_rank, dtype=torch.float64, device=gram.device)
    eye_g = torch.eye(g, dtype=torch.float64, device=gram.device)
    prec = prec.double()
    # gevp rhs: deterped noise prec plus prior basis prec
    post_prec = prec + footprint_kernel_inv.double() / basis_prior_std**2
    post_prec_chol = torch.linalg.cholesky(post_prec)
    post_prec_spatial_whitener = torch.linalg.solve_triangular(
        post_prec_chol, eye_g, upper=False
    ).contiguous()
    post_prec_whitener = torch.kron(eye_feat, post_prec_spatial_whitener)
    gram = gram.double() - torch.kron(eye_feat, prec)
    s, V = torch.linalg.eigh(post_prec_whitener @ gram @ post_prec_whitener.T)
    s = s[-rank:].flip(0).clamp_(min=eps)
    V = post_prec_whitener.T @ V[:, -rank:].flip(1)
    flip = V.gather(0, V.abs().argmax(dim=0, keepdim=True)).sign()
    W = V * (flip * s.sqrt() * wsum.double().sqrt())
    return W.T.reshape(rank, feat_rank, g).to(dtype)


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
    train_order = torch.from_numpy(
        np.argsort(drift_neighb_ids.numpy(force=True)[train_ixs.numpy()], kind="stable")
    )
    train_ixs = train_ixs[train_order]
    if train_weights is not None:
        train_weights = train_weights[train_order]
    del train_order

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
        drift_neighb_ids=drift_neighb_ids,
        drift_phases=drift_phases,
    )

    train_x = x0[train_ixs].to(device)
    _t_whitenedx, _t_noise_logliks = _whiten_and_noise_score(
        x=train_x,
        neighborhoods=probe_neighbs.slice(train_ixs),
        neighb_cov=probe_neighb_cov,
    )
    _t_probe_neighb_ids = probe_neighbs.b.neighborhood_ids[train_ixs]
    _t_drift_neighb_ids = drift_neighb_ids[train_ixs]
    _t_drift_phases = drift_phases[train_ixs]
    if pin:
        _t_whitenedx = _pinned_copy(_t_whitenedx)
        _t_noise_logliks = _pinned_copy(_t_noise_logliks)
        _t_probe_neighb_ids = _pinned_copy(_t_probe_neighb_ids)
        _t_drift_neighb_ids = _pinned_copy(_t_drift_neighb_ids)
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
        drift_neighb_ids=_t_drift_neighb_ids,
        drift_phases=_t_drift_phases,
    )
    del train_x, _t_whitenedx, _t_noise_logliks
    del _t_probe_neighb_ids, _t_drift_neighb_ids, _t_drift_phases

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
        _v_drift_neighb_ids = drift_neighb_ids[val_ixs]
        _v_drift_phases = drift_phases[val_ixs]
        if pin:
            _v_whitenedx = _pinned_copy(_v_whitenedx)
            _v_noise_logliks = _pinned_copy(_v_noise_logliks)
            _v_probe_neighb_ids = _pinned_copy(_v_probe_neighb_ids)
            _v_drift_neighb_ids = _pinned_copy(_v_drift_neighb_ids)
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
            drift_neighb_ids=_v_drift_neighb_ids,
            drift_phases=_v_drift_phases,
        )
        del val_x, _v_whitenedx, _v_noise_logliks
        del _v_probe_neighb_ids, _v_drift_neighb_ids, _v_drift_phases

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


class ForwardMixtureAndDatasets(NamedTuple):
    model: ForwardMixtureModel
    train_data: TruncatedSpikeData
    val_data: TruncatedSpikeData | None
    full_data: StreamingSpikeData
    train_ixs: Tensor
    val_ixs: Tensor


def _one_hot_label_scores(labels: Tensor) -> Scores:
    has_label = (labels >= 0).float()
    return Scores(
        log_liks=torch.stack(
            [torch.zeros_like(has_label), torch.full_like(has_label, -torch.inf)], dim=1
        ),
        responsibilities=torch.stack([has_label, torch.zeros_like(has_label)], dim=1),
        candidates=labels[:, None],
        duties=None,
    )


def instantiate_and_bootstrap_forward_mixture(
    *,
    sorting: DARTsortSorting,
    motion: MotionInfo,
    tpca: "BaseTemporalPCA | None" = None,
    clustering_features_cfg: ClusteringFeaturesConfig,
    refinement_cfg: RefinementConfig,
    fp: ForwardMixtureParams,
    seed: np.random.Generator | int = 0,
    computation_cfg: ComputationConfig | None = None,
    kernel_length_scale_um: float = 100.0,
    kernel_truncation_radius_um: float = 60.0,
    kernel_phase_bins: int = 16,
) -> ForwardMixtureAndDatasets:
    rg = np.random.default_rng(seed)
    computation_cfg = ensure_computation_config(computation_cfg)
    device = computation_cfg.actual_device()
    fwd = get_forward_datasets(
        sorting=sorting,
        motion=motion,
        tpca=tpca,
        clustering_features_cfg=clustering_features_cfg,
        refinement_cfg=refinement_cfg,
        device=device,
        rg=rg,
    )
    train_data = fwd.train_data
    train_data.ensure_coverage(allow_new_units=True)
    srgeom = padded_srgeom(
        motion.geom, motion.rgeom, motion.pitch, kernel_truncation_radius_um
    )
    neighb_kernel = NeighborhoodMaternKernel.from_geometry(
        geom=motion.geom,
        srgeom=srgeom,
        pitch=motion.pitch,
        probe_neighbs=fwd.probe_neighbs,
        probe_neighb_cov=fwd.probe_neighb_cov,
        drift_neighbs=fwd.drift_neighbs,
        kernel_length_scale_um=kernel_length_scale_um,
        kernel_truncation_radius_um=kernel_truncation_radius_um,
        kernel_phase_bins=kernel_phase_bins,
    ).to(device)
    # TODO: friend distances need a replacement for whiten_dist
    p = replace(TMMParams.from_refinement_cfg(refinement_cfg), whiten_dist=False)
    model = ForwardMixtureModel.initialize_from_data_with_labels(
        data=train_data,
        probe_neighb_cov=fwd.probe_neighb_cov,
        noise=fwd.noise,
        neighb_kernel=neighb_kernel,
        drift_neighbs=fwd.drift_neighbs,
        seed=rg,
        p=p,
        fp=fp,
    )
    model.update_lut(train_data.bootstrap_candidates(model.unit_distance_matrix()))
    if refinement_cfg.signal_rank:
        if refinement_cfg.initialize_at_rank_0:
            model.em(train_data)
            scores = model.soft_assign(data=train_data)
        else:
            assert train_data.candidates is not None
            scores = _one_hot_label_scores(train_data.candidates[:, 0])
        model.change_rank(refinement_cfg.signal_rank, train_data, scores)
    return ForwardMixtureAndDatasets(
        model=model,
        train_data=train_data,
        val_data=fwd.val_data,
        full_data=fwd.full_data,
        train_ixs=fwd.train_ixs,
        val_ixs=fwd.val_ixs,
    )
