"""Truncated Gaussian-Wishart process

Inference in the model
  l_n ~ pi
  mu, W ~ Matern GP
  observed part of spike_n(x) | l_n ~ N(mu[l_n](x), W[l_n](x) @ W[l_n](x).T + noise)
with truncated expectation maximization.

See mixture.py for most of the details of cross validation, fitting, et cetera. This
file just holds stuff for the GP mixture itself. I'm calling it a forward model because
it solves a Bayesian inverse problem where motion is modeled by reading out parameters
at shifting positions (the forward operation from a latent geometry which plays the role
of inducing points in a subset of regressors, weight-space type GP).
"""

import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from linear_operator.utils.lanczos import lanczos_tridiag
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
    DARTsortInternalConfig,
    RefinementConfig,
)
from ..util.interpolation_util import SpikeNeighborhoods, pad_geom
from ..util.job_util import ensure_computation_config
from ..util.logging_util import get_logger
from ..util.motion import MotionInfo
from ..util.noise_util import KroneckerNoise
from ..util.py_util import databag, panic
from ..util.spiketorch import spawn_torch_rg
from ..util.torch_util import BModule, torch_compiler
from .cluster_util import decrumb
from .clustering_features import StableWaveformFeatures
from .mixture import (
    BadNumbersError,
    BaseMixtureModel,
    ComponentBlockData,
    ComponentBlockFitResult,
    DenseSpikeData,
    MixtureModelAndDatasets,
    NeighborhoodCovariance,
    NeighborhoodGroups,
    NeighborhoodLUT,
    RobustnessStrategy,
    Scores,
    SparseCandidates,
    SpikeDataBatch,
    StreamingSpikeData,
    TMMParams,
    TruncatedKmeanspp,
    TruncatedSpikeData,
    _add_counts_,
    _huber_twicerho_and_weight,
    _neighb_relative_index,
    _pick_search_size,
    _pinned_copy,
    _scores_from_sparse_log_liks,
    _sparse_candidate_batches,
    _whiten_and_noise_score,
    _whiten_and_noise_score_batch,
    demix_base_impl,
    labels_from_scores_,
    noise_huber_quantile,
    tiny,
    train_val_split,
)

if TYPE_CHECKING:
    from ..transform.temporal_pca import BaseTemporalPCA

logger = get_logger(__name__)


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
    srgeom_max_row_pitch_um: float,
) -> np.ndarray:
    """Superres geom, but padded to keep all neighborhoods the same (so they can cache)."""
    geom = geom.astype(np.float64)
    registered_geom = registered_geom.astype(np.float64)
    # pad with extra pitch for irregular probes
    n_pitches_pad = int(np.ceil((kernel_truncation_radius_um + pitch / 2) / pitch)) + 1
    padded_rgeom = combine_shifted_geometries(
        registered_geom, pitch * np.arange(-n_pitches_pad, n_pitches_pad + 1)
    )
    srgeom = superres_registered_geometry(
        geom, padded_rgeom, max_row_pitch_um=srgeom_max_row_pitch_um
    )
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
        registered_srgeom_ixs: Tensor,
        drift_rgeom_ixs: Tensor,
        drift_rgeom_trunc_ixs: Tensor,
        srgeom_kernel: Tensor,
        srgeom_kernel_logdet: Tensor,
    ):
        super().__init__()
        self.kernel_length_scale_um = kernel_length_scale_um
        self.kernel_phase_bins = kernel_phase_bins
        assert phase_bin_edges.shape == (kernel_phase_bins + 1,)
        assert swkrigweights.ndim == 4
        assert swkrigweights.shape[1] == kernel_phase_bins + 1
        assert srgeom_trunc_neighbs.shape[1] == swkrigweights.shape[3]
        assert drift_rgeom_ixs.shape == (
            srgeom_trunc_neighbs.shape[0],
            swkrigweights.shape[2],
        )
        assert drift_rgeom_trunc_ixs.shape == drift_rgeom_ixs.shape
        assert srgeom_kernel.shape == (srgeom.shape[0] + 1, srgeom.shape[0] + 1)
        self.register_buffer("srgeom", srgeom)
        self.register_buffer("phase_bin_edges", phase_bin_edges)
        self.register_buffer("swkrigweights", swkrigweights)
        _dots = _phase_edge_and_cross_dots(swkrigweights.mT, swkrigweights.mT)
        self.register_buffer("deterp_prec", torch.cat(_dots, dim=1).flatten(2))
        self.register_buffer("srgeom_trunc_neighbs", srgeom_trunc_neighbs)
        self.register_buffer("registered_srgeom_ixs", registered_srgeom_ixs)
        self.register_buffer("drift_rgeom_ixs", drift_rgeom_ixs)
        self.register_buffer("drift_rgeom_trunc_ixs", drift_rgeom_trunc_ixs)
        self.register_buffer("srgeom_kernel", srgeom_kernel)
        self.register_buffer("srgeom_kernel_logdet", srgeom_kernel_logdet)

    @classmethod
    def from_geometry(
        cls,
        *,
        geom: np.ndarray,
        registered_geom: np.ndarray,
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

        # indexing helpers to find the registered channels and their truncation sets
        # across drift levels (pitch shifted). per drift neighborhood, find geom->rgeom
        # mapping and geom chans pos in truncation set.
        n_reg = len(registered_geom)
        dist, registered_srgeom_ixs = KDTree(srgeom).query(registered_geom)
        assert dist.max() <= 1e-6
        registered_srgeom_ixs = torch.from_numpy(registered_srgeom_ixs)
        drift_probe_chans = torch.from_numpy(probe_neighb_chans)[
            drift_neighbs.b.probe_neighb_ids.cpu()
        ]
        valid = drift_probe_chans < n_chans
        shifted_pos = torch.as_tensor(geom, dtype=torch.float64)[
            drift_probe_chans.clamp(max=n_chans - 1)
        ]
        shifted_pos[:, :, 1] += pitch * drift_neighbs.b.n_pitches_shift.cpu()[:, None]
        dist, reg_ixs = KDTree(registered_geom).query(shifted_pos.numpy())
        valid.logical_and_(torch.from_numpy(dist <= 1e-6))
        drift_rgeom_ixs = torch.where(valid, torch.from_numpy(reg_ixs), n_reg)
        del dist, reg_ixs, shifted_pos
        rsixs_ = F.pad(registered_srgeom_ixs, (0, 1), value=-1)[drift_rgeom_ixs]
        in_trunc = srgeom_trunc_neighbs[:, None, :] == rsixs_[:, :, None]
        drift_rgeom_trunc_ixs = torch.where(
            in_trunc.any(dim=2),
            in_trunc.int().argmax(dim=2),
            max_n_srgeom_trunc_neighbs,
        )
        del in_trunc

        d_srg = torch.cdist(
            srgeom_pos, srgeom_pos, compute_mode="donot_use_mm_for_euclid_dist"
        )
        srgeom_kernel = matern_nu1(d_srg, kernel_length_scale_um)
        srgeom_kernel_logdet = (
            torch.linalg.cholesky(srgeom_kernel).diagonal().log_().sum().mul_(2.0)
        )

        neighb_kernel = cls(
            srgeom=srgeom_pos,
            kernel_length_scale_um=kernel_length_scale_um,
            kernel_phase_bins=kernel_phase_bins,
            phase_bin_edges=phase_bin_edges.to(torch.float32),
            swkrigweights=swkrigweights,
            srgeom_trunc_neighbs=srgeom_trunc_neighbs,
            registered_srgeom_ixs=registered_srgeom_ixs,
            drift_rgeom_ixs=drift_rgeom_ixs,
            drift_rgeom_trunc_ixs=drift_rgeom_trunc_ixs,
            srgeom_kernel=F.pad(srgeom_kernel, (0, 1, 0, 1)),
            srgeom_kernel_logdet=srgeom_kernel_logdet,
        )
        return neighb_kernel

    @classmethod
    def from_refinement_cfg(
        cls,
        *,
        motion: MotionInfo,
        refinement_cfg: RefinementConfig,
        probe_neighbs: SpikeNeighborhoods,
        probe_neighb_cov: NeighborhoodCovariance,
        drift_neighbs: DriftNeighborhoods,
    ) -> Self:
        srgeom = padded_srgeom(
            motion.geom,
            motion.rgeom,
            motion.pitch,
            refinement_cfg.forward_kernel_truncation_radius_um,
            refinement_cfg.forward_srgeom_max_row_pitch_um,
        )
        return cls.from_geometry(
            geom=motion.geom,
            registered_geom=motion.rgeom,
            srgeom=srgeom,
            pitch=motion.pitch,
            probe_neighbs=probe_neighbs,
            probe_neighb_cov=probe_neighb_cov,
            drift_neighbs=drift_neighbs,
            kernel_length_scale_um=refinement_cfg.forward_kernel_length_scale_um,
            kernel_truncation_radius_um=refinement_cfg.forward_kernel_truncation_radius_um,
            kernel_phase_bins=refinement_cfg.forward_kernel_phase_bins,
        )

    def drift_phase_bins(self, drift_phases: Tensor) -> tuple[Tensor, Tensor]:
        edges = self.b.phase_bin_edges
        phase_bin = torch.bucketize(drift_phases, edges[1:-1], right=True)
        phase_bin_offset = (drift_phases - edges[phase_bin]) * self.kernel_phase_bins
        return phase_bin, phase_bin_offset


MStepSolver = Literal["joint", "ecm"]


@databag
class ForwardMixtureParams:
    mean_prior_std: float
    basis_prior_std: float
    mstep_solver: MStepSolver
    ecm_sweeps: int

    @classmethod
    def from_refinement_cfg(cls, refinement_cfg: RefinementConfig) -> Self:
        return cls(
            mean_prior_std=refinement_cfg.forward_mean_prior_std,
            basis_prior_std=refinement_cfg.forward_basis_prior_std,
            mstep_solver=refinement_cfg.forward_mstep_solver,
            ecm_sweeps=refinement_cfg.forward_ecm_sweeps,
        )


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
        trunc_hats: Tensor,
        mean_phase_edge_dots: Tensor,
        mean_phase_cross_dots: Tensor,
        basis_mean_phase_edge_dots: Tensor | None,
        basis_mean_phase_cross_dots: Tensor | None,
        basis_phase_edge_dots: Tensor | None,
        basis_phase_cross_dots: Tensor | None,
    ):
        super().__init__()
        self.signal_rank = signal_rank
        self.n_lut = n_lut
        self.register_buffer("trunc_hats", trunc_hats, persistent=False)
        self.register_buffer(
            "mean_phase_edge_dots", mean_phase_edge_dots, persistent=False
        )
        self.register_buffer(
            "mean_phase_cross_dots", mean_phase_cross_dots, persistent=False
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
        _, n_phase_edges, _, max_trunc = neighb_kernel.b.swkrigweights.shape
        self = cls._new_empty(
            unit_drift_lut.b.unit_ids.shape[0],
            signal_rank,
            n_phase_edges=n_phase_edges,
            dim_trunc=(means.shape[1] // n_srgeom) * max_trunc,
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
        unit_ids: Tensor | None = None,
    ):
        self._resize_(unit_drift_lut.b.unit_ids.shape[0])
        if unit_ids is None:
            batch_starts = range(0, self.n_lut, batch_size)
        else:
            (lut_ixs,) = torch.isin(unit_drift_lut.b.unit_ids, unit_ids).nonzero(
                as_tuple=True
            )
            batch_starts = (lut_ixs // batch_size).unique().mul_(batch_size).tolist()
        for i0 in batch_starts:
            i1 = min(self.n_lut, i0 + batch_size)
            whitened_probe_means = _update_forward_lut_mean_batch(
                self, i0, i1, means, unit_drift_lut, neighb_kernel, drift_neighbs
            )
            if self.signal_rank == 0:
                continue
            assert bases is not None
            _update_forward_lut_ppca_batch(
                self,
                i0,
                i1,
                bases,
                whitened_probe_means,
                unit_drift_lut,
                neighb_kernel,
                drift_neighbs,
            )

    @classmethod
    def _new_empty(
        cls,
        n_lut: int,
        signal_rank: int,
        n_phase_edges: int,
        dim_trunc: int,
        device: torch.device,
        puff=1.0,
    ) -> Self:
        n0 = n_lut if puff == 1.0 else int(puff * n_lut)
        E = n_phase_edges
        M = signal_rank
        if signal_rank:
            bm_edge = torch.zeros((n0, E, M), device=device)
            bm_cross = torch.zeros((n0, E - 1, M), device=device)
            b_edge = torch.zeros((n0, E, M, M), device=device)
            b_cross = torch.zeros((n0, E - 1, M, M), device=device)
        else:
            bm_edge = bm_cross = b_edge = b_cross = None
        self = cls(
            signal_rank=signal_rank,
            n_lut=n0,
            trunc_hats=torch.zeros((n0, M + 1, dim_trunc), device=device),
            mean_phase_edge_dots=torch.zeros((n0, E), device=device),
            mean_phase_cross_dots=torch.zeros((n0, E - 1), device=device),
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
        names = ["trunc_hats", "mean_phase_edge_dots", "mean_phase_cross_dots"]
        if self.signal_rank:
            names += [
                "basis_mean_phase_edge_dots",
                "basis_mean_phase_cross_dots",
                "basis_phase_edge_dots",
                "basis_phase_cross_dots",
            ]
        for name in names:
            buf = getattr(self.b, name)
            buf.resize_(n_lut_new, *buf.shape[1:])

    def check(self):
        for name, buf in self.named_buffers():
            if not buf.isfinite().all():
                raise BadNumbersError(f"ForwardLUTParams blew up: {name}")


def _update_forward_lut_mean_batch(
    lut_params: ForwardLUTParams,
    i0: int,
    i1: int,
    means: Tensor,
    unit_drift_lut: NeighborhoodLUT,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
) -> Tensor:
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
    lut_params.b.trunc_hats[i0:i1, -1] = means_trunc.view(n, -1)
    edge_dots, cross_dots = _phase_edge_and_cross_dots(wpm[:, :, None], wpm[:, :, None])
    lut_params.b.mean_phase_edge_dots[i0:i1] = edge_dots[..., 0, 0]
    lut_params.b.mean_phase_cross_dots[i0:i1] = cross_dots[..., 0, 0]
    return wpm


def _update_forward_lut_ppca_batch(
    lut_params: ForwardLUTParams,
    i0: int,
    i1: int,
    bases: Tensor,
    whitened_probe_means: Tensor,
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
    lut_params.b.trunc_hats[i0:i1, :M] = bases_trunc.view(n, M, -1)

    edge_dots, cross_dots = _phase_edge_and_cross_dots(
        wpb, whitened_probe_means[:, :, None]
    )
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
        footprint_mask: Tensor,
        unit_srgeom_footprint: Tensor,
        trunc_footprint_ixs: Tensor,
        kernel_chol: Tensor,
        kernel_inv: Tensor,
    ):
        super().__init__()
        n_units, max_footprint = unit_srgeom_footprint.shape
        assert footprint_mask.shape[0] == n_units
        assert kernel_chol.shape == (n_units, max_footprint, max_footprint)
        assert kernel_inv.shape == kernel_chol.shape
        self.register_buffer("footprint_mask", footprint_mask)
        self.register_buffer("unit_srgeom_footprint", unit_srgeom_footprint)
        self.register_buffer("trunc_footprint_ixs", trunc_footprint_ixs)
        self.register_buffer("kernel_chol", kernel_chol)
        self.register_buffer("kernel_inv", kernel_inv)

    @classmethod
    def from_lut(
        cls,
        unit_drift_lut: NeighborhoodLUT,
        neighb_kernel: NeighborhoodMaternKernel,
        n_units: int,
        previous: Self | None = None,
    ) -> tuple[Self, Tensor]:
        srgeom = neighb_kernel.b.srgeom
        n_srgeom = srgeom.shape[0]
        device = srgeom.device
        unit_ids = unit_drift_lut.b.unit_ids
        trunc = neighb_kernel.b.srgeom_trunc_neighbs[unit_drift_lut.b.neighb_ids]

        footprint_mask = torch.zeros(
            (n_units, n_srgeom + 1), dtype=torch.bool, device=device
        )
        footprint_mask[unit_ids[:, None], trunc] = True
        footprint_mask[:, n_srgeom] = False
        max_footprint = int(footprint_mask.sum(dim=1).max())
        footprint = torch.where(
            footprint_mask[:, :n_srgeom],
            torch.arange(n_srgeom, device=device),
            n_srgeom,
        )
        footprint = footprint.sort(dim=1).values[:, :max_footprint]

        positions = torch.where(
            footprint_mask, footprint_mask.cumsum(dim=1) - 1, max_footprint
        )
        trunc_footprint_ixs = positions[unit_ids[:, None], trunc]
        del positions

        if previous is None:
            changed = torch.ones(n_units, dtype=torch.bool, device=device)
            kernel_chol = torch.linalg.cholesky(
                _footprint_kernel(neighb_kernel, footprint)
            )
            kernel_inv = torch.cholesky_inverse(kernel_chol)
        else:
            assert previous.b.footprint_mask.shape == footprint_mask.shape
            changed = (footprint_mask != previous.b.footprint_mask).any(dim=1)
            shared_footprint = min(max_footprint, previous.b.kernel_chol.shape[1])
            kernel_chol = torch.eye(
                max_footprint, dtype=previous.b.kernel_chol.dtype, device=device
            ).repeat(n_units, 1, 1)
            kernel_inv = kernel_chol.clone()
            kernel_chol[:, :shared_footprint, :shared_footprint] = (
                previous.b.kernel_chol[:, :shared_footprint, :shared_footprint]
            )
            kernel_inv[:, :shared_footprint, :shared_footprint] = previous.b.kernel_inv[
                :, :shared_footprint, :shared_footprint
            ]
            (changed_ixs,) = changed.nonzero(as_tuple=True)
            changed_chol = torch.linalg.cholesky(
                _footprint_kernel(neighb_kernel, footprint[changed_ixs])
            )
            kernel_chol[changed_ixs] = changed_chol
            kernel_inv[changed_ixs] = torch.cholesky_inverse(changed_chol)
        footprints = cls(
            footprint_mask=footprint_mask,
            unit_srgeom_footprint=footprint,
            trunc_footprint_ixs=trunc_footprint_ixs,
            kernel_chol=kernel_chol,
            kernel_inv=kernel_inv,
        )
        return footprints, changed

    def remap(self, old_unit_ids: Tensor) -> Self:
        old_unit_ids = old_unit_ids.to(self.b.footprint_mask.device)
        blank = old_unit_ids < 0
        old_unit_ids = old_unit_ids.clamp(min=0)
        n_srgeom = self.b.footprint_mask.shape[1] - 1
        footprint_mask = self.b.footprint_mask[old_unit_ids]
        footprint_mask[blank] = False
        footprint = self.b.unit_srgeom_footprint[old_unit_ids]
        footprint[blank] = n_srgeom
        eye = torch.eye(
            footprint.shape[1], dtype=self.b.kernel_chol.dtype, device=footprint.device
        )
        kernel_chol = self.b.kernel_chol[old_unit_ids]
        kernel_chol[blank] = eye
        kernel_inv = self.b.kernel_inv[old_unit_ids]
        kernel_inv[blank] = eye
        return self.__class__(
            footprint_mask=footprint_mask,
            unit_srgeom_footprint=footprint,
            trunc_footprint_ixs=self.b.trunc_footprint_ixs,
            kernel_chol=kernel_chol,
            kernel_inv=kernel_inv,
        )

    def set_unit_footprint_(
        self,
        unit_ids: Tensor,
        footprint_masks: Tensor,
        neighb_kernel: NeighborhoodMaternKernel,
    ):
        footprint_mask = self.b.footprint_mask
        assert footprint_masks.shape[1] == footprint_mask.shape[1]
        footprint_mask[unit_ids.to(footprint_mask.device)] = footprint_masks
        n_srgeom = footprint_mask.shape[1] - 1
        max_footprint = int(footprint_mask.sum(dim=1).max())
        footprint = torch.where(
            footprint_mask[:, :n_srgeom],
            torch.arange(n_srgeom, device=footprint_mask.device),
            n_srgeom,
        )
        footprint = footprint.sort(dim=1).values[:, :max_footprint]
        self.set_buffer("unit_srgeom_footprint", footprint)
        kernel_chol = torch.linalg.cholesky(_footprint_kernel(neighb_kernel, footprint))
        self.set_buffer("kernel_chol", kernel_chol)
        self.set_buffer("kernel_inv", torch.cholesky_inverse(kernel_chol))


def _footprint_kernel(
    neighb_kernel: NeighborhoodMaternKernel, footprint: Tensor
) -> Tensor:
    kernel = neighb_kernel.b.srgeom_kernel[footprint[:, :, None], footprint[:, None, :]]
    padding = footprint == neighb_kernel.b.srgeom.shape[0]
    kernel.diagonal(dim1=-2, dim2=-1).add_(padding.to(kernel.dtype))
    return kernel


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
    old_footprint: Tensor,
    old_footprint_mask: Tensor,
    new_footprint: Tensor,
    neighb_kernel: NeighborhoodMaternKernel,
    batch_size: int = 64,
):
    """Fill newly added srgeom chans by kriging imputation cond mean: K_new,old K_old,old^inv z"""
    n_units = means.shape[0]
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    feat_rank = means.shape[1] // n_srgeom
    means = means.view(n_units, feat_rank, n_srgeom)
    if bases is not None:
        bases = bases.view(n_units, bases.shape[1] * feat_rank, n_srgeom)
    for u0 in range(0, n_units, batch_size):
        u1 = min(n_units, u0 + batch_size)
        old = old_footprint[u0:u1]
        old = old[:, : int((old < n_srgeom).sum(dim=1).max())]
        new = new_footprint[u0:u1]
        new_ixs = torch.where(
            old_footprint_mask[u0:u1].take_along_dim(new, dim=1), n_srgeom, new
        )
        cross_kernel = neighb_kernel.b.srgeom_kernel[old[:, :, None], new[:, None, :]]
        chol = torch.linalg.cholesky(_footprint_kernel(neighb_kernel, old))
        krigweights = torch.cholesky_solve(cross_kernel, chol)
        del cross_kernel, chol

        values = _gather_footprint_values(means[u0:u1], old).double() @ krigweights
        _scatter_footprint_values_(means[u0:u1], values.to(means.dtype), new_ixs)
        if bases is None:
            continue
        values = _gather_footprint_values(bases[u0:u1], old).double() @ krigweights
        _scatter_footprint_values_(bases[u0:u1], values.to(bases.dtype), new_ixs)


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
    ) -> Self:
        hat_dim = signal_rank + 1
        if skip_noise:
            noise_N = None
        else:
            noise_N = torch.zeros((), device=device, dtype=torch.double)
        return cls(
            noise_N=noise_N,
            resp_N=torch.zeros((n_units,), device=device, dtype=torch.double),
            N=torch.zeros((n_units,), device=device, dtype=torch.double),
            Nlut=torch.zeros((n_lut,), device=device, dtype=torch.double),
            R=torch.zeros(
                (n_units, n_srgeom + 1, hat_dim, feature_rank), device=device
            ),
            Ulut_lerp_edge=torch.zeros(
                (n_lut, n_phase_edges, hat_dim, hat_dim),
                device=device,
                dtype=torch.double,
            ),
            Ulut_lerp_cross=torch.zeros(
                (n_lut, n_phase_edges - 1, hat_dim, hat_dim),
                device=device,
                dtype=torch.double,
            ),
        )

    def sums_to_means_(self, eps: Tensor):
        self.R = self.R[:, :-1].div_(self.N.clamp(min=eps)[:, None, None, None])
        Nlut = self.Nlut.clamp(min=eps)[:, None, None, None]
        self.Ulut_lerp_edge = self.Ulut_lerp_edge.div_(Nlut).float()
        self.Ulut_lerp_cross = self.Ulut_lerp_cross.div_(Nlut).float()


class ForwardMixtureModel(BaseMixtureModel):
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

        self.lut_params: ForwardLUTParams | None = None
        self.footprints: UnitFootprints | None = None
        self.lut = self.unit_drift_lut = NeighborhoodLUT(
            unit_ids=torch.arange(0),
            neighb_ids=torch.arange(0),
            lut=torch.arange(0)[None],
        )

    def change_rank(
        self,
        new_signal_rank: int,
        train_data: TruncatedSpikeData,
        train_scores: Scores,
        basis_batch_size: int = 128,
    ):
        assert self.noise is not None
        assert self.signal_rank == 0
        assert self.footprints is not None
        assert self.lut_params is not None
        assert train_scores.responsibilities is not None
        if new_signal_rank == 0:
            return
        foot_dim = self.footprints.b.unit_srgeom_footprint.shape[1]
        footprint_bases = self.b.means.new_zeros(
            (self.n_units, new_signal_rank, self.noise.rank, foot_dim)
        )
        labels = labels_from_scores_(train_scores)
        units = labels.unique()
        for batch_unit_ids in units[units >= 0].split(basis_batch_size):
            grams, precs, wsums = [], [], []
            for k in batch_unit_ids.tolist():
                kdata = train_data.dense_slice_by_unit(k, gen=self.rg, labels=labels)
                assert kdata is not None
                assert kdata.drift_neighb_ids is not None
                assert kdata.drift_phases is not None
                assert (train_scores.candidates[kdata.indices, 0] == k).all()
                weights = train_scores.responsibilities[kdata.indices, 0]
                gram, prec = self._unit_basis_moments(
                    unit_id=k,
                    whitenedx=kdata.whitenedx,
                    drift_neighb_ids=kdata.drift_neighb_ids,
                    drift_phases=kdata.drift_phases,
                    weights=weights,
                )
                grams.append(gram)
                precs.append(prec)
                wsums.append(weights.sum())
            footprint_bases[batch_unit_ids] = self._initialize_footprint_bases(
                unit_ids=batch_unit_ids,
                grams=torch.stack(grams),
                precs=torch.stack(precs),
                wsums=torch.stack(wsums),
                rank=new_signal_rank,
            )
        self._set_footprint_bases_(footprint_bases)

    def _unit_basis_moments(
        self,
        *,
        unit_id: int,
        whitenedx: Tensor,
        drift_neighb_ids: Tensor,
        drift_phases: Tensor,
        weights: Tensor,
    ) -> tuple[Tensor, Tensor]:
        assert self.footprints is not None
        assert self.lut_params is not None
        return _unit_basis_moments(
            whitenedx=whitenedx,
            drift_neighb_ids=drift_neighb_ids,
            drift_phases=drift_phases,
            weights=weights,
            unit_id=unit_id,
            unit_drift_lut=self.unit_drift_lut,
            lut_params=self.lut_params,
            footprints=self.footprints,
            neighb_kernel=self.neighb_kernel,
            drift_neighbs=self.drift_neighbs,
        )

    def _initialize_footprint_bases(
        self,
        *,
        unit_ids: Tensor,
        grams: Tensor,
        precs: Tensor,
        wsums: Tensor,
        rank: int,
    ) -> Tensor:
        assert self.footprints is not None
        return _initialize_forward_bases(
            grams=grams,
            precs=precs,
            wsums=wsums,
            footprint_kernel_invs=self.footprints.b.kernel_inv[unit_ids],
            basis_prior_std=self.fp.basis_prior_std,
            rank=rank,
            gen=torch.Generator(device=grams.device).manual_seed(0),
        )

    def _set_footprint_bases_(self, footprint_bases: Tensor):
        assert self.footprints is not None
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        footprint = self.footprints.b.unit_srgeom_footprint
        signal_rank = footprint_bases.shape[1]
        self.del_none_buffer("bases")
        self.register_buffer(
            "bases",
            self.b.means.new_zeros((self.n_units, signal_rank, self.b.means.shape[1])),
        )
        self.signal_rank = signal_rank
        _scatter_footprint_values_(
            self.b.bases.view(self.n_units, -1, n_srgeom),
            footprint_bases.view(self.n_units, -1, footprint.shape[1]),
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

        stats = self._empty_stats(skip_noise=True)
        for batch in data.batches():
            batch_labels = batch.candidates[:, :1]
            label_resp = (batch_labels >= 0).to(batch.whitenedx.dtype)
            label_scores = Scores(
                log_liks=torch.zeros_like(label_resp),
                responsibilities=label_resp,
                candidates=batch_labels,
                duties=None,
            )
            self.estep_stats_batch_(stats, batch, label_scores)
        self.m_step(stats, skip_proportions=True)
        self.update_lut(label_lut)
        return self

    @property
    def centroids(self) -> Tensor:
        """Means, read at registered chan positions and zeroed outside the footprint

        TODO: handle low-sample chans here or in unit_distances(). They will make distances weird.
        these weights are all or nothing.
        """
        assert self.footprints is not None
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        reg_ixs = self.neighb_kernel.b.registered_srgeom_ixs
        footprint_mask = self.footprints.b.footprint_mask[:, None, reg_ixs]
        means = self.b.means.view(self.n_units, -1, n_srgeom)[:, :, reg_ixs]
        return (means * footprint_mask).reshape(self.n_units, -1)

    def unit_channel_coverage(self) -> Tensor:
        n_reg = self.neighb_kernel.b.registered_srgeom_ixs.shape[0]
        chans = self.neighb_kernel.b.drift_rgeom_ixs[self.unit_drift_lut.b.neighb_ids]
        coverage = torch.zeros(
            (self.n_units, n_reg + 1), dtype=torch.bool, device=chans.device
        )
        coverage[self.unit_drift_lut.b.unit_ids[:, None], chans] = True
        return coverage[:, :n_reg]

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
        lut_mask = lut.b.lut < lut.b.unit_ids.shape[0]
        self.unit_drift_lut = NeighborhoodLUT.from_mask(
            lut_mask[:, self.drift_neighbs.b.stable_neighb_ids]
        )
        footprints, changed = UnitFootprints.from_lut(
            self.unit_drift_lut,
            self.neighb_kernel,
            self.n_units,
            previous=self.footprints,
        )
        if self.footprints is not None:
            (changed_ixs,) = changed.nonzero(as_tuple=True)
            means = self.b.means[changed_ixs]
            bases = self.b.bases[changed_ixs] if self.signal_rank else None
            _krige_new_footprint_channels_(
                means=means,
                bases=bases,
                old_footprint=self.footprints.b.unit_srgeom_footprint[changed_ixs],
                old_footprint_mask=self.footprints.b.footprint_mask[changed_ixs],
                new_footprint=footprints.b.unit_srgeom_footprint[changed_ixs],
                neighb_kernel=self.neighb_kernel,
            )
            self.b.means[changed_ixs] = means
            if self.signal_rank:
                self.b.bases[changed_ixs] = bases  # ty: ignore[invalid-assignment]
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

    def update_lut_params_(self, unit_ids: Tensor | None):
        assert self.lut_params is not None
        self.lut_params.update(
            self.b.means,
            self.b.bases,
            self.neighb_kernel,
            self.drift_neighbs,
            self.unit_drift_lut,
            unit_ids=unit_ids,
        )

    def _batch_deterpedx(self, batch: SpikeDataBatch) -> Tensor:
        if batch.deterpedx is None:
            assert batch.probe_neighb_ids is not None
            assert batch.drift_phases is not None
            phase_bin, phase_bin_offset = self.neighb_kernel.drift_phase_bins(
                batch.drift_phases
            )
            batch.deterpedx = _deterpolate(
                batch.whitenedx,
                probe_neighb_ids=batch.probe_neighb_ids,
                phase_bin=phase_bin,
                phase_bin_offset=phase_bin_offset,
                swkrigweights=self.neighb_kernel.b.swkrigweights,
            )
        return batch.deterpedx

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
        if self.p.robust_strategy == "huber":
            # noise unit needs to be huber for constants to be shared by probe neighb
            assert self.neighb_cov.huber_k is not None
            huber_k = self.neighb_cov.b.huber_k
        elif self.p.robust_strategy == "none":
            huber_k = None
        else:
            panic(self.p.robust_strategy)
        phase_bin, phase_bin_offset = self.neighb_kernel.drift_phase_bins(
            batch.drift_phases
        )
        return _score_forward_batch(
            candidates=batch.candidates,
            drift_neighb_ids=batch.drift_neighb_ids,
            neighb_groups=batch.neighb_groups,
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
            deterpedx=self._batch_deterpedx(batch),
            lik_const=self.neighb_cov.b.lik_const,
            huber_k=huber_k,
            fixed_responsibilities=fixed_responsibilities,
            skip_responsibility=skip_responsibility,
            robust_strategy=self.p.robust_strategy,
            scands=scands,
            static_size=batch.candidate_count,
            allow_blanks=allow_blanks,
            skip_noise=skip_noise,
            force_rank0=force_rank0,
        )

    def estep_stats_batch_(
        self,
        stats: ForwardSufficientStatistics,
        batch: SpikeDataBatch,
        scores: Scores,
        *,
        scands: SparseCandidates | None = None,
        allow_blanks: bool = False,
    ):
        assert self.lut_params is not None
        assert batch.drift_neighb_ids is not None
        assert scores.responsibilities is not None
        if scands is None:
            [scands] = _sparse_candidate_batches(
                scores.candidates,
                batch.drift_neighb_ids,
                self.unit_drift_lut,
                batch_size=scores.candidates.shape[0],
                batch_neighb_groups=[batch.neighb_groups],
                allow_blanks=allow_blanks,
            )
        if self.p.robust_strategy == "huber":
            mstep_weights = scores.duties
        elif self.p.robust_strategy == "none":
            mstep_weights = None
        else:
            panic(self.p.robust_strategy)
        _stat_pass_forward_batch_(
            stats,
            batch=batch,
            scores=scores,
            mstep_weights=mstep_weights,
            scands=scands,
            deterpedx=self._batch_deterpedx(batch),
            lut_params=self.lut_params,
            unit_drift_lut=self.unit_drift_lut,
            neighb_kernel=self.neighb_kernel,
        )

    def m_step(
        self,
        stats: ForwardSufficientStatistics,
        *,
        skip_proportions: bool = False,
        active_units: Tensor | None = None,
        solve_batch_size: int = 64,
    ):
        assert self.footprints is not None
        stats.sums_to_means_(self.eps)
        if not skip_proportions:
            assert stats.noise_N is not None
            self._update_log_proportions_(stats.resp_N, stats.noise_N)

        footprint_params = self._footprint_parameters()
        if active_units is None:
            active_units = torch.arange(self.n_units, device=footprint_params.device)
        failed = torch.zeros_like(active_units, dtype=torch.bool)
        for u0 in range(0, active_units.shape[0], solve_batch_size):
            unit_ids = active_units[u0 : u0 + solve_batch_size]
            L, R_footprint = _assemble_forward_L(
                stats=stats,
                unit_drift_lut=self.unit_drift_lut,
                footprints=self.footprints,
                neighb_kernel=self.neighb_kernel,
                drift_neighbs=self.drift_neighbs,
                mean_prior_std=self.fp.mean_prior_std,
                basis_prior_std=self.fp.basis_prior_std,
                unit_ids=unit_ids,
            )
            max_footprint = R_footprint.shape[2]
            if self.fp.mstep_solver == "joint":
                soln, batch_failed = _solve_forward_joint(L, R_footprint)
            elif self.fp.mstep_solver == "ecm":
                soln, batch_failed = _solve_forward_ecm(
                    L,
                    R_footprint,
                    footprint_params[unit_ids, :, :max_footprint],
                    self.fp.ecm_sweeps,
                )
            else:
                panic(self.fp.mstep_solver)
            footprint_params[unit_ids, :, :max_footprint] = soln
            failed[u0 : u0 + solve_batch_size] = batch_failed
            del L, R_footprint, soln, batch_failed
        if failed.any():
            raise BadNumbersError(f"{active_units[failed].tolist()}")
        self._set_footprint_parameters_(footprint_params)

    def _bad_numbers_error(
        self, elb: float | None, stats: ForwardSufficientStatistics | None = None
    ):
        msg = f"Forward mixture blew up (elbo: {elb}).\n"
        mean_f = self.b.means.isfinite().all(dim=1)
        if not mean_f.all():
            msg += f" - {mean_f.logical_not().sum()} bad means.\n"
        prop_f = self.b.log_proportions.isfinite()
        if not prop_f.all():
            msg += f" - {prop_f.logical_not().sum()} bad props.\n"
        if not self.b.noise_log_prop.isfinite():
            msg += f" - noise prop {self.b.noise_log_prop.item()}.\n"
        if self.signal_rank:
            basis_f = self.b.bases.isfinite().all(dim=(1, 2))
            if not basis_f.all():
                msg += f" - {basis_f.logical_not().sum()} bad bases.\n"
        raise BadNumbersError(msg)

    def fit_dense_blocks(
        self,
        *,
        data: ComponentBlockData,
        responsibilities: Tensor,
        total_log_proportions: Tensor,
        noise_log_prop: Tensor | float = -torch.inf,
        fix_responsibilities: bool | None = None,
        basis_batch_size: int = 128,
        bases: Tensor | None = None,
    ) -> ComponentBlockFitResult:
        assert self.noise is not None
        n_blocks, max_block_units = data.block_unit_ids.shape
        assert responsibilities.shape == (data.N, max_block_units)
        assert total_log_proportions.shape == (n_blocks,)
        assert bases is None or bases.shape[1] == self.signal_rank > 0
        if data.data.sample_weights is None:
            sample_weights = responsibilities.new_ones(data.N)
        else:
            sample_weights = data.data.sample_weights

        # add up weight for each unit in the block and keep those with pos weight
        unit_n = torch.zeros_like(data.block_unit_ids, dtype=responsibilities.dtype)
        unit_n.index_add_(0, data.block_ids, responsibilities * sample_weights[:, None])
        block_n = data.block_weights()
        valid_block_units = torch.logical_and(data.block_unit_ids >= 0, unit_n > 0)
        log_proportions = unit_n.div_(block_n[:, None]).log_()
        log_proportions = log_proportions.add_(total_log_proportions[:, None])[
            valid_block_units
        ]
        del unit_n, block_n
        if bases is not None:
            bases = bases[data.block_unit_ids[valid_block_units]]

        data, responsibilities = data.keep_units_by_resp(
            valid_block_units, responsibilities
        )
        kept_mask = (responsibilities > 0).any(dim=1)
        if not kept_mask.all():
            (kept_ixs,) = kept_mask.nonzero(as_tuple=True)
            responsibilities = responsibilities[kept_ixs]
            data = data.slice(kept_ixs)

        n_units = log_proportions.shape[0]
        n_srgeom = self.neighb_kernel.b.srgeom.shape[0]
        model = ForwardMixtureModel(
            log_proportions=log_proportions,
            means=log_proportions.new_zeros((n_units, self.noise.rank * n_srgeom)),
            bases=None,
            noise_log_prop=torch.as_tensor(
                noise_log_prop, device=log_proportions.device
            ),
            probe_neighb_cov=self.neighb_cov,
            noise=self.noise,
            neighb_kernel=self.neighb_kernel,
            drift_neighbs=self.drift_neighbs,
            p=self.p,
            fp=self.fp,
        )
        candidates = torch.where(
            responsibilities > 0, data.block_unit_ids[data.block_ids], -1
        )
        model.update_lut(
            NeighborhoodLUT.from_candidates_and_neighborhoods(
                candidates=candidates,
                neighborhoods=data.data.neighborhoods,
                neighborhood_ids=data.data.stable_neighb_ids,
                neighb_supset=data.data.neighb_supset,
                n_units=n_units,
            )
        )

        stats = model._empty_stats(skip_noise=True)
        for batch, scands in model._block_batches(data):
            bresp = responsibilities[batch.batch]
            scores = Scores(
                log_liks=bresp,
                responsibilities=bresp,
                candidates=batch.candidates,
                duties=None,
            )
            model.estep_stats_batch_(stats, batch, scores, scands=scands)
        model.m_step(stats, skip_proportions=True)
        model.update_lut(model.lut)
        del stats

        if bases is not None:
            assert model.footprints is not None
            footprint = model.footprints.b.unit_srgeom_footprint
            footprint_bases = _gather_footprint_values(
                bases.view(n_units, -1, n_srgeom), footprint
            )
            model._set_footprint_bases_(
                footprint_bases.view(n_units, self.signal_rank, self.noise.rank, -1)
            )
        elif self.signal_rank:
            assert model.footprints is not None
            footprint_bases = model.b.means.new_zeros(
                (
                    n_units,
                    self.signal_rank,
                    self.noise.rank,
                    model.footprints.b.unit_srgeom_footprint.shape[1],
                )
            )
            block_ixs, block_unit_ixs = (data.block_unit_ids >= 0).nonzero(
                as_tuple=True
            )
            unit_ids = data.block_unit_ids[block_ixs, block_unit_ixs]
            block_ixs = block_ixs.tolist()
            block_unit_ixs = block_unit_ixs.tolist()
            for i0 in range(0, len(block_ixs), basis_batch_size):
                i1 = i0 + basis_batch_size
                grams, precs, wsums = [], [], []
                for b, j, k in zip(
                    block_ixs[i0:i1],
                    block_unit_ixs[i0:i1],
                    unit_ids[i0:i1].tolist(),
                    strict=True,
                ):
                    in_block = data.block_slice(b)
                    resp_k = responsibilities[in_block, j]
                    (in_k,) = (resp_k > 0).nonzero(as_tuple=True)
                    spike_ixs = in_k + in_block.start
                    weights = resp_k[in_k]
                    gram, prec = model._unit_basis_moments(
                        unit_id=k,
                        whitenedx=data.data.whitenedx[spike_ixs],
                        drift_neighb_ids=data.data.drift_neighb_ids[spike_ixs],  # ty: ignore[not-subscriptable]
                        drift_phases=data.data.drift_phases[spike_ixs],  # ty: ignore[not-subscriptable]
                        weights=weights,
                    )
                    grams.append(gram)
                    precs.append(prec)
                    wsums.append(weights.sum())
                footprint_bases[unit_ids[i0:i1]] = model._initialize_footprint_bases(
                    unit_ids=unit_ids[i0:i1],
                    grams=torch.stack(grams),
                    precs=torch.stack(precs),
                    wsums=torch.stack(wsums),
                    rank=self.signal_rank,
                )
            model._set_footprint_bases_(footprint_bases)

        responsibilities, block_elbos = model.dense_em(
            data=data,
            responsibilities=responsibilities,
            fix_responsibilities=fix_responsibilities,
        )
        return ComponentBlockFitResult(
            model=model,
            data=data,
            responsibilities=responsibilities,
            valid=valid_block_units,
            kept_mask=kept_mask,
            block_elbos=block_elbos,
        )

    def _empty_stats(self, *, skip_noise: bool) -> ForwardSufficientStatistics:
        assert self.lut_params is not None
        return ForwardSufficientStatistics.zeros(
            n_units=self.n_units,
            n_lut=self.lut_params.n_lut,
            n_srgeom=self.neighb_kernel.b.srgeom.shape[0],
            feature_rank=self.neighb_cov.feat_rank,
            signal_rank=self.signal_rank,
            n_phase_edges=self.neighb_kernel.kernel_phase_bins + 1,
            device=self.b.means.device,
            skip_noise=skip_noise,
        )

    def unit_log_priors(self) -> Tensor:
        assert self.footprints is not None
        return _forward_unit_log_priors(
            footprint_params=self._footprint_parameters(),
            footprints=self.footprints,
            neighb_kernel=self.neighb_kernel,
            mean_prior_std=self.fp.mean_prior_std,
            basis_prior_std=self.fp.basis_prior_std,
        )

    def _block_batches(
        self, data: ComponentBlockData
    ) -> list[tuple[SpikeDataBatch, SparseCandidates]]:
        assert data.data.drift_neighb_ids is not None
        return data.to_batches(
            self.lut,
            sparse_lut=self.unit_drift_lut,
            sparse_neighb_ids=data.data.drift_neighb_ids,
        )

    def split_features(self, data: DenseSpikeData) -> tuple[Tensor, Tensor]:
        """KRR features on covered reg chans, with mean filling. Like one spike M step."""
        assert data.drift_neighb_ids is not None
        assert data.drift_phases is not None
        features = krr_features(
            whitenedx=data.whitenedx,
            drift_neighb_ids=data.drift_neighb_ids,
            drift_phases=data.drift_phases,
            neighb_kernel=self.neighb_kernel,
            drift_neighbs=self.drift_neighbs,
            probe_neighb_cov=self.neighb_cov,
            prior_std=self.fp.mean_prior_std,
        )
        n, feat_rank, _ = features.shape
        n_reg = self.neighb_kernel.b.registered_srgeom_ixs.shape[0]
        chans = self.neighb_kernel.b.drift_rgeom_ixs[data.drift_neighb_ids]
        channels = data.covered_channels(self.p.min_channel_count)
        x = features.new_zeros((n, feat_rank, n_reg + 1))
        x.scatter_(2, chans[:, None, :].expand_as(features), features)
        observed = torch.zeros((n, n_reg + 1), dtype=torch.bool, device=x.device)
        observed[torch.arange(n, device=x.device)[:, None], chans] = True
        x = x[:, :, channels]
        observed = observed[:, channels]
        mean = (x * observed[:, None]).sum(dim=0) / observed.sum(dim=0).clamp(min=1)
        x = torch.where(observed[:, None], x, mean)
        return x.view(n, -1), channels

    def _unit_params(self, unit_ids: Tensor) -> tuple[Tensor, Tensor | None, Tensor]:
        assert self.footprints is not None
        bases = self.b.bases[unit_ids] if self.signal_rank else None
        footprint_masks = self.footprints.b.footprint_mask[unit_ids]
        return self.b.means[unit_ids], bases, footprint_masks

    def _remap_unit_footprints_(self, old_unit_ids: Tensor):
        assert self.footprints is not None
        self.footprints = self.footprints.remap(old_unit_ids)

    def _set_unit_footprint_(self, unit_ids: Tensor, footprint_masks: Tensor):
        assert self.footprints is not None
        self.footprints.set_unit_footprint_(
            unit_ids, footprint_masks, self.neighb_kernel
        )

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

    def extend_to_neighborhoods_(
        self,
        *,
        shift_neighbs: "ShiftNeighborhoods",
        lut: NeighborhoodLUT,
        motion: MotionInfo,
        refinement_cfg: RefinementConfig,
    ):
        assert self.noise is not None
        device = self.b.means.device
        probe_neighb_cov, neighb_kernel = shift_neighbs.probe_cov_and_kernel(
            noise=self.noise,
            motion=motion,
            refinement_cfg=refinement_cfg,
            device=device,
        )
        assert torch.equal(neighb_kernel.b.srgeom, self.neighb_kernel.b.srgeom)
        self.neighb_cov = probe_neighb_cov
        self.neighb_kernel = neighb_kernel
        self.drift_neighbs = shift_neighbs.drift_neighbs.to(device)
        self.lut_params = None
        self.update_lut(lut, puff=0.0)

    @classmethod
    def from_state_dict(
        cls,
        *,
        state_dict: dict[str, Tensor],
        motion: MotionInfo,
        channel_index: np.ndarray,
        refinement_cfg: RefinementConfig,
    ) -> tuple[Self, "ShiftNeighborhoods"]:
        device = state_dict["means"].device
        shift_neighbs = ShiftNeighborhoods.from_channel_index(
            motion=motion, channel_index=channel_index, device=device
        )
        noise = KroneckerNoise(
            temporal_cov=state_dict["noise.temporal_cov"],
            spatial_cov=state_dict["noise.spatial_cov"],
            zero_radius=refinement_cfg.cov_radius,
        )
        probe_neighb_cov, neighb_kernel = shift_neighbs.probe_cov_and_kernel(
            noise=noise, motion=motion, refinement_cfg=refinement_cfg, device=device
        )
        model = cls(
            log_proportions=state_dict["log_proportions"],
            means=state_dict["means"],
            bases=state_dict.get("bases"),
            noise_log_prop=state_dict["noise_log_prop"],
            probe_neighb_cov=probe_neighb_cov,
            noise=noise,
            neighb_kernel=neighb_kernel,
            drift_neighbs=shift_neighbs.drift_neighbs,
            p=replace(TMMParams.from_refinement_cfg(refinement_cfg), whiten_dist=False),
            fp=ForwardMixtureParams.from_refinement_cfg(refinement_cfg),
        )
        lut = NeighborhoodLUT(
            **{
                k.removeprefix("lut."): v
                for k, v in state_dict.items()
                if k.startswith("lut.")
            }
        )
        model.update_lut(lut, puff=0.0)
        return model, shift_neighbs


def _score_forward_batch(
    *,
    candidates: Tensor,
    drift_neighb_ids: Tensor,
    neighb_groups: NeighborhoodGroups,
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
    deterpedx: Tensor,
    lik_const: Tensor,
    huber_k: Tensor | None,
    robust_strategy: RobustnessStrategy,
    scands: SparseCandidates | None = None,
    static_size: int | None = None,
    fixed_responsibilities: Tensor | None = None,
    skip_responsibility: bool = False,
    skip_noise: bool = False,
    allow_blanks: bool = False,
    force_rank0: bool = False,
):
    n = candidates.shape[0]
    assert whitenedx.shape[0] == n
    assert noise_logliks.shape == (n,)

    if scands is None:
        scands = SparseCandidates.from_candidates_and_neighborhood_ids(
            candidates,
            drift_neighb_ids,
            unit_drift_lut,
            neighb_groups=neighb_groups,
            static_size=static_size,
            allow_blanks=allow_blanks,
        )

    # data terms are products of deterpedx and trunc_hats by lut group
    neighb_group_lut_ixs = scands.neighb_group_lut_ixs.clamp(max=lut_params.n_lut - 1)
    neighb_group_hats = lut_params.b.trunc_hats[neighb_group_lut_ixs]
    if force_rank0:
        neighb_group_hats = neighb_group_hats[:, :, -1:]
    data_terms = neighb_groups.data_terms(deterpedx, neighb_group_hats)[
        scands.spike_ixs, scands.group_lut_positions
    ]
    del neighb_group_hats
    whitenedx_normsq = whitenedx.square().sum(dim=1)

    probe_ixs = probe_neighb_ids[scands.spike_ixs]
    if lut_params.signal_rank and not force_rank0:
        sparse_lls, sparse_weights = _calc_loglik_forward_ppca(
            basis_data_terms=data_terms[:, :-1],
            mean_data_terms=data_terms[:, -1],
            whitenedx_normsq=whitenedx_normsq,
            log_proportions=log_proportions,
            spike_ixs=scands.spike_ixs,
            lut_ixs=scands.lut_ixs,
            unit_ixs=scands.unit_ixs,
            probe_ixs=probe_ixs,
            phase_bin=phase_bin,
            phase_bin_offset=phase_bin_offset,
            lik_const=lik_const,
            mean_phase_edge_dots=lut_params.b.mean_phase_edge_dots,
            mean_phase_cross_dots=lut_params.b.mean_phase_cross_dots,
            basis_mean_phase_edge_dots=lut_params.b.basis_mean_phase_edge_dots,
            basis_mean_phase_cross_dots=lut_params.b.basis_mean_phase_cross_dots,
            basis_phase_edge_dots=lut_params.b.basis_phase_edge_dots,
            basis_phase_cross_dots=lut_params.b.basis_phase_cross_dots,
            huber_k=huber_k,
        )
    else:
        sparse_lls, sparse_weights = _calc_loglik_forward_rank0(
            mean_data_terms=data_terms[:, -1],
            whitenedx_normsq=whitenedx_normsq,
            log_proportions=log_proportions,
            spike_ixs=scands.spike_ixs,
            lut_ixs=scands.lut_ixs,
            unit_ixs=scands.unit_ixs,
            probe_ixs=probe_ixs,
            phase_bin=phase_bin,
            phase_bin_offset=phase_bin_offset,
            lik_const=lik_const,
            mean_phase_edge_dots=lut_params.b.mean_phase_edge_dots,
            mean_phase_cross_dots=lut_params.b.mean_phase_cross_dots,
            huber_k=huber_k,
        )
    del probe_ixs, data_terms

    return _scores_from_sparse_log_liks(
        sparse_lls=sparse_lls,
        sparse_weights=sparse_weights,
        scands=scands,
        candidates=candidates,
        noise_logliks=noise_logliks,
        noise_log_prop=noise_log_prop,
        n_candidates=n_candidates,
        robust_strategy=robust_strategy,
        fixed_responsibilities=fixed_responsibilities,
        skip_responsibility=skip_responsibility,
        skip_noise=skip_noise,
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


def _deterpolate(
    whitenedx: Tensor,
    *,
    probe_neighb_ids: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    swkrigweights: Tensor,
) -> Tensor:
    lerp_swkrigweights = _lerp_phase(
        swkrigweights, probe_neighb_ids, phase_bin, phase_bin_offset[:, None, None]
    )
    n, max_probe_nc, _ = lerp_swkrigweights.shape
    deterpedx = whitenedx.view(n, -1, max_probe_nc).bmm(lerp_swkrigweights)
    return deterpedx.view(n, -1)


@torch_compiler(fullgraph=False)
def _forward_woodbury_terms(
    *,
    basis_data_terms: Tensor,
    lut_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    basis_mean_phase_edge_dots: Tensor,
    basis_mean_phase_cross_dots: Tensor,
    basis_phase_edge_dots: Tensor,
    basis_phase_cross_dots: Tensor,
) -> tuple[Tensor, Tensor]:
    """Handle lerping needed to get each spike/unit's capacitance Cholesky and whitened resid-basis product."""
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

    basis_resid_dots = basis_data_terms - basis_mean_dots
    cap = basis_dots
    cap.diagonal(dim1=-2, dim2=-1).add_(1.0)
    cap_chol, _ = torch.linalg.cholesky_ex(cap)
    return basis_resid_dots, cap_chol


# After whitening, we want to compute the likelihood of x' ~ N(m, I + V'V), where
# the dimensions of m and V are (RD,) and (M, RD). m and V are interpolated
# across phase bin edges to the spike's continuous offset and whitened.
#
# Woodbury says
#     (x' - m)' (I + V'V)^-1 (x' - m)
#         = (x' - m)' [I - V' cap^-1 V] (x' - m),     cap = I_M + VV' = LL'
#         = |x' - m|^2 - |L^-1 V (x' - m)|^2
#
# below, basis_resid_dots computes V(x' - m) = Vx' - Vm:
#  - Vm can be read out from the phase edge and cross dots after phase-lerping.
#  - Vx' is basis_data_terms of _forward_woodbury_terms
#
# |x' - m|^2 is computed by |x'|^2 - 2 m'x' + |m|^2 using whitened_normxsq,
# mean_data_terms, lerp phase dots
#
# The log|cap|=log|I+V'V| term is computed from cholesky diag in the ppca model.
#
# lik_const handles the rest in whitened probe space:
#   lik_const[p] = log|C_t (x) C_s,p| + RD log(2pi)
# (up to Huber stuff.)


@torch_compiler(fullgraph=False)
def _calc_loglik_forward_rank0(
    *,
    mean_data_terms: Tensor,
    whitenedx_normsq: Tensor,
    log_proportions: Tensor,
    spike_ixs: Tensor,
    lut_ixs: Tensor,
    unit_ixs: Tensor,
    probe_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    lik_const: Tensor,
    mean_phase_edge_dots: Tensor,
    mean_phase_cross_dots: Tensor,
    huber_k: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    q = phase_bin[spike_ixs]
    t = phase_bin_offset[spike_ixs]
    mean_dots = _lerp_phase_dots(
        mean_phase_edge_dots, mean_phase_cross_dots, lut_ixs, q, t
    )
    ll = whitenedx_normsq[spike_ixs] - 2.0 * mean_data_terms
    ll += mean_dots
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
    basis_data_terms: Tensor,
    mean_data_terms: Tensor,
    whitenedx_normsq: Tensor,
    log_proportions: Tensor,
    spike_ixs: Tensor,
    lut_ixs: Tensor,
    unit_ixs: Tensor,
    probe_ixs: Tensor,
    phase_bin: Tensor,
    phase_bin_offset: Tensor,
    lik_const: Tensor,
    mean_phase_edge_dots: Tensor,
    mean_phase_cross_dots: Tensor,
    basis_mean_phase_edge_dots: Tensor,
    basis_mean_phase_cross_dots: Tensor,
    basis_phase_edge_dots: Tensor,
    basis_phase_cross_dots: Tensor,
    huber_k: Tensor | None,
) -> tuple[Tensor, Tensor | None]:
    q = phase_bin[spike_ixs]
    t = phase_bin_offset[spike_ixs]
    basis_resid_dots, cap_chol = _forward_woodbury_terms(
        basis_data_terms=basis_data_terms,
        lut_ixs=lut_ixs,
        phase_bin=q,
        phase_bin_offset=t,
        basis_mean_phase_edge_dots=basis_mean_phase_edge_dots,
        basis_mean_phase_cross_dots=basis_mean_phase_cross_dots,
        basis_phase_edge_dots=basis_phase_edge_dots,
        basis_phase_cross_dots=basis_phase_cross_dots,
    )
    mean_dots = _lerp_phase_dots(
        mean_phase_edge_dots, mean_phase_cross_dots, lut_ixs, q, t
    )
    residnormsq = whitenedx_normsq[spike_ixs] - 2.0 * mean_data_terms
    residnormsq += mean_dots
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


def _stat_pass_forward_batch_(
    stats: ForwardSufficientStatistics,
    *,
    batch: SpikeDataBatch,
    scores: Scores,
    mstep_weights: Tensor | None,
    scands: SparseCandidates,
    deterpedx: Tensor,
    lut_params: ForwardLUTParams,
    unit_drift_lut: NeighborhoodLUT,
    neighb_kernel: NeighborhoodMaternKernel,
):
    assert batch.drift_phases is not None
    responsibilities = scores.responsibilities
    assert responsibilities is not None
    n = responsibilities.shape[0]
    n_candidates = scores.candidates.shape[1]
    if mstep_weights is not None:
        assert mstep_weights.shape == (n, n_candidates)
    if batch.sample_weights is not None:
        assert batch.sample_weights.shape == (n,)
        responsibilities = responsibilities * batch.sample_weights[:, None]
    if mstep_weights is None:
        weightsflat = None
    else:
        weightsflat = mstep_weights[scands.spike_ixs, scands.candidate_ixs]
    Qflat, QWflat = _add_counts_(
        stats,
        responsibilities=responsibilities,
        weightsflat=weightsflat,
        scands=scands,
        n_candidates=n_candidates,
    )
    phase_bin, phase_bin_offset = neighb_kernel.drift_phase_bins(batch.drift_phases)
    q = phase_bin[scands.spike_ixs]
    t = phase_bin_offset[scands.spike_ixs]
    if lut_params.signal_rank:
        neighb_group_lut_ixs = scands.neighb_group_lut_ixs.clamp(
            max=lut_params.n_lut - 1
        )
        basis_data_terms = batch.neighb_groups.data_terms(
            deterpedx, lut_params.b.trunc_hats[neighb_group_lut_ixs][:, :, :-1]
        )[scands.spike_ixs, scands.group_lut_positions]
        basis_resid_dots, cap_chol = _forward_woodbury_terms(
            basis_data_terms=basis_data_terms,
            lut_ixs=scands.lut_ixs,
            phase_bin=q,
            phase_bin_offset=t,
            basis_mean_phase_edge_dots=lut_params.b.basis_mean_phase_edge_dots,
            basis_mean_phase_cross_dots=lut_params.b.basis_mean_phase_cross_dots,
            basis_phase_edge_dots=lut_params.b.basis_phase_edge_dots,
            basis_phase_cross_dots=lut_params.b.basis_phase_cross_dots,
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
        hatU *= Qflat[:, None, None]
        coefficients = hatubar.mul_(QWflat[:, None])
    else:
        hatU = QWflat[:, None, None]
        coefficients = QWflat[:, None]

    n_phase_edges = neighb_kernel.kernel_phase_bins + 1
    hat_dim = hatU.shape[1]
    Ulut_lerp_edge = stats.Ulut_lerp_edge.view(-1, hat_dim, hat_dim)
    iphase0 = torch.add(q, scands.lut_ixs, alpha=n_phase_edges)
    Ulut_lerp_edge.index_add_(
        0, iphase0, (hatU * (1.0 - t).square()[:, None, None]).double()
    )
    Ulut_lerp_edge.index_add_(
        0, iphase0 + 1, (hatU * t.square()[:, None, None]).double()
    )
    Ulut_lerp_cross = stats.Ulut_lerp_cross.view(-1, hat_dim, hat_dim)
    iphase2 = torch.add(q, scands.lut_ixs, alpha=n_phase_edges - 1)
    Ulut_lerp_cross.index_add_(
        0, iphase2, (hatU * (t * (1.0 - t))[:, None, None]).double()
    )

    _accumulate_forward_R_(
        stats.R,
        neighb_groups=batch.neighb_groups,
        scands=scands,
        coefficients=coefficients,
        deterpedx=deterpedx,
        unit_drift_lut=unit_drift_lut,
        srgeom_trunc_neighbs=neighb_kernel.b.srgeom_trunc_neighbs,
    )


def _accumulate_forward_R_(  # noqa: N802
    R: Tensor,
    *,
    neighb_groups: NeighborhoodGroups,
    scands: SparseCandidates,
    coefficients: Tensor,
    deterpedx: Tensor,
    unit_drift_lut: NeighborhoodLUT,
    srgeom_trunc_neighbs: Tensor,
):
    n = deterpedx.shape[0]
    hat_dim = coefficients.shape[1]
    group_lut_coefficients = coefficients.new_zeros(
        (n, scands.neighb_group_lut_ixs.shape[1], hat_dim)
    )
    group_lut_coefficients[scands.spike_ixs, scands.group_lut_positions] = coefficients
    group_lut_unit_ids = unit_drift_lut.b.unit_ids[
        scands.neighb_group_lut_ixs.clamp(max=unit_drift_lut.b.unit_ids.shape[0] - 1)
    ]
    R_sums = neighb_groups.R_sums(group_lut_coefficients, deterpedx)
    R_ixs = R.shape[1] * group_lut_unit_ids[:, :, None]
    R_ixs = R_ixs + srgeom_trunc_neighbs[neighb_groups.neighb_ids][:, None, :]
    n_groups, max_group_nlut, max_trunc = R_ixs.shape
    feat_rank = deterpedx.shape[1] // max_trunc
    R_sums = R_sums.view(n_groups, max_group_nlut, hat_dim, feat_rank, max_trunc)
    R_sums = R_sums.permute(0, 1, 4, 2, 3).reshape(-1, hat_dim, feat_rank)
    R.flatten(0, 1).index_add_(0, R_ixs.view(-1), R_sums)


def _assemble_forward_L(  # noqa: N802
    *,
    stats: ForwardSufficientStatistics,
    unit_drift_lut: NeighborhoodLUT,
    footprints: UnitFootprints,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
    mean_prior_std: float,
    basis_prior_std: float,
    unit_ids: Tensor,
    batch_size: int = 64,
) -> tuple[Tensor, Tensor]:
    # footprints in this unit batch -- trim to max footprint size
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    n_units = unit_ids.shape[0]
    assert (unit_ids.diff() > 0).all()
    footprint = footprints.b.unit_srgeom_footprint[unit_ids]
    nfoot = int((footprint < n_srgeom).sum(dim=1).max())
    footprint = footprint[:, :nfoot]
    hat_dim = stats.Ulut_lerp_edge.shape[2]
    nfootpad = nfoot + 1

    # get unit_drift_lut entries for this unit batch
    lut_unit_ids = unit_drift_lut.b.unit_ids
    (entries,) = torch.isin(lut_unit_ids, unit_ids).nonzero(as_tuple=True)
    entry_units = torch.searchsorted(unit_ids, lut_unit_ids[entries])
    trunc_footprint_ixs = footprints.b.trunc_footprint_ixs[entries].clamp(max=nfoot)
    small_N_correction = stats.N[unit_ids].clamp(max=1.0)
    N = stats.N[unit_ids].clamp(min=1.0)
    Nlut_N = (stats.Nlut[entries] / N[entry_units]).to(stats.Ulut_lerp_edge.dtype)
    hat_triu_i0, hat_triu_i1 = torch.triu_indices(
        hat_dim, hat_dim, device=footprint.device
    )
    n_hat_triu_blocks = hat_triu_i0.shape[0]
    Ulut_triu = torch.cat(
        [stats.Ulut_lerp_edge[entries], stats.Ulut_lerp_cross[entries]], dim=1
    )[:, :, hat_triu_i0, hat_triu_i1]
    Ulut_triu.mul_(Nlut_N[:, None, None])

    # deterp noise precisions
    probe_ids = drift_neighbs.b.probe_neighb_ids[unit_drift_lut.b.neighb_ids[entries]]

    # L is the coefficient matrix for the main solve
    # ordinary TMM could just use the "U" matrix for this, but here we also have
    # a spatial operator to deal with, which enters the system by drift neighborhood
    # on that neighborhood's srgeom truncation set
    assert n_units * n_hat_triu_blocks * nfootpad**2 < 2**31
    entry_units = entry_units.int()
    trunc_footprint_ixs = trunc_footprint_ixs.int()
    L = stats.Ulut_lerp_edge.new_zeros(n_units * n_hat_triu_blocks * nfootpad**2)
    for i0 in range(0, entry_units.shape[0], batch_size):
        i1 = min(entry_units.shape[0], i0 + batch_size)
        blocks = Ulut_triu[i0:i1].mT @ neighb_kernel.b.deterp_prec[probe_ids[i0:i1]]
        trunc_ixs = trunc_footprint_ixs[i0:i1]
        L_ixs = entry_units[i0:i1, None, None, None] * n_hat_triu_blocks
        L_ixs = (
            L_ixs
            + torch.arange(n_hat_triu_blocks, dtype=L_ixs.dtype, device=L_ixs.device)[
                :, None, None
            ]
        )
        L_ixs = L_ixs * nfootpad + trunc_ixs[:, None, :, None]
        L_ixs = L_ixs * nfootpad + trunc_ixs[:, None, None, :]
        L.index_add_(0, L_ixs.view(-1), blocks.view(-1))
    L_triu = L.view(n_units, n_hat_triu_blocks, nfootpad, nfootpad)[:, :, :-1, :-1]
    L = L.new_empty((n_units, hat_dim, nfoot, hat_dim, nfoot))
    L[:, hat_triu_i1, :, hat_triu_i0] = L_triu.mT.transpose(0, 1)
    L[:, hat_triu_i0, :, hat_triu_i1] = L_triu.transpose(0, 1)
    del L_triu

    # prior term
    footprint_kernel_inv = footprints.b.kernel_inv[unit_ids][:, :nfoot, :nfoot]
    footprint_kernel_inv = footprint_kernel_inv.to(L.dtype)
    prior_var = N.new_full((hat_dim,), basis_prior_std**2)
    prior_var[-1] = mean_prior_std**2
    for h in range(hat_dim):
        prior_scale = (prior_var[h] * N).reciprocal_().to(L.dtype)
        L[:, h, :, h, :] += footprint_kernel_inv * prior_scale[:, None, None]
    L = L.reshape(n_units, hat_dim * nfoot, hat_dim * nfoot)

    # data piece. hat-column major
    R_footprint = _gather_footprint_values(stats.R[unit_ids].flatten(2).mT, footprint)
    R_footprint = R_footprint.view(n_units, hat_dim, -1, nfoot).mT
    R_footprint = (
        R_footprint * small_N_correction.to(R_footprint.dtype)[:, None, None, None]
    )
    return L, R_footprint.contiguous()


def _solve_forward_joint(L: Tensor, R_footprint: Tensor) -> tuple[Tensor, Tensor]:
    n_units, hat_dim, max_footprint, feat_rank = R_footprint.shape
    L_chol, info = torch.linalg.cholesky_ex(L)
    soln = torch.cholesky_solve(
        R_footprint.view(n_units, hat_dim * max_footprint, feat_rank), L_chol
    )
    return soln.view(n_units, hat_dim, max_footprint, feat_rank), info != 0


def _solve_forward_ecm(
    L: Tensor, R_footprint: Tensor, initial: Tensor, ecm_sweeps: int
) -> tuple[Tensor, Tensor]:
    n_units, hat_dim, max_footprint, _ = R_footprint.shape
    L = L.view(n_units, hat_dim, max_footprint, hat_dim, max_footprint)
    L_diag = L.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
    L_diag_chol, info = torch.linalg.cholesky_ex(L_diag)
    soln = initial.clone()
    for _ in range(ecm_sweeps):
        for h in (hat_dim - 1, *range(hat_dim - 1)):
            rhs = R_footprint[:, h] - torch.einsum("nikj,nkjr->nir", L[:, h], soln)
            rhs += L_diag[:, h] @ soln[:, h]
            soln[:, h] = torch.cholesky_solve(rhs, L_diag_chol[:, h])
    return soln, (info != 0).any(dim=1)


def _forward_unit_log_priors(
    *,
    footprint_params: Tensor,
    footprints: UnitFootprints,
    neighb_kernel: NeighborhoodMaternKernel,
    mean_prior_std: float,
    basis_prior_std: float,
) -> Tensor:
    n_units, hat_dim, max_footprint, feat_rank = footprint_params.shape
    assert footprints.b.kernel_chol.shape == (n_units, max_footprint, max_footprint)
    n_srgeom = neighb_kernel.b.srgeom.shape[0]
    x = footprint_params.double().permute(0, 2, 1, 3)
    x = x.reshape(n_units, max_footprint, hat_dim * feat_rank)
    z = torch.linalg.solve_triangular(footprints.b.kernel_chol, x, upper=False)
    quad = z.square().sum(dim=1).view(n_units, hat_dim, feat_rank).sum(dim=2)
    del x, z
    prior_var = quad.new_full((hat_dim,), basis_prior_std**2)
    prior_var[-1] = mean_prior_std**2
    log_prior = quad / prior_var
    log_prior += feat_rank * (n_srgeom * torch.log(math.tau * prior_var))
    log_prior += feat_rank * neighb_kernel.b.srgeom_kernel_logdet
    return log_prior.sum(dim=1).mul_(-0.5)


def krr_features(
    *,
    whitenedx: Tensor,
    drift_neighb_ids: Tensor,
    drift_phases: Tensor,
    neighb_kernel: NeighborhoodMaternKernel,
    drift_neighbs: DriftNeighborhoods,
    probe_neighb_cov: NeighborhoodCovariance,
    prior_std: float,
    batch_size: int = 4096,
) -> Tensor:
    """Spatially whitened posterior mean for a one-spike unit

    Computed on trunc srgeom chans but read out on rgeom chans.
    """
    n = whitenedx.shape[0]
    max_probe_nc = neighb_kernel.b.swkrigweights.shape[2]
    feat_rank = whitenedx.shape[1] // max_probe_nc
    out = whitenedx.new_empty((n, feat_rank, max_probe_nc))
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        g = drift_neighb_ids[i0:i1]
        probe_ixs = drift_neighbs.b.probe_neighb_ids[g]
        phase_bin, phase_bin_offset = neighb_kernel.drift_phase_bins(
            drift_phases[i0:i1]
        )
        swkrigweights = _lerp_phase(
            neighb_kernel.b.swkrigweights,
            probe_ixs,
            phase_bin,
            phase_bin_offset[:, None, None],
        )
        x = whitenedx[i0:i1].view(i1 - i0, feat_rank, max_probe_nc)

        uniq_g, g_inverse = torch.unique(g, return_inverse=True)
        kernel = _footprint_kernel(
            neighb_kernel, neighb_kernel.b.srgeom_trunc_neighbs[uniq_g]
        ).to(swkrigweights.dtype)

        kAt = kernel[g_inverse] @ swkrigweights.mT
        gram = swkrigweights @ kAt
        gram.mul_(prior_std**2).diagonal(dim1=-2, dim2=-1).add_(1.0)
        y = torch.cholesky_solve(x.mT, torch.linalg.cholesky(gram))
        krr_post_mean = (kAt @ y).mul_(prior_std**2)
        del kernel, kAt, gram, y, swkrigweights

        trunc_ixs = neighb_kernel.b.drift_rgeom_trunc_ixs[g]
        krr_post_mean = F.pad(krr_post_mean, (0, 0, 0, 1)).take_along_dim(
            trunc_ixs[:, :, None], dim=1
        )
        whitener = probe_neighb_cov.b.spatial_whitener[probe_ixs]
        out[i0:i1] = krr_post_mean.mT @ whitener.mT
    return out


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
    probe_ixs = drift_neighbs.b.probe_neighb_ids[drift_neighb_ids]
    lerp_swkrigweights = _lerp_phase(
        neighb_kernel.b.swkrigweights,
        probe_ixs,
        phase_bin,
        phase_bin_offset[:, None, None],
    )
    n, max_probe_nc, max_trunc = lerp_swkrigweights.shape
    deterped_residuals = whitenedx.view(n, -1, max_probe_nc).bmm(lerp_swkrigweights)
    spike_deterp_prec = lerp_swkrigweights.mT.bmm(lerp_swkrigweights)
    del lerp_swkrigweights
    # deterped resids is (whitenedx - mean A')A, impl whitenedx A - mean A'A
    # A'A is spike_dterp_prec, the mean is the last guy in trunc_hats
    trunc_means = lut_params.b.trunc_hats[lut_ixs, -1].view(n, -1, max_trunc)
    deterped_residuals -= trunc_means.bmm(spike_deterp_prec)
    del trunc_means

    trunc_footprint_ixs = footprints.b.trunc_footprint_ixs[lut_ixs]
    max_footprint = footprints.b.unit_srgeom_footprint.shape[1]
    feat_rank = deterped_residuals.shape[1]
    deterped_residuals = deterped_residuals.new_zeros(
        (n, feat_rank, max_footprint + 1)
    ).scatter_(
        2,
        trunc_footprint_ixs[:, None, :].expand_as(deterped_residuals),
        deterped_residuals,
    )
    deterped_residuals = deterped_residuals[:, :, :max_footprint].reshape(
        n, feat_rank * max_footprint
    )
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
    prec = prec.view(max_footprint + 1, max_footprint + 1)[
        :max_footprint, :max_footprint
    ]
    return gram, prec


def _initialize_forward_bases(
    *,
    grams: Tensor,
    precs: Tensor,
    wsums: Tensor,
    footprint_kernel_invs: Tensor,
    basis_prior_std: float,
    rank: int,
    gen: torch.Generator,
    n_lanczos_iter: int = 48,
    eps: float = 1e-5,
) -> Tensor:
    """Initialize bases with a GEVP

    This solves a PPCA-like problem on "deterpolated" residuals with a ridge term
    from the Matern prior. Using a Lanczos approach lets us batch this solve over
    units. There's a little eigh after that to grab the actual basis subspace.
    _basis_gevp_matmul is a vectrick matmul (kron structure). This is quite fast
    compared to other possible impls!
    """
    n, max_footprint, _ = precs.shape
    dim = grams.shape[1]
    feat_rank = dim // max_footprint
    assert grams.shape == (n, feat_rank * max_footprint, feat_rank * max_footprint)
    dtype = grams.dtype
    # gevp rhs: deterped noise prec plus prior basis prec
    post_prec = precs.double() + footprint_kernel_invs.double() / basis_prior_std**2
    post_prec_chol = torch.linalg.cholesky(post_prec)
    eye_foot = torch.eye(max_footprint, dtype=post_prec.dtype, device=post_prec.device)
    whitener = torch.linalg.solve_triangular(
        post_prec_chol, eye_foot.expand_as(post_prec), upper=False
    )
    lanczos_basis, lanczos_tridiag_mat = lanczos_tridiag(
        partial(
            _basis_gevp_mm,
            whitener=whitener.to(dtype),
            grams=grams,
            precs=precs.to(dtype),
        ),
        max_iter=n_lanczos_iter,
        dtype=dtype,
        device=grams.device,
        matrix_shape=(dim, dim),
        batch_shape=torch.Size([n]),
        init_vecs=torch.randn(
            (n, dim, 1), dtype=dtype, device=grams.device, generator=gen
        ),
    )
    s, V = torch.linalg.eigh(lanczos_tridiag_mat)
    s = s[:, -rank:].flip(1).double().clamp_(min=eps)
    V = lanczos_basis.bmm(V[:, :, -rank:].flip(2)).double()
    V = whitener.mT[:, None].matmul(V.view(n, feat_rank, max_footprint, rank))
    V = V.view(n, dim, rank)
    flip = V.gather(1, V.abs().argmax(dim=1, keepdim=True)).sign()
    W = V * (flip * s[:, None, :].sqrt() * wsums.double().sqrt()[:, None, None])
    return W.mT.reshape(n, rank, feat_rank, max_footprint).to(dtype)


def _basis_gevp_mm(
    rhs: Tensor, *, whitener: Tensor, grams: Tensor, precs: Tensor
) -> Tensor:
    n, max_footprint, _ = whitener.shape
    unwhitened_rhs = whitener.mT.bmm(rhs.reshape(n, -1, max_footprint).mT)
    out = grams.bmm(unwhitened_rhs.mT.reshape(n, -1, 1))
    out = out.view(n, -1, max_footprint).mT - precs.bmm(unwhitened_rhs)
    return whitener.bmm(out).mT.reshape(rhs.shape)


@databag
class ForwardDatasets:
    noise: KroneckerNoise
    probe_neighbs: SpikeNeighborhoods
    probe_neighb_cov: NeighborhoodCovariance
    drift_neighbs: DriftNeighborhoods
    neighb_kernel: NeighborhoodMaternKernel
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
    clustering_features_cfg: ClusteringFeaturesConfig | None = None,
    stable_features: StableWaveformFeatures | None = None,
    refinement_cfg: RefinementConfig,
    computation_cfg: ComputationConfig | None = None,
    device: torch.device,
    rg: int | np.random.Generator,
) -> ForwardDatasets:
    """Analogy to get_truncated_datasets

    TODO: figure out how to merge these functions. Document this one or the merged thing.

    This one is basically the same as the other one but it keeps everything on the original
    drifting probe and stores phases and other forward model stuff.

    Uses forward model flavored kmeanspp if sorting is unlabeled.
    """
    rg = np.random.default_rng(rg)
    if stable_features is None:
        assert clustering_features_cfg is not None
        stable_features = StableWaveformFeatures.from_config(
            sorting=sorting,
            motion=motion,
            clustering_features_cfg=clustering_features_cfg,
            computation_cfg=computation_cfg,
            interpolate=False,
        )
    assert stable_features.tpca_waveforms is not None
    rank = stable_features.tpca_waveforms.shape[1]
    geom = motion.geom
    channel_index = sorting.channel_index
    channels = sorting.channels

    # get pitch shifts and stable srgeom / original probe neighborhoods
    n_pitches_shift = stable_features.n_pitches_shift
    drift_phases = torch.from_numpy(
        stable_features.probe_disp / motion.pitch - n_pitches_shift
    )
    drift_phases = drift_phases.to(device=device, dtype=torch.float32)
    stable_neighbs = stable_features.neighborhoods.to(device=device)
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

    x0 = torch.from_numpy(np.asarray(stable_features.tpca_waveforms))
    assert x0.shape[0] == len(channels)
    assert x0.shape[2] == channel_index.shape[1]
    x0 = x0.nan_to_num().reshape(len(channels), -1)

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
    neighb_kernel = NeighborhoodMaternKernel.from_refinement_cfg(
        motion=motion,
        refinement_cfg=refinement_cfg,
        probe_neighbs=probe_neighbs,
        probe_neighb_cov=probe_neighb_cov,
        drift_neighbs=drift_neighbs,
    ).to(device)
    if not sorting.n_units:
        labels = forward_kmeanspp_labels(
            x0=x0,
            train_ixs=train_ixs,
            probe_neighbs=probe_neighbs,
            probe_neighb_cov=probe_neighb_cov,
            drift_neighbs=drift_neighbs,
            drift_neighb_ids=drift_neighb_ids,
            drift_phases=drift_phases,
            neighb_kernel=neighb_kernel,
            refinement_cfg=refinement_cfg,
            seed=rg,
            device=device,
        )
        sorting = sorting.ephemeral_replace(labels=labels)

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
        neighb_kernel=neighb_kernel,
        train_data=train_data,
        val_data=val_data,
        full_data=full_data,
        train_ixs=train_ixs,
        val_ixs=val_ixs,
    )
    return forward_datasets


def forward_kmeanspp_labels(
    *,
    x0: Tensor,
    train_ixs: Tensor,
    probe_neighbs: SpikeNeighborhoods,
    probe_neighb_cov: NeighborhoodCovariance,
    drift_neighbs: DriftNeighborhoods,
    drift_neighb_ids: Tensor,
    drift_phases: Tensor,
    neighb_kernel: NeighborhoodMaternKernel,
    refinement_cfg: RefinementConfig,
    seed: np.random.Generator,
    device: torch.device,
    label_batch_size: int = 2**16,
) -> np.ndarray:
    """kmeans++ using KRR features"""
    cfg = refinement_cfg.kmeanspp_cfg
    metric = refinement_cfg.distance_metric
    if metric not in ("euc", "cosine", "normeuc", "scaled_normeuc"):
        panic(metric)
    prior_std = refinement_cfg.forward_mean_prior_std
    neighb_chans = neighb_kernel.b.drift_rgeom_ixs
    n_reg = neighb_kernel.b.registered_srgeom_ixs.shape[0]
    probe_neighb_ids = probe_neighbs.b.neighborhood_ids

    n_train = train_ixs.shape[0]
    train_whitenedx, _ = _whiten_and_noise_score(
        x=x0[train_ixs].to(device),
        neighborhoods=probe_neighbs.slice(train_ixs),
        neighb_cov=probe_neighb_cov,
    )
    train_drift_neighb_ids = drift_neighb_ids[train_ixs]
    X = krr_features(
        whitenedx=train_whitenedx,
        drift_neighb_ids=train_drift_neighb_ids,
        drift_phases=drift_phases[train_ixs],
        neighb_kernel=neighb_kernel,
        drift_neighbs=drift_neighbs,
        probe_neighb_cov=probe_neighb_cov,
        prior_std=prior_std,
    ).reshape(n_train, -1)
    del train_whitenedx

    if cfg.neighb_overlap is None:
        overlap = refinement_cfg.neighb_overlap
    else:
        overlap = cfg.neighb_overlap
    neighb_adj = SpikeNeighborhoods(
        n_channels=n_reg,
        neighborhood_ids=None,
        neighborhoods=neighb_chans,
        device=device,
    ).adjacency(overlap)
    neighb_rel_inds = _neighb_relative_index(neighb_chans, n_reg)
    obs = (neighb_rel_inds < neighb_chans.shape[1]).to(X)
    visible = torch.logical_and(neighb_adj.to(X.device) > 0, obs @ obs.T > 0)
    del obs, neighb_adj
    if cfg.min_fraction is None:
        min_count = refinement_cfg.min_count
    else:
        min_count = cfg.min_fraction * n_train
    kmeanspp = TruncatedKmeanspp(
        X=X,
        Xneighbixs=train_drift_neighb_ids,
        neighborhoods=neighb_chans,
        neighb_rel_inds=neighb_rel_inds,
        visible=visible,
        feat_rank=probe_neighb_cov.feat_rank,
        max_k=min(n_train, cfg.max_components_per_channel * n_reg),
        metric=metric,
        scale_dist_args=refinement_cfg.scale_dist_args,
        min_count=min_count,
        cfg=cfg,
    )
    centroid_ixs, _ = kmeanspp.best_of_tries(seed)
    neighb_centers = kmeanspp.neighborhood_centers(centroid_ixs)

    n = x0.shape[0]
    labels = np.full(n, -1)
    for i0 in range(0, n, label_batch_size):
        i1 = min(n, i0 + label_batch_size)
        whitenedx, _ = _whiten_and_noise_score_batch(
            x=x0[i0:i1].to(device),
            neighb_ids=probe_neighb_ids[i0:i1],
            neighb_cov=probe_neighb_cov,
        )
        features = krr_features(
            whitenedx=whitenedx,
            drift_neighb_ids=drift_neighb_ids[i0:i1],
            drift_phases=drift_phases[i0:i1],
            neighb_kernel=neighb_kernel,
            drift_neighbs=drift_neighbs,
            probe_neighb_cov=probe_neighb_cov,
            prior_std=prior_std,
        )
        labels[i0:i1] = kmeanspp.hard_assign(
            features=features.reshape(i1 - i0, -1),
            neighborhood_ids=drift_neighb_ids[i0:i1],
            neighb_centers=neighb_centers,
        ).numpy(force=True)
    n_unlabeled = (labels < 0).sum()
    if n_unlabeled:
        logger.warning(f"kmeans++ left {n_unlabeled} spikes unlabeled.")
    return labels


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
    clustering_features_cfg: ClusteringFeaturesConfig | None = None,
    stable_features: StableWaveformFeatures | None = None,
    refinement_cfg: RefinementConfig,
    seed: np.random.Generator | int = 0,
    computation_cfg: ComputationConfig | None = None,
) -> MixtureModelAndDatasets:
    fp = ForwardMixtureParams.from_refinement_cfg(refinement_cfg)
    rg = np.random.default_rng(seed)
    computation_cfg = ensure_computation_config(computation_cfg)
    fwd = get_forward_datasets(
        sorting=sorting,
        motion=motion,
        tpca=tpca,
        clustering_features_cfg=clustering_features_cfg,
        stable_features=stable_features,
        refinement_cfg=refinement_cfg,
        computation_cfg=computation_cfg,
        device=computation_cfg.actual_device(),
        rg=rg,
    )
    train_data = fwd.train_data
    train_data.ensure_coverage(allow_new_units=True)
    # TODO: friend distances need a replacement for whiten_dist
    p = replace(TMMParams.from_refinement_cfg(refinement_cfg), whiten_dist=False)
    model = ForwardMixtureModel.initialize_from_data_with_labels(
        data=train_data,
        probe_neighb_cov=fwd.probe_neighb_cov,
        noise=fwd.noise,
        neighb_kernel=fwd.neighb_kernel,
        drift_neighbs=fwd.drift_neighbs,
        seed=rg,
        p=p,
        fp=fp,
    )
    model.update_lut(train_data.bootstrap_candidates(model.unit_distance_matrix()))
    if refinement_cfg.signal_rank:
        if refinement_cfg.initialize_at_rank_0:
            model.em(train_data)
            scores = model.soft_assign(
                data=train_data, full_proposal_view=True, needs_bootstrap=False
            )
        else:
            assert train_data.candidates is not None
            scores = _one_hot_label_scores(train_data.candidates[:, 0])
        model.change_rank(refinement_cfg.signal_rank, train_data, scores)
    return MixtureModelAndDatasets(
        tmm=model,
        train_data=train_data,
        val_data=fwd.val_data,
        full_data=fwd.full_data,
        train_ixs=fwd.train_ixs,
        val_ixs=fwd.val_ixs,
    )


def forward_demix(
    *,
    sorting: DARTsortSorting,
    motion: MotionInfo,
    tpca: "BaseTemporalPCA | None" = None,
    refinement_cfg: RefinementConfig,
    stable_features: StableWaveformFeatures | None = None,
    clustering_features_cfg: ClusteringFeaturesConfig | None = None,
    computation_cfg: ComputationConfig | None,
    save_step_labels_format: str | None = None,
    save_step_labels_dir: Path | None = None,
    save_cfg: DARTsortInternalConfig | None = None,
    seed: int | np.random.Generator = 0,
    skip_final_assign_and_return_mix_data: bool = False,
) -> DARTsortSorting | MixtureModelAndDatasets:
    mix_data = instantiate_and_bootstrap_forward_mixture(
        sorting=sorting,
        motion=motion,
        tpca=tpca,
        clustering_features_cfg=clustering_features_cfg,
        stable_features=stable_features,
        refinement_cfg=refinement_cfg,
        seed=seed,
        computation_cfg=computation_cfg,
    )
    demixed = demix_base_impl(
        tmm=mix_data.tmm,
        train_data=mix_data.train_data,
        val_data=mix_data.val_data,
        full_data=mix_data.full_data,
        train_ixs=mix_data.train_ixs,
        sorting=sorting,
        refinement_cfg=refinement_cfg,
        save_step_labels_format=save_step_labels_format,
        save_step_labels_dir=save_step_labels_dir,
        save_cfg=save_cfg,
        skip_final_assign=skip_final_assign_and_return_mix_data,
    )
    if skip_final_assign_and_return_mix_data:
        return mix_data
    assert demixed is not None
    return demixed


@databag
class ShiftNeighborhoods:
    # neighborhood on stabilized geometry (rgeom)
    stable_neighbs: SpikeNeighborhoods
    # original probe drifting main channel neighborhood
    probe_neighbs: SpikeNeighborhoods
    # pairs of stable/probe neighbs
    drift_neighbs: DriftNeighborhoods
    probe_neighb_ids: Tensor
    stable_neighb_ids_by_shift: Tensor
    drift_neighb_ids_by_shift: Tensor
    min_n_pitches_shift: int

    def probe_cov_and_kernel(
        self,
        *,
        noise: KroneckerNoise,
        motion: MotionInfo,
        refinement_cfg: RefinementConfig,
        device: torch.device,
    ) -> tuple[NeighborhoodCovariance, NeighborhoodMaternKernel]:
        probe_neighb_cov = NeighborhoodCovariance.from_noise_and_neighborhoods(
            prgeom=pad_geom(motion.geom, device=device),
            noise=noise,
            neighborhoods=self.probe_neighbs,
            neighb_overlap=refinement_cfg.neighb_overlap,
            huber_quantile=noise_huber_quantile(refinement_cfg),
        )
        neighb_kernel = NeighborhoodMaternKernel.from_refinement_cfg(
            motion=motion,
            refinement_cfg=refinement_cfg,
            probe_neighbs=self.probe_neighbs,
            probe_neighb_cov=probe_neighb_cov,
            drift_neighbs=self.drift_neighbs,
        ).to(device)
        return probe_neighb_cov, neighb_kernel

    @classmethod
    def from_channel_index(
        cls,
        *,
        motion: MotionInfo,
        channel_index: np.ndarray,
        device: torch.device | None = None,
    ) -> Self:
        geom = motion.geom
        n_chan = len(geom)
        if motion.drifting:
            _, n_pitches_shift = motion.pitch_shifts(
                times_s=np.repeat(motion.time_bins_s, n_chan),
                depths_um=np.tile(geom[:, 1], len(motion.time_bins_s)),
            )
            min_shift = int(n_pitches_shift.min()) - 1
            max_shift = int(n_pitches_shift.max()) + 1
        else:
            min_shift = max_shift = 0
        n_shifts = max_shift - min_shift + 1
        channels = np.tile(np.arange(n_chan), n_shifts)
        shifts = np.repeat(np.arange(min_shift, max_shift + 1), n_chan)

        _, stable_neighborhoods, stable_neighb_ids = get_stable_channels(
            motion=motion,
            channels=channels,
            channel_index=channel_index,
            n_pitches_shift=shifts,
            device=device,
        )[:3]
        stable_neighbs = SpikeNeighborhoods(
            n_channels=motion.rgeom.shape[0],
            neighborhood_ids=stable_neighb_ids,
            neighborhoods=stable_neighborhoods,
            device=device,
        )
        probe_neighbs = SpikeNeighborhoods.from_channels(
            torch.from_numpy(channel_index[channels]), n_channels=n_chan, device=device
        )
        drift_neighbs, drift_neighb_ids = DriftNeighborhoods.from_spikes(
            stable_neighb_ids=stable_neighbs.b.neighborhood_ids,
            probe_neighb_ids=probe_neighbs.b.neighborhood_ids,
            n_pitches_shift=torch.from_numpy(shifts).to(
                stable_neighbs.b.neighborhood_ids.device, torch.long
            ),
            n_stable_neighbs=stable_neighbs.n_neighborhoods,
            n_probe_neighbs=probe_neighbs.n_neighborhoods,
        )
        return cls(
            stable_neighbs=stable_neighbs,
            probe_neighbs=probe_neighbs,
            drift_neighbs=drift_neighbs,
            probe_neighb_ids=probe_neighbs.b.neighborhood_ids[:n_chan],
            stable_neighb_ids_by_shift=stable_neighbs.b.neighborhood_ids.view(
                n_shifts, n_chan
            ).T,
            drift_neighb_ids_by_shift=drift_neighb_ids.view(n_shifts, n_chan).T,
            min_n_pitches_shift=min_shift,
        )


def train_coverage_lut(
    *,
    lut: NeighborhoodLUT,
    train_neighborhoods: SpikeNeighborhoods,
    neighborhoods: SpikeNeighborhoods,
) -> NeighborhoodLUT:
    """
    A LUT where units cover neighborhoods if they cover a neighb in the
    train set which itself covers the new neighb.
    """
    in_lut = (lut.b.lut < lut.b.unit_ids.shape[0]).float()
    train_indicators = train_neighborhoods.b.indicators.to(in_lut.device)
    indicators = neighborhoods.b.indicators.to(in_lut.device)
    contained = (indicators.T @ (1.0 - train_indicators)) == 0
    return NeighborhoodLUT.from_mask((in_lut @ contained.T.float()) > 0)
