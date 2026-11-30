import math
from typing import Self

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import KDTree
from torch import Tensor

from ..util.drift_util import combine_shifted_geometries, superres_registered_geometry
from ..util.interpolation_util import SpikeNeighborhoods
from ..util.torch_util import BModule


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
