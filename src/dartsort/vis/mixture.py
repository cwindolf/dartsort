import math
from collections.abc import Iterable
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import fcluster, linkage
from tqdm.auto import tqdm

from ..clustering.agglomerate import HAVE_KDEPY
from ..clustering.cluster_util import maximal_leaf_groups, sparsify_labels
from ..clustering.mixture import (
    MixtureModelAndDatasets,
    ModelSelectionContext,
    NeighborhoodLUT,
    Scores,
    StreamingSpikeData,
    TruncatedMixtureModel,
    TruncatedSpikeData,
    evaluate_group_demolitions,
    instantiate_and_bootstrap_tmm,
    interp_split_features,
    labels_from_scores,
    labels_from_scores_,
    mean_responsibilities,
    run_merge,
    run_split,
    try_kmeans,
)
from ..transform import TemporalPCA
from ..util import spiketorch
from ..util.data_util import DARTsortSorting, ensure_path, get_tpca
from ..util.internal_config import (
    ClusteringFeaturesConfig,
    ComputationConfig,
    InterpolationParams,
    RefinementConfig,
    default_clustering_features_cfg,
    default_refinement_cfg,
)
from ..util.interpolation_util import (
    NeighborhoodFiller,
    StableFeaturesInterpolator,
    pad_geom,
)
from ..util.job_util import ensure_computation_config
from ..util.motion import MotionInfo
from ..util.multiprocessing_util import CloudpicklePoolExecutor, get_pool
from ..util.py_util import databag, panic
from .analysis_plots import bimod_stats, centered_bins, distance_matrix_dendro
from .colors import glasbey1024
from .layout import BasePlot, flow_layout
from .waveforms import geomplot


@databag
class MixtureVisData:
    """Collection passed around to the plots in this file, with helper methods for vis."""

    tmm: TruncatedMixtureModel
    train_data: TruncatedSpikeData
    val_data: TruncatedSpikeData | None
    full_data: StreamingSpikeData
    sorting: DARTsortSorting
    motion: MotionInfo | None
    train_scores: Scores
    full_scores: Scores
    eval_scores: Scores
    eval_labels: torch.Tensor
    mean_train_resp: torch.Tensor
    mean_eval_resp: torch.Tensor
    train_times: np.ndarray
    train_labels: np.ndarray
    train_ixs: np.ndarray
    val_ixs: np.ndarray | None
    full_labels: np.ndarray
    full_inunits: dict[int, np.ndarray]
    eval_inunits: dict[int, np.ndarray]
    tpca: TemporalPCA
    inf_diag_unit_distance_matrix: torch.Tensor
    prgeom: np.ndarray
    distance_cache: dict

    @property
    def times_seconds(self):
        return self.sorting.times_seconds

    def to_sorting(self) -> DARTsortSorting:
        return self.sorting.ephemeral_replace(labels=self.full_labels)

    def model_selection_context(self) -> ModelSelectionContext:
        return ModelSelectionContext.from_scores(
            self.train_data, self.val_data, self.train_scores, self.eval_scores
        )

    def inu_and_times_full(self, unit_id: int):
        inu_full = np.flatnonzero(self.full_labels == unit_id)
        times = self.times_seconds[inu_full]
        return inu_full, times

    def train_inds_and_chans(
        self, unit_id: int, count=None
    ) -> tuple[np.ndarray, np.ndarray]:
        inu_train = np.flatnonzero(self.train_labels == unit_id)
        if count and inu_train.size > count:
            rg = np.random.default_rng(0)
            inu_train = rg.choice(inu_train, size=count, replace=False)
            inu_train.sort()

        neighb_ids = self.train_data.stable_neighb_ids[inu_train].cpu()
        chans = self.tmm.neighb_cov.b.obs_ix.cpu()[neighb_ids]
        return inu_train, chans.numpy(force=True)

    def chans_in_radius(self, unit_id: int, radius: float):
        mean = self.tmm.b.means[unit_id].view(self.tmm.neighb_cov.feat_rank, -1)
        my_chan = mean.square().sum(0).argmax()
        my_xy = self.tmm.neighb_cov.b.prgeom[my_chan]
        dxy = self.tmm.neighb_cov.b.prgeom - my_xy
        inf_dist = dxy.abs_().amax(dim=1)
        (close,) = (inf_dist < radius).cpu().nonzero(as_tuple=True)
        return close

    def friends(self, unit_id: int, count: int, me_last=True):
        dists, neighbors = self.inf_diag_unit_distance_matrix[unit_id].sort()
        count = min(count, dists.numel() - 1)
        assert count >= 0
        if count == 0:
            return np.zeros(1), np.array([unit_id])
        dists = dists[:count]
        neighbors = neighbors[:count]
        assert not (neighbors == unit_id).any()
        assert dists.isfinite().all()
        neighbors = np.concatenate([[unit_id], neighbors.numpy(force=True)])
        dists = np.concatenate([[0.0], dists.numpy(force=True)])
        if me_last:
            dists = np.ascontiguousarray(dists[::-1])
            neighbors = np.ascontiguousarray(neighbors[::-1])
        return dists, neighbors

    def distances(
        self, neighbors: np.ndarray, dist_kind=None
    ) -> tuple[str, np.ndarray]:
        if dist_kind is None:
            dist_kind = self.tmm.p.distance_kind
            d = self.inf_diag_unit_distance_matrix[neighbors][:, neighbors]
            d = d.numpy(force=True)
            np.fill_diagonal(d, 0.0)
        elif dist_kind in self.distance_cache:
            d = self.distance_cache[dist_kind][neighbors][:, neighbors]
        else:
            _d = self.tmm.unit_distance_matrix(dist_kind)
            self.distance_cache[dist_kind] = _d.numpy(force=True)
            d = self.distance_cache[dist_kind][neighbors][:, neighbors]
        return dist_kind, d

    def reconstruct_flat(self, features: torch.Tensor) -> np.ndarray:
        frank = self.tmm.neighb_cov.feat_rank
        single = features.ndim == 1
        if single:
            features = features[None]
        assert features.ndim == 2
        n = features.shape[0]
        features = features.view(n, frank, -1)
        features = features.to(self.tpca.b.components.device)
        recon = self.tpca.force_reconstruct(features)
        if single:
            recon = recon[0]
        return recon.numpy(force=True)

    def random_train_waveforms(
        self, unit_id: int, count=128
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        inu_train, chans = self.train_inds_and_chans(unit_id, count=count)
        features = self.train_data.dense_slice(torch.asarray(inu_train)).x()
        assert features is not None
        waveforms = self.reconstruct_flat(features)
        features = features.numpy(force=True)
        return inu_train, chans, features, waveforms

    def full_lut_scores(self, show_progress=2, n_candidates=None):
        lut0 = self.tmm.lut
        lut1 = torch.ones_like(lut0.b.lut)
        unit_ids, neighb_ids = lut1.nonzero(as_tuple=True)
        lut1[unit_ids, neighb_ids] = torch.arange(unit_ids.shape[0]).to(lut1)
        new_lut = NeighborhoodLUT(unit_ids=unit_ids, neighb_ids=neighb_ids, lut=lut1)
        self.tmm.update_lut(new_lut, no_parameter_changes=True)
        # old_nc = self.full_data.n_candidates
        sc = self.tmm.soft_assign(
            data=self.full_data,
            needs_bootstrap=False,
            full_proposal_view=True,
            show_progress=show_progress,
        )
        return sc


class MixtureComponentPlot(BasePlot):
    width = 1.0
    height = 1.0
    kind = "mixture"

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        raise NotImplementedError


class TextInfo(MixtureComponentPlot):
    kind = "small"
    height = 0.5

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        axis = panel.subplots()
        axis.axis("off")

        ntot = (mix_data.full_labels == unit_id).sum()
        ntrain = (mix_data.train_labels == unit_id).sum()

        msg = f"{_bold(f'unit {unit_id}')}\n"
        msg += f"n total: {ntot}\n"
        msg += f"n train: {ntrain}\n"

        axis.text(
            0.025,
            0.5,
            msg,
            fontsize="small",
            ha="left",
            va="center",
            transform=axis.transAxes,
        )


class ISIHistogram(MixtureComponentPlot):
    kind = "small"
    height = 1.0

    def __init__(self, bin_ms=0.1, max_ms=5):
        self.bin_ms = bin_ms
        self.max_ms = max_ms

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        axis = panel.subplots()
        _inu_full, times_s = mix_data.inu_and_times_full(unit_id)
        dt_ms = np.diff(times_s) * 1000
        bin_edges = np.arange(
            -0.5 * self.bin_ms, self.max_ms + self.bin_ms + 1e-5, self.bin_ms
        )
        counts, _ = np.histogram(dt_ms, bin_edges)
        axis.stairs(
            counts, bin_edges, color=glasbey1024[unit_id % len(glasbey1024)], fill=True
        )
        axis.set_xlabel(f"isi (ms, {dt_ms.size + 1} tot. sp.)")
        axis.set_ylabel("count")


class ChansHeatmap(MixtureComponentPlot):
    kind = "small"
    height = 1.5

    def __init__(self, cmap="magma", snr_cmap="viridis"):
        self.cmap = plt.get_cmap(cmap)
        self.snr_cmap = plt.get_cmap(snr_cmap)

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        _inu_train, chans = mix_data.train_inds_and_chans(unit_id)
        chans = chans[chans < mix_data.tmm.neighb_cov.n_channels]
        uchans, counts = np.unique(chans, return_counts=True)

        mean = mix_data.tmm.b.means[unit_id].view(
            -1, mix_data.tmm.neighb_cov.n_channels
        )
        ptp = spiketorch.ptp(mean, dim=0).cpu()
        (support,) = ptp[uchans].nonzero(as_tuple=True)
        support = uchans[support]
        ptp = ptp[support]

        left, right = panel.subfigures(
            ncols=2,
            width_ratios=[4, 1],
            wspace=0,
            hspace=0,
        )
        ax = left.subplots()
        cf0, cf1 = right.subfigures(nrows=2, hspace=0)
        cax0 = cf0.add_axes((0.01, 0.25, 0.2, 0.5))
        cax1 = cf1.add_axes((0.01, 0.25, 0.2, 0.5))
        xy = mix_data.tmm.neighb_cov.b.prgeom.numpy(force=True)
        s = ax.scatter(*xy[support].T, c=ptp, lw=2, s=5)
        plt.colorbar(s, cax=cax1, aspect=20, label="ptp", pad=0.0)
        s = ax.scatter(*xy[uchans].T, c=counts, lw=0, cmap=self.cmap, s=5)
        plt.colorbar(s, cax=cax0, aspect=20, label="chan count", pad=0.0)
        for cax in (cax0, cax1):
            cax.tick_params(labelsize="x-small")
            cax.yaxis.label.set_size("x-small")
        ax.scatter(*xy[support[ptp.argmax()]].T, color="gold", lw=1, fc="none", s=5)
        ax.set_title(
            f"chans:{chans.min().item()}-{chans.max().item()}", fontsize="small"
        )


class LikelihoodsView(MixtureComponentPlot):
    def __init__(self, viol_ms=1.0, layout="vert"):
        self.viol_ms = viol_ms
        self.layout = layout
        if layout == "vert":
            self.kind = "small"
            self.width = 1
            self.height = 4
            self.ncols = 1
            self.nrows = 3
            self.width_ratios = [1]
        elif layout == "horz":
            self.kind = "block"
            self.width = 2
            self.height = 1
            self.ncols = 3
            self.nrows = 1
            self.width_ratios = [3, 2, 1]
        else:
            panic(layout)

    def compute(self, mix_data: MixtureVisData, unit_id: int):
        inu, t = mix_data.inu_and_times_full(unit_id)
        my_ll = mix_data.full_scores.log_liks[:, 0][inu]
        noise_ll = mix_data.full_scores.log_liks[:, -1][inu]
        dt_ms = np.diff(t) * 1000
        viol = dt_ms <= self.viol_ms
        viol = np.logical_or(
            np.pad(viol, (1, 0), constant_values=False),
            np.pad(viol, (0, 1), constant_values=False),
        )
        viol = np.flatnonzero(viol)
        my_min = my_ll.min()
        my_max = my_ll.max()
        noise_min = noise_ll.min()
        noise_max = noise_ll.max()
        mn = min(my_min, noise_min)
        mx = max(my_max, noise_max)
        assert math.isfinite(mn)
        return my_ll, noise_ll, t, viol, mn, mx

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        my_ll, noise_ll, t, viol, mn, mx = self.compute(mix_data, unit_id)

        ax_time, ax_noise, ax_hist = panel.subplots(
            ncols=self.ncols,
            nrows=self.nrows,
            width_ratios=self.width_ratios,
            sharey=True,
        )
        ax_time.set_ylabel("log likelihood")
        ax_time.set_xlabel("time (s)")
        ax_noise.set_xlabel("noise loglik")
        ax_hist.set_xlabel("count")
        c = glasbey1024[unit_id % len(glasbey1024)]

        ax_time.scatter(t, noise_ll, s=3, lw=0, color="darkgray")
        ax_time.scatter(t, my_ll, s=3, lw=0, color=c)
        ax_time.scatter(t[viol], my_ll[viol], s=3, lw=0, color="k")

        ax_noise.scatter(noise_ll, my_ll, s=3, lw=0, color=c, zorder=1)
        ax_noise.plot([mn, mx], [mn, mx], color="k", lw=0.8, zorder=11)

        histk = dict(histtype="step", orientation="horizontal")
        _, bins, _ = ax_hist.hist(my_ll, color=c, label="unit", bins=64, **histk)
        ax_hist.hist(noise_ll, color="darkgray", label="noise", bins=bins, **histk)
        ax_hist.legend(
            loc="lower right",
            frameon=False,
            borderpad=0.1,
            borderaxespad=0.1,
            handletextpad=0.3,
            handlelength=1.0,
        )

        for ax in (ax_time, ax_noise, ax_hist):
            ax.grid(which="both")


class NeighborMeans(MixtureComponentPlot):
    kind = "block"
    width = 2
    height = 3

    def __init__(self, count=5, vis_radius=50.0):
        self.count = count
        self.vis_radius = vis_radius

    def compute(self, mix_data: MixtureVisData, unit_id: int):
        _dists, neighbors = mix_data.friends(unit_id, count=self.count)
        k = len(neighbors)
        chans = mix_data.chans_in_radius(unit_id, self.vis_radius)
        means = mix_data.tmm.b.means[neighbors].view(
            k, -1, mix_data.tmm.neighb_cov.n_channels
        )
        means = means[:, :, chans].view(k, -1)
        means = mix_data.reconstruct_flat(means)
        return chans, neighbors, means

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        chans, neighbors, means = self.compute(mix_data, unit_id)
        colors = [glasbey1024[j % len(glasbey1024)] for j in neighbors]
        ax = panel.subplots()
        chans = chans[None].broadcast_to(len(means), *chans.shape)
        geomplot(
            waveforms=means,
            channels=chans.numpy(force=True),
            geom=mix_data.prgeom,
            show_zero=False,
            colors=colors,
            zlim=None,
            ax=ax,
            subar=True,
            annotate_z=True,
            trough_offset=22,
        )
        panel.legend(
            handles=[Line2D([0, 1], [0, 0], color=c) for c in colors],
            labels=list(neighbors),
            loc="outside upper center",
            frameon=False,
            ncols=min(5, len(neighbors)),
            fontsize="small",
            borderpad=0,
            labelspacing=0.25,
            handlelength=1.0,
            handletextpad=0.4,
            borderaxespad=0.0,
            columnspacing=1.0,
        )
        ax.axis("off")


class NeighborDistances(MixtureComponentPlot):
    kind = "block"
    width = 2
    height = 2

    def __init__(self, count=5, cmap="plasma", dist_kind=None):
        self.count = count
        self.cmap = plt.get_cmap(cmap)
        self.dist_kind = dist_kind

    def compute(self, mix_data: MixtureVisData, unit_id: int):
        _, neighbors = mix_data.friends(unit_id, count=self.count)
        dk, d = mix_data.distances(neighbors, self.dist_kind)
        return d, dk, neighbors

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        d, dk, neighbors = self.compute(mix_data, unit_id)
        distance_matrix_dendro(
            panel,
            d,
            unit_ids=neighbors,
            dendrogram_linkage=None,
            show_unit_labels=True,
            vmax=mix_data.tmm.p.split_max_distance,
            image_cmap=self.cmap,
            show_values=True,
            with_colorbar=False,
        )
        panel.suptitle(f"{dk} dists", fontsize="small")


class NeighborQDAPlot(MixtureComponentPlot):
    kind = "neighbors"

    def __init__(
        self,
        count=5,
        log=False,
        ncols=1,
        kind="kde" if HAVE_KDEPY else "hist",
        kde_bin=1.0,
    ):
        super().__init__()
        self.count = count
        self.log = log
        self.ncols = ncols
        self.width = 1.5 * ncols
        self.height = 1.5 * count
        self.kind = kind
        self.kde_bin = kde_bin

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        _, neighbors = mix_data.friends(unit_id, count=self.count)
        neighbors = neighbors[neighbors != unit_id][::-1]
        colors = np.array(glasbey1024)[neighbors % len(glasbey1024)]
        empty = np.array([], dtype=int)

        axes = panel.subplots(
            squeeze=False,
            nrows=int(np.ceil(len(neighbors) / self.ncols)),
            ncols=self.ncols,
            gridspec_kw=dict(hspace=0.0, wspace=0.0),
        )
        for ax, nid, color in zip(axes.flat, neighbors, colors, strict=False):
            ious = {}
            covs = {}
            dlls = {}
            ls = []
            for split, linestyle in zip(["full", "eval"], "-:", strict=False):
                if split == "full":
                    ssco = mix_data.full_scores
                    in_unit_id = mix_data.full_inunits[int(unit_id)]
                    in_nid = mix_data.full_inunits[int(nid)]
                elif split == "eval":
                    ssco = mix_data.eval_scores
                    in_nid = mix_data.eval_inunits.get(int(nid), empty)
                    in_unit_id = mix_data.eval_inunits.get(int(unit_id), empty)
                else:
                    panic(split)

                na = in_unit_id.size
                nb = in_nid.size

                in_pair = np.concatenate([in_unit_id, in_nid])
                cand = ssco.candidates[in_pair].numpy(force=True)
                ll = ssco.log_liks[in_pair].numpy(force=True)

                my_mask = cand == unit_id
                nid_mask = cand == nid

                overlap = np.logical_and(nid_mask.any(1), my_mask.any(1))
                count = overlap.sum()
                iou = count / in_pair.shape[0]
                cov = min(overlap[:na].sum() / na, overlap[na:].sum() / nb)
                ious[split] = "iou=" + f"{iou:.2f}".lstrip("0")
                covs[split] = "cov=" + f"{cov:.2f}".lstrip("0")
                if not count:
                    continue

                _, my_ix = np.nonzero(my_mask[overlap])
                my_ll = np.take_along_axis(ll[overlap], my_ix[:, None], axis=1)[:, 0]
                _, their_ix = np.nonzero(nid_mask[overlap])
                their_ll = np.take_along_axis(ll[overlap], their_ix[:, None], axis=1)[
                    :, 0
                ]
                dlls[split] = my_ll - their_ll
                ls.append(linestyle)

            ax.axvline(0, color="k", lw=0.8)
            ax.grid()

            iout = f"{nid}:" + " ".join(f"{k}:{v}" for k, v in ious.items())
            covt = f"{nid}:" + " ".join(f"{k}:{v}" for k, v in covs.items())

            if len(dlls) < 2:
                ax.set_title(f"{iout}\n{covt}", fontsize="small")
                continue
            hstats = {}
            kstats = {}
            if self.kind == "hist":
                ax.hist(
                    dlls.values(),
                    label=dlls.keys(),
                    bins=32,
                    color=[color] * len(ls),
                    histtype="step",
                    log=self.log,
                    density=True,
                    linestyle=ls,
                )
            elif self.kind == "kde":
                from KDEpy import FFTKDE

                made_one = False
                messages = []
                for (label, dll), linestyle in zip(dlls.items(), ls, strict=False):
                    bines, bincs = centered_bins(dll)
                    if not bincs.size:
                        continue
                    hist, _ = np.histogram(dll, bins=bines)
                    hist = hist.astype(np.float64) / hist.sum()
                    ax.stairs(
                        hist, edges=bines, linestyle=linestyle, color="k", zorder=10
                    )
                    made_one = True
                    hsa, hsb = bimod_stats(hist)
                    hstats[label] = f"a:{fstr(hsa)}, b:{fstr(hsb)}"
                    try:
                        kdest = FFTKDE(bw="ISJ").fit(dll)
                    except ValueError as e:
                        messages.append(f"{label} fail, n={len(dll)}: {str(e)[:10]}.")
                        continue
                    kde = cast(np.ndarray, kdest.evaluate(bincs))
                    kde /= kde.sum()
                    ksa, ksb = bimod_stats(kde)
                    kstats[label] = f"a:{fstr(ksa)}, b:{fstr(ksb)}"
                    if not np.isfinite(kde).all():
                        messages.append(f"{label} nan, n={len(dll)}")
                    else:
                        ax.step(
                            y=kde, x=bincs, linestyle=linestyle, color=color, zorder=11
                        )
                if messages:
                    ax.text(
                        0.9,
                        0.1,
                        "\n".join(messages),
                        fontsize="small",
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                    )
                if made_one and self.log:
                    ax.semilogy()

            hstatt = "H:" + " ".join(f"{k}:{v}" for k, v in hstats.items())
            kstatt = "K:" + " ".join(f"{k}:{v}" for k, v in kstats.items())
            ax.set_title(f"{iout}\n{covt}\n{hstatt}\n{kstatt}", fontsize="small")

        for ax in axes.flat[len(neighbors) :]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel("density")
        for ax in axes[-1]:
            ax.set_xlabel("my ll - their ll")


class DemolishView(MixtureComponentPlot):
    kind = "block"
    width = 2
    height = 0.5

    def compute(self, mix_data: MixtureVisData, unit_id: int):
        _, group, _ = _get_my_merge_group(mix_data, unit_id)
        group_res = evaluate_group_demolitions(
            mm=mix_data.tmm,
            group=group,
            mean_train_resp=mix_data.mean_train_resp,
            mean_eval_resp=mix_data.mean_eval_resp,
            train_scores=mix_data.train_scores,
            eval_scores=mix_data.eval_scores,
            train_data=mix_data.train_data,
            eval_data=mix_data.val_data,  # type: ignore
        )
        return group_res

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        demo_res = self.compute(mix_data, unit_id)

        ax = panel.subplots()
        ax.axis("off")

        us = ",".join([str(uu.item()) for uu in demo_res.unit_ids.cpu()])
        ims = f"imp={demo_res.improvement}"
        if demo_res.demolished is None:
            ds = "no"
        else:
            ds = ",".join([str(uu.item())[:1] for uu in demo_res.demolished.cpu()])
        msg = f"units: {us}\n{ims}\ndemo: {ds}"

        ax.text(
            0.5,
            0.5,
            msg,
            ha="center",
            va="center",
            fontsize="small",
            transform=ax.transAxes,
        )


class MergeView(MixtureComponentPlot):
    kind = "block"
    width = 2
    height = 2.5

    def compute(self, mix_data: MixtureVisData, unit_id: int):
        _, group, D = _get_my_merge_group(mix_data, unit_id)

        # get pair mask
        group = torch.asarray(group)
        pair_mask = torch.asarray(D < mix_data.tmm.p.merge_max_distance)

        # this is already done in group_units.
        # restrict my merge such that units which don't overlap at all aren't
        # considered. to trim search, but also because bad solutions can
        # occur in that case.
        lut = mix_data.tmm.lut
        un_adj = (lut.b.lut[group] < lut.b.unit_ids.shape[0]).float()
        uu_adj = un_adj @ un_adj.T > 0
        pair_mask = pair_mask.logical_and_(uu_adj.to(pair_mask))

        # run it
        if group.numel() <= 1:
            group_res = None
        else:
            [(_, group_res)] = mix_data.tmm.propose_and_check_merges(
                mix_data.model_selection_context(), [(group, pair_mask)], debug=True
            )

        return group, D, pair_mask, group_res

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        neighbors, dist, pair_mask, group_res = self.compute(mix_data, unit_id)
        panel_mask, panel_info = panel.subfigures(nrows=2, height_ratios=[2, 0.5])
        distance_matrix_dendro(
            panel_mask,
            pair_mask,
            show_values_from=dist,
            unit_ids=neighbors,
            dendrogram_linkage=None,
            show_unit_labels=True,
            image_cmap="RdGy_r",
            show_values=True,
            with_colorbar=False,
            value_color="w",
        )
        ax_info = panel_info.subplots()
        ax_info.axis("off")
        if group_res is None:
            msg = "bail"
        else:
            propstr = ",".join(f"{p:0.2f}" for p in group_res.sub_proportions.cpu())
            msg = (
                f"part: {group_res.grouping.group_ids.tolist()}\n"
                f"imp: {group_res.improvement:.3f}\n"
                f"props: {propstr}"
            )
        ax_info.text(
            0.2, 0.5, msg, fontsize="small", va="center", transform=ax_info.transAxes
        )
        panel.suptitle("merge pair mask", fontsize="small")


class MeanView(MixtureComponentPlot):
    def __init__(
        self,
        n_waveforms_show=128,
        alpha=0.25,
        show_zero=True,
        mini=False,
        mini_rad=41.0,
    ):
        self.n_waveforms_show = n_waveforms_show
        self.alpha = alpha
        self.show_zero = show_zero
        self.mini = mini
        self.mini_rad = mini_rad
        if mini:
            self.kind = "tall"
            self.width = 2.5
            self.height = 2
        else:
            self.kind = "bigblock"
            self.width = 3
            self.height = 4

    def compute(self, mix_data: MixtureVisData, unit_id: int):
        mean = mix_data.tmm.b.means[unit_id]
        mean_recon = mix_data.reconstruct_flat(mean)
        mean_recon = mean_recon.reshape(1, -1, mix_data.tmm.neighb_cov.n_channels)
        _inu_train, wchans, _features, waveforms = mix_data.random_train_waveforms(
            unit_id=unit_id, count=self.n_waveforms_show
        )
        if self.mini:
            targchans = mix_data.chans_in_radius(unit_id, radius=self.mini_rad)
            wchans = torch.asarray(wchans).to(targchans)
            vchans = torch.isin(wchans, targchans)
            vii, vcc = vchans.cpu().nonzero(as_tuple=True)
            wchans = wchans[vii, vcc].cpu()
            waveforms = waveforms[vii, :, vcc]
            wchans = wchans[:, None]
            assert wchans.ndim == 2
            waveforms = waveforms[:, :, None]
            assert waveforms.ndim == 3
        maa = np.nanmax(np.abs(waveforms)).item()
        return waveforms, wchans, mean_recon, maa

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        waveforms, wchans, mean_recon, maa = self.compute(mix_data, unit_id)

        ax = panel.subplots()
        ax.axis("off")
        _lines, pchans = geomplot(
            waveforms=waveforms,
            channels=wchans,
            color="k",
            alpha=self.alpha,
            ax=ax,
            max_abs_amp=maa,
            geom=mix_data.tmm.neighb_cov.b.prgeom.numpy(force=True),
            show_zero=self.show_zero,
            linewidth=0.5,
            return_chans=True,
            trough_offset=22,
        )
        pchans = np.array(list(pchans))
        geomplot(
            waveforms=mean_recon[:, :, pchans],
            channels=pchans[None],
            max_abs_amp=maa,
            geom=mix_data.tmm.neighb_cov.b.prgeom.numpy(force=True),
            color=glasbey1024[unit_id % len(glasbey1024)],
            ax=ax,
            show_zero=False,
            annotate_z=True,
            show_trough=False,
        )


class CovarianceView(MixtureComponentPlot):
    kind = "bigblock"
    width = 3
    height = 3

    def __init__(
        self,
        n_waveforms_show=128,
        neigs=16,
        cov_vert=False,
        reference_cov="interp",
        min_chan_count=0,
    ):
        self.n_waveforms_show = n_waveforms_show
        self.colors = dict(emp="k", interp="gray", noise="r", signal="g", model="b")
        self.neigs = neigs
        self.cov_vert = cov_vert
        self.reference_cov = reference_cov
        self.min_chan_count = min_chan_count

    def compute(
        self, mix_data: MixtureVisData, unit_id: int, channels: np.ndarray | None = None
    ):
        # load data
        inu_train, wchans, features, _waveforms = mix_data.random_train_waveforms(
            unit_id=unit_id, count=self.n_waveforms_show
        )

        # pick channels and put data there
        chan_set, chan_counts = torch.asarray(wchans).unique(return_counts=True)
        chan_set = chan_set.to(device=mix_data.tmm.b.means.device)
        chan_set = chan_set[chan_set < mix_data.tmm.neighb_cov.n_channels]
        features = features.reshape(
            features.shape[0], -1, mix_data.tmm.neighb_cov.max_nc_obs
        )
        features = torch.asarray(features)

        if channels is None:
            target_chans = chan_set.cpu()
        else:
            target_chans = torch.asarray(channels).cpu()

        # -- with nans
        feat_nan = features.new_full(
            (*features.shape[:2], mix_data.tmm.neighb_cov.n_channels + 1), torch.nan
        )
        ix = torch.asarray(wchans)
        ix = ix[:, None, :].broadcast_to(features.shape)
        feat_nan.scatter_(
            dim=2,
            index=ix,
            src=features,
        )
        feat_nan = feat_nan[:, :, target_chans]
        feat_nan = feat_nan.view(feat_nan.shape[0], -1)
        # -- with interp
        assert mix_data.tmm.erp is not None
        feat_interp = mix_data.tmm.erp.interp_to_chans(
            waveforms=features.to(mix_data.tmm.b.means),
            neighborhood_ids=mix_data.train_data.stable_neighb_ids[inu_train],
            target_channels=target_chans,
            mean=mix_data.tmm.b.means[unit_id],
        )
        feat_interp = feat_interp.view(feat_interp.shape[0], -1)

        # empirical covariance
        mean_nan = torch.nanmean(feat_nan, dim=0)
        feat_nan -= mean_nan
        cov_nan = cast(torch.Tensor, spiketorch.nancov(feat_nan, correction=0))

        # interp covariance
        cov_interp = torch.cov(feat_interp.T)

        # noise covariance
        assert mix_data.tmm.noise is not None
        noise = mix_data.tmm.noise
        cov_noise = torch.kron(
            noise.b.temporal_cov, noise.b.spatial_cov[target_chans][:, target_chans]
        )
        assert cov_noise.shape == cov_interp.shape

        # signal covariance
        if mix_data.tmm.signal_rank:
            basis = mix_data.tmm.b.bases[unit_id]
            basis = basis.view(
                mix_data.tmm.signal_rank, -1, mix_data.tmm.neighb_cov.n_channels
            )
            basis = basis[:, :, target_chans].view(mix_data.tmm.signal_rank, -1)
            cov_signal = basis.T @ basis
            assert cov_signal.shape == cov_noise.shape
        else:
            cov_signal = torch.zeros_like(cov_noise)

        # model covariance
        cov_model = cov_noise + cov_signal

        # np-ify
        cov_nan = cov_nan.numpy(force=True)
        cov_interp = cov_interp.numpy(force=True)
        cov_noise = cov_noise.numpy(force=True)
        cov_signal = cov_signal.numpy(force=True)
        cov_model = cov_model.numpy(force=True)

        if channels is None and self.min_chan_count:
            (ckeep,) = (chan_counts >= self.min_chan_count).nonzero(as_tuple=True)
            cov_nan = cov_nan[ckeep][:, ckeep]
            cov_interp = cov_interp[ckeep][:, ckeep]
            cov_noise = cov_noise[ckeep][:, ckeep]
            cov_signal = cov_signal[ckeep][:, ckeep]
            cov_model = cov_model[ckeep][:, ckeep]

        # spectra: empirical, noise, sginal, model
        ev_nan = np.linalg.eigvalsh(cov_nan)[::-1]
        ev_interp = np.linalg.eigvalsh(cov_interp)[::-1]
        ev_noise = np.linalg.eigvalsh(cov_noise)[::-1]
        ev_signal = np.linalg.eigvalsh(cov_signal)[::-1]
        ev_model = np.linalg.eigvalsh(cov_model)[::-1]

        return {
            "emp": (cov_nan, ev_nan),
            "interp": (cov_interp, ev_interp),
            "noise": (cov_noise, ev_noise),
            "signal": (cov_signal, ev_signal),
            "model": (cov_model, ev_model),
        }

    def draw(self, panel, mix_data: MixtureVisData, unit_id: int):
        stats = self.compute(mix_data, unit_id)
        cov_emp = stats[self.reference_cov][0]
        vm = np.percentile(np.abs(cov_emp), 98)

        toph = 2 + int(self.cov_vert)
        top, bottom = panel.subfigures(nrows=2, height_ratios=[toph, 1])
        if self.cov_vert:
            axes_top = top.subplots(ncols=2, nrows=len(stats))
        else:
            axes_top = top.subplots(ncols=len(stats), nrows=2)
            axes_top = axes_top.T
        ax_bottom = bottom.subplots()

        cov_kw = dict(
            aspect=1.0, interpolation="none", vmin=-vm, vmax=vm, cmap="seismic"
        )
        res_kw = cov_kw | dict(vmin=-vm, vmax=vm)

        for row_top, (name, (cov, ev)) in zip(axes_top, stats.items(), strict=False):
            c = self.colors[name]
            if self.cov_vert:
                row_top[0].set_ylabel(name, color=c)
            else:
                row_top[0].set_title(name, color=c, fontsize=6)
            ima = row_top[0].imshow(cov, **cov_kw)
            imb = row_top[1].imshow(cov_emp - cov, **res_kw)
            ax_bottom.plot(ev[: self.neigs], color=c, label=name)
        if not self.cov_vert:
            plt.colorbar(ima, ax=row_top[0], shrink=0.3)  # type: ignore
            plt.colorbar(imb, ax=row_top[1], shrink=0.3)  # type: ignore

        if self.cov_vert:
            axes_top[0, 0].set_title("cov", fontsize="small")
            axes_top[0, 1].set_title(
                f"{self.reference_cov} - cov",
                fontsize="small",
                color=self.colors[self.reference_cov],
            )
        else:
            axes_top[0, 0].set_ylabel("cov", fontsize="small")
            axes_top[0, 1].set_ylabel(
                f"{self.reference_cov} - cov",
                fontsize="small",
                color=self.colors[self.reference_cov],
            )
        for ax in axes_top.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        ax_bottom.grid(which="both")
        ax_bottom.legend(
            borderpad=0.1,
            borderaxespad=0.1,
            handletextpad=0.3,
            handlelength=1.0,
            loc="upper right",
            ncols=2,
        )


class SplitView(MixtureComponentPlot):
    kind = "tall"
    width = 2.5
    height = 7.5

    def __init__(
        self,
        colors=("r", "g", "b", "darkorange", "darkviolet", "mediumturquoise"),
        bail_color="k",
        vis_radius=50.0,
        dist_cmap="plasma",
        manual_group=None,
        keep_original_components=False,
        fix_responsibilities=None,
    ):
        self.colors = np.array(colors)
        self.bail_color = bail_color
        self.vis_radius = vis_radius
        self.dist_cmap = plt.get_cmap(dist_cmap)
        self.manual_group = manual_group
        self.keep_original_components = keep_original_components
        self.fix_responsibilities = fix_responsibilities

    def compute(
        self, mix_data: MixtureVisData, unit_id: int, split_res=None, debug_info=None
    ):
        # my group...
        if self.manual_group is not None:
            group = torch.tensor(self.manual_group)
        elif mix_data.tmm.p.split_friend_distance:
            groupsize = max(1, mix_data.tmm.p.split_k - 1) - 1
            _, friends = mix_data.friends(unit_id, count=groupsize, me_last=False)
            friends = torch.as_tensor(friends)
            D = mix_data.inf_diag_unit_distance_matrix[friends][:, friends].clone()
            D.fill_diagonal_(0.0)
            pd = D.numpy()[np.triu_indices(D.shape[0], k=1)]
            np.nan_to_num(pd, copy=False, posinf=1000.0)
            Z = linkage(pd, method="complete")
            fcl = fcluster(
                Z, mix_data.tmm.p.split_friend_distance, criterion="distance"
            )
            group = torch.as_tensor(friends[fcl == fcl[0]])
        else:
            group = torch.tensor([unit_id])

        if debug_info is None:
            ctx = mix_data.model_selection_context()
            proposal, debug_info = mix_data.tmm.propose_split(
                ctx,
                group,
                debug=True,
                keep_original_components=self.keep_original_components,
            )
            if proposal is not None:
                [(split_res, debug_info)] = mix_data.tmm.check_splits(
                    ctx,
                    [proposal],
                    debug=True,
                    fix_responsibilities=self.fix_responsibilities,
                )
        else:
            if split_res is not None:
                assert torch.equal(split_res.unit_ids, group)

        assert debug_info is not None
        if debug_info.split_data is not None:
            orig_labels = mix_data.train_labels[debug_info.split_data.indices.cpu()]
        else:
            orig_labels = None

        if debug_info.split_data is not None:
            n_spikes = debug_info.split_data.N
        else:
            n_spikes = 0

        # compute colors by kmeans label
        if debug_info.kmeans_responsibilities is not None:
            assert debug_info.kmeans_responsibilities.shape[0] == n_spikes
            kmeans_labels = debug_info.kmeans_responsibilities.argmax(dim=1)
            kmeans_labels = kmeans_labels.cpu()
            colors = self.colors[kmeans_labels]
        else:
            kmeans_labels = torch.zeros(n_spikes, dtype=torch.long)
            colors = np.broadcast_to(np.array([self.bail_color]), (n_spikes,))

        # compute channels by kmeans label
        have_kmeans = debug_info.kmeans_responsibilities is not None
        if have_kmeans:
            assert debug_info.split_data is not None
            chans_by_km = {}
            for ll in kmeans_labels.unique():
                neighbs_l = debug_info.split_data.stable_neighb_ids[kmeans_labels == ll]
                chans_l = mix_data.tmm.neighb_cov.b.obs_ix[neighbs_l]
                chans_l = chans_l[chans_l < mix_data.tmm.neighb_cov.n_channels]
                chans_by_km[ll.item()] = chans_l.numpy(force=True)
        else:
            chans_by_km = None

        # compute amplitudes
        if debug_info.split_data is not None:
            x = debug_info.split_data.x()
            assert x is not None
            x = x.view(n_spikes, -1, mix_data.tmm.neighb_cov.max_nc_obs)
            t = mix_data.train_times[debug_info.split_data.indices.cpu()]
            amps = x.square().sum(dim=1).amax(dim=1).sqrt_().numpy(force=True)
        else:
            t = amps = None

        # compute pca embedding of kmeans_x
        # TODO: also embed split_model means and maybe final model?
        if debug_info.kmeans_x is not None:
            assert debug_info.kmeans_x.shape[0] == n_spikes
            assert debug_info.kmeans_chans is not None
            kmean = debug_info.kmeans_x.mean(0)
            loadings, components, *_ = spiketorch.svd_lowrank_helper(
                x=debug_info.kmeans_x,
                rank=2,
                with_loadings=True,
                M=kmean[None].broadcast_to(debug_info.kmeans_x.shape),
            )
            assert loadings is not None
            del components
            loadings = loadings.numpy(force=True)
        else:
            loadings = None

        # distances
        if debug_info.split_model is not None:
            dists = debug_info.split_model.unit_distance_matrix()
            dists = dists.numpy(force=True)
        else:
            dists = None

        # mean reconstructions near my main channel
        mean_chans = mix_data.chans_in_radius(unit_id, radius=self.vis_radius)
        if debug_info.split_model is not None:
            means = debug_info.split_model.b.means
            means = means.view(means.shape[0], -1, mix_data.tmm.neighb_cov.n_channels)
            means = means[:, :, mean_chans]
            means = means.view(means.shape[0], -1)
            means = mix_data.reconstruct_flat(means)
        else:
            means = None

        # compute text info
        txt = f"{_bold('ids')}: {group.cpu().tolist()} "
        if debug_info.bailed:
            txt += f"bail: {debug_info.bail_reason}\n"
        if debug_info.merge_res is not None:
            pstr = ",".join(map(str, debug_info.merge_res.grouping.group_ids.tolist()))
            txt += (
                f"{_bold('part')}: {pstr} "
                f"{_bold('imp')}: {debug_info.merge_res.improvement:.3f}\n"
            )
        else:
            txt += "no allowed partitions\n"
        if debug_info.split_model is not None:
            sprops = debug_info.split_model.b.log_proportions.cpu()
            sprops = (
                sprops - mix_data.tmm.b.log_proportions[group].logsumexp(dim=0).cpu()
            )
            propstr = "+".join(f"{p:0.2f}" for p in sprops.exp())
            txt += f"kmprops: {propstr}={sprops.exp().sum():.2f}\n"
        if debug_info.merge_res is not None:
            mresprops = debug_info.merge_res.sub_proportions
            propstr = "+".join(f"{p:0.2f}" for p in mresprops)
            txt += f"mresprops: {propstr}={mresprops.sum():.2f}\n"
        if debug_info.kmeans_responsibilities is not None:
            kcountstr = ",".join(
                str(p.item()) for p in kmeans_labels.unique(return_counts=True)[1]
            )
            txt += f"kmeans counts: {kcountstr}\n"
        if split_res is not None:
            propstr = "+".join(f"{p:0.3f}" for p in split_res.sub_proportions.cpu())
            countstr = ",".join(
                str(p.item())
                for p in split_res.train_assignments.unique(return_counts=True)[1]
            )
            txt += f"props: {propstr}={split_res.sub_proportions.cpu().sum():.2f}\n"
            txt += f"counts: {countstr}\n"
        if orig_labels is not None and group.numel() > 1 and have_kmeans:
            cstrs = []
            for uid in group.tolist():
                myl = kmeans_labels[orig_labels == uid]
                uu, cc = myl.unique(return_counts=True)
                cc = ",".join(
                    f"{int(uuu)}:{int(ccc)}" for uuu, ccc in zip(uu, cc, strict=False)
                )
                cstrs.append(f"{uid}->[{cc}]")
            cstr = "orig->km: " + "\n      ".join(cstrs)
            txt += cstr + "\n"
        if orig_labels is not None and group.numel() > 1 and split_res is not None:
            cstrs = []
            for uid in group.tolist():
                myl = split_res.train_assignments[orig_labels == uid]
                uu, cc = myl.unique(return_counts=True)
                cc = ",".join(
                    f"{int(uuu)}:{int(ccc)}" for uuu, ccc in zip(uu, cc, strict=False)
                )
                cstrs.append(f"{uid}->[{cc}]")
            cstr = "orig->sp: " + "\n      ".join(cstrs)
            txt += cstr + "\n"

            cstrs = []
            for uid in range(split_res.n_split):
                myl = orig_labels[split_res.train_assignments.cpu() == uid]
                uu, cc = np.unique(myl, return_counts=True)
                cc = ",".join(
                    f"{int(uuu)}:{int(ccc)}" for uuu, ccc in zip(uu, cc, strict=False)
                )
                cstrs.append(f"{uid}->[{cc}]")
            cstr = "sp->orig " + "\n      ".join(cstrs)
            txt += cstr + "\n"
        txt = txt.rstrip()

        if debug_info.split_data is not None:
            split_inds = debug_info.split_data.indices.cpu()
        else:
            split_inds = None

        return (
            txt,
            colors,
            t,
            amps,
            loadings,
            dists,
            means,
            mean_chans,
            chans_by_km,
            split_inds,
        )

    def draw(
        self,
        panel,
        mix_data: MixtureVisData,
        unit_id: int,
        *,
        split_res=None,
        debug_info=None,
    ):
        c = self.compute(mix_data, unit_id, split_res=split_res, debug_info=debug_info)
        (
            txt,
            colors,
            t,
            amps,
            loadings,
            dists,
            means,
            mean_chans,
            chans_by_km,
            _split_inds,
        ) = c

        # layout
        amp_info_row, mean_row, dist_pc_row = panel.subfigures(
            nrows=3, height_ratios=[1, 1, 1.5]
        )
        ax_amp, ax_info = amp_info_row.subplots(ncols=2)
        ax_mean = mean_row.subplots()
        fig_dist_chans, fig_pc = dist_pc_row.subfigures(ncols=2)
        ax_pc = fig_pc.subplots()
        fig_dist, fig_chans = fig_dist_chans.subfigures(nrows=2, height_ratios=[3, 2])
        ax_chans = fig_chans.subplots()

        # unit dist matrix / pair mask
        if dists is not None:
            dists_inf = dists.copy()
            dists_inf[dists > mix_data.tmm.p.split_max_distance] = np.inf
            distance_matrix_dendro(
                panel=fig_dist,
                distances=dists_inf,
                show_values_from=dists,
                show_unit_labels=True,
                vmax=mix_data.tmm.p.split_max_distance,
                image_cmap=self.dist_cmap,
                show_values=True,
                label_colors=self.colors,
                with_colorbar=False,
            )
        else:
            ax_dist = fig_dist.subplots()
            ax_dist.axis("off")
            ax_dist.text(0, 0, "no dists", fontsize=5)

        if chans_by_km is not None:
            low = min(c.min().item() for c in chans_by_km.values())
            hi = max(c.max().item() for c in chans_by_km.values())
            bins = np.arange(low - 0.5, hi + 0.6, step=1.0)
            ax_chans.hist(
                list(chans_by_km.values()),
                stacked=True,
                color=self.colors[list(chans_by_km.keys())],
                bins=bins,
            )

        # merge res text info
        ax_info.axis("off")
        ax_info.text(
            0.2,
            0.5,
            txt,
            fontsize="small",
            va="center",
            transform=ax_info.transAxes,
        )

        # pc scatter
        if loadings is not None:
            ax_pc.scatter(*loadings.T, c=colors, s=5, alpha=0.5)
            ax_pc.grid()
        else:
            ax_pc.axis("off")
            ax_pc.text(0, 0, "no kmeans pca", fontsize=5)

        # recon mean view
        ax_mean.axis("off")
        if means is not None:
            chans = mean_chans[None].broadcast_to(len(means), *mean_chans.shape)
            geomplot(
                waveforms=means,
                channels=chans.numpy(force=True),
                geom=mix_data.prgeom,
                show_zero=False,
                colors=self.colors[: len(means)],
                zlim=None,
                ax=ax_mean,
                subar=True,
                annotate_z=True,
                trough_offset=22,
            )
        else:
            ax_mean.text(0, 0, "no subunit means", fontsize=5)

        # amp view
        if amps is not None:
            ax_amp.scatter(t, amps, c=colors, s=5, lw=0, alpha=0.5)
            ax_amp.grid()
            ax_amp.set_xlabel("t (s)")
            ax_amp.set_ylabel("feat maxchan norm")
        else:
            ax_amp.axis("off")
            ax_amp.text(0, 0, "no amps", fontsize=5)
        panel.suptitle("split result vis")


def default_mixture_plots():
    return (
        TextInfo(),
        ISIHistogram(),
        ChansHeatmap(),
        LikelihoodsView(),
        NeighborQDAPlot(),
        NeighborMeans(),
        NeighborDistances(),
        MergeView(),
        DemolishView(),
        MeanView(),
        CovarianceView(),
        SplitView(),
    )


def fit_mixture_and_visualize_all_components(
    *,
    sorting: DARTsortSorting,
    motion,
    refinement_cfg: RefinementConfig = default_refinement_cfg,
    computation_cfg: ComputationConfig | None = None,
    save_folder: str | Path,
    plots=default_mixture_plots,
    max_height=9,
    figsize=(17, 10),
    hspace=0.01,
    dpi=200,
    image_ext="png",
    n_jobs=0,
    show_progress=True,
    overwrite=False,
    unit_ids=None,
    n_units=None,
    seed=0,
    **other_global_params,
):
    computation_cfg = ensure_computation_config(computation_cfg)
    save_folder = ensure_path(save_folder)
    if unit_ids is None:
        unit_ids = sorting.unit_ids
    if n_units is not None and n_units < len(unit_ids):
        rg = np.random.default_rng(seed)
        unit_ids = rg.choice(unit_ids, size=n_units, replace=False)
    if not overwrite and all_summaries_done(unit_ids, save_folder, ext=image_ext):
        return
    mix_data = fit_mixture_for_vis(
        sorting=sorting,
        motion=motion,
        refinement_cfg=refinement_cfg,
        computation_cfg=computation_cfg,
    )
    return make_mixture_summaries(
        mix_data=mix_data,
        save_folder=save_folder,
        plots=plots,
        max_height=max_height,
        figsize=figsize,
        hspace=hspace,
        dpi=dpi,
        image_ext=image_ext,
        n_jobs=n_jobs,
        show_progress=show_progress,
        overwrite=overwrite,
        unit_ids=unit_ids,
        n_units=n_units,
        seed=seed,
        **other_global_params,
    )


def fit_mixture_for_vis(
    *,
    sorting: DARTsortSorting,
    motion,
    clustering_features_cfg: ClusteringFeaturesConfig = default_clustering_features_cfg,
    refinement_cfg: RefinementConfig = default_refinement_cfg,
    computation_cfg: ComputationConfig | None = None,
    em: bool = True,
    split: bool = False,
    merge: bool = False,
    both: bool = False,
) -> MixtureVisData:
    # run model to convergence and soft assign train/full sets
    mix_data = instantiate_and_bootstrap_tmm(
        sorting=sorting,
        motion=motion,
        clustering_features_cfg=clustering_features_cfg,
        stable_features=None,
        refinement_cfg=refinement_cfg,
        computation_cfg=computation_cfg,
    )
    assert mix_data.full_data is not None
    if em or split or merge or both:
        mix_data.tmm.em(mix_data.train_data)
    for _ in range(max(int(split), int(both))):
        run_split(
            mix_data.tmm,
            train_data=mix_data.train_data,
            val_data=mix_data.val_data,
            prog_level=1,
        )
        mix_data.tmm.em(mix_data.train_data)
    if merge or both:
        run_merge(mix_data.tmm, mix_data.train_data, mix_data.val_data, prog_level=1)
        mix_data.tmm.em(mix_data.train_data)

    return mixture_vis_data(mix_data=mix_data, sorting=sorting, motion=motion)


def mixture_vis_data(
    *, mix_data: MixtureModelAndDatasets, sorting: DARTsortSorting, motion
) -> MixtureVisData:
    assert mix_data.full_data is not None
    train_scores = mix_data.tmm.soft_assign(
        data=mix_data.train_data,
        needs_bootstrap=False,
        full_proposal_view=True,
    )
    train_labels = labels_from_scores_(train_scores)
    mean_train_resp = mean_responsibilities(
        scores=train_scores, n_units=mix_data.tmm.n_units
    )
    full_scores = mix_data.tmm.soft_assign(
        data=mix_data.full_data,
        needs_bootstrap=False,
        full_proposal_view=True,
    )
    full_labels = labels_from_scores(full_scores)
    if mix_data.val_data is None:
        eval_scores = train_scores
        eval_labels = train_labels
        mean_eval_resp = mean_train_resp
    else:
        eval_scores = mix_data.tmm.soft_assign(
            data=mix_data.val_data,
            needs_bootstrap=False,
            full_proposal_view=True,
        )
        eval_labels = labels_from_scores_(eval_scores)
        mean_eval_resp = mean_responsibilities(
            scores=eval_scores, n_units=mix_data.tmm.n_units
        )

    dists = mix_data.tmm.unit_distance_matrix().cpu().clone()
    dists.diagonal().fill_(torch.inf)

    tpca = get_tpca(sorting)
    assert tpca is not None
    assert isinstance(tpca, TemporalPCA)
    if isinstance(mix_data.train_ixs, slice):
        assert mix_data.train_ixs == slice(None)
        assert train_labels.shape == full_labels.shape
        train_ixs = np.arange(train_labels.shape[0])
    else:
        train_ixs = mix_data.train_ixs.numpy(force=True)

    assert not isinstance(mix_data.val_ixs, slice)
    if isinstance(mix_data.val_ixs, torch.Tensor):
        val_ixs = mix_data.val_ixs.numpy(force=True)
    else:
        val_ixs = None

    times_s = sorting.times_seconds

    return MixtureVisData(
        tmm=mix_data.tmm,  # ty: ignore[invalid-argument-type]
        train_data=mix_data.train_data,
        val_data=mix_data.val_data,
        full_data=mix_data.full_data,
        sorting=sorting,
        motion=motion,
        train_scores=train_scores,
        full_scores=full_scores,
        eval_scores=eval_scores,
        mean_train_resp=mean_train_resp,
        mean_eval_resp=mean_eval_resp,
        train_times=times_s[mix_data.train_ixs],
        train_ixs=train_ixs,
        val_ixs=val_ixs,
        train_labels=train_labels.numpy(force=True),
        eval_labels=eval_labels,
        full_labels=full_labels,
        eval_inunits=sparsify_labels(eval_labels.numpy(force=True)),
        full_inunits=sparsify_labels(full_labels),
        tpca=tpca,
        inf_diag_unit_distance_matrix=dists,
        prgeom=mix_data.tmm.neighb_cov.b.prgeom.numpy(force=True),
        distance_cache={},
    )


def make_mixture_component_summary(
    mix_data: MixtureVisData,
    unit_id: int,
    plots=default_mixture_plots,
    max_height=9,
    figsize=(19, 10),
    card_hspace=0.01,
    figure=None,
    **other_global_params,
):
    if callable(plots):
        plots = plots()
    plots = cast(Iterable[MixtureComponentPlot], plots)
    for p in plots:
        p.notify_global_params(**other_global_params)
    figure = flow_layout(
        plots,
        max_height=max_height,
        figsize=figsize,
        card_hspace=card_hspace,
        figure=figure,
        mix_data=mix_data,
        unit_id=unit_id,
    )
    return figure


def make_mixture_summaries(
    mix_data: MixtureVisData,
    save_folder: str | Path,
    plots=default_mixture_plots,
    max_height=9,
    figsize=(19, 10),
    card_hspace=0.01,
    dpi=200,
    image_ext="png",
    n_jobs=0,
    show_progress=True,
    overwrite=False,
    unit_ids=None,
    n_units=None,
    seed=0,
    **other_global_params,
):
    save_folder = ensure_path(save_folder)
    if unit_ids is None:
        unit_ids = mix_data.tmm.unit_ids.numpy(force=True).tolist()
    if n_units is not None and n_units < len(unit_ids):
        rg = np.random.default_rng(seed)
        unit_ids = rg.choice(unit_ids, size=n_units, replace=False)
    if not overwrite and all_summaries_done(unit_ids, save_folder, ext=image_ext):
        return

    save_folder.mkdir(exist_ok=True, parents=True)
    global_params = dict(**other_global_params)
    n_jobs, Executor, context = get_pool(n_jobs, cls=CloudpicklePoolExecutor)

    initargs = (
        mix_data,
        plots,
        max_height,
        figsize,
        card_hspace,
        dpi,
        save_folder,
        image_ext,
        overwrite,
        global_params,
        plt.rcParams,
    )
    # if ispar and not use_threads:
    #     initargs = (cloudpickle.dumps(initargs),)
    with Executor(
        max_workers=n_jobs,
        mp_context=context,
        initializer=_summary_init,
        initargs=initargs,
    ) as pool:
        results = pool.map(_summary_job, unit_ids)
        if show_progress:
            results = tqdm(
                results,
                desc="GMM summaries",
                smoothing=0,
                total=len(unit_ids),
            )
        for _ in results:
            pass


def all_summaries_done(unit_ids, save_folder, ext="png"):
    return save_folder.exists() and all(
        (save_folder / f"unit{unit_id:04d}.{ext}").exists() for unit_id in unit_ids
    )


class SummaryJobContext:
    def __init__(
        self,
        mix_data,
        plots,
        max_height,
        figsize,
        card_hspace,
        dpi,
        save_folder,
        image_ext,
        overwrite,
        global_params,
        rc,
    ):
        self.mix_data = mix_data
        self.plots = plots
        self.max_height = max_height
        self.figsize = figsize
        self.card_hspace = card_hspace
        self.dpi = dpi
        self.save_folder = save_folder
        self.image_ext = image_ext
        self.overwrite = overwrite
        self.global_params = global_params


_summary_job_context = None


def _summary_init(*args):
    global _summary_job_context
    _summary_job_context = SummaryJobContext(*args)


def _summary_job(unit_id):
    assert _summary_job_context is not None
    try:
        ext = _summary_job_context.image_ext
        tmp_out = _summary_job_context.save_folder / f"tmp_unit{unit_id:04d}.{ext}"
        final_out = _summary_job_context.save_folder / f"unit{unit_id:04d}.{ext}"
        if tmp_out.exists():
            tmp_out.unlink()
        if not _summary_job_context.overwrite and final_out.exists():
            return
        if _summary_job_context.overwrite and final_out.exists():
            final_out.unlink()

        fig = plt.figure(
            figsize=_summary_job_context.figsize,
            layout="constrained",
            dpi=_summary_job_context.dpi,
        )
        make_mixture_component_summary(
            _summary_job_context.mix_data,
            unit_id,
            card_hspace=_summary_job_context.card_hspace,
            plots=_summary_job_context.plots,
            max_height=_summary_job_context.max_height,
            figsize=_summary_job_context.figsize,
            figure=fig,
            **_summary_job_context.global_params,
        )

        # the save is done sort of atomically to help with the resuming and avoid
        # half-baked image files
        fig.savefig(tmp_out, dpi=_summary_job_context.dpi)
        tmp_out.rename(final_out)
        plt.close(fig)
    except Exception:
        import traceback

        print("// error in unit", unit_id)
        print(traceback.format_exc())
        raise
    finally:
        if tmp_out is not None and tmp_out.exists():
            tmp_out.unlink()


# -- lib


def _get_my_merge_group(mix_data: MixtureVisData, unit_id: int):
    # -- get actual group used during merge
    # start by getting local distance matrix D for neighbors within merge distance
    d0 = mix_data.inf_diag_unit_distance_matrix[unit_id]
    (neighbors,) = (d0 < mix_data.tmm.p.merge_max_distance).nonzero(as_tuple=True)
    me = neighbors.new_full((1,), unit_id)
    neighbors = torch.cat([neighbors, me]).sort().values
    D = mix_data.inf_diag_unit_distance_matrix[neighbors][:, neighbors].clone()
    D.nan_to_num_(posinf=1000.0)

    # find my complete linkage cluster within D
    D = D.fill_diagonal_(0.0).numpy(force=True)
    if D.shape[0] > 1:
        pd = D[np.triu_indices(D.shape[0], k=1)]
        Z = linkage(pd, method="complete")
        groups = maximal_leaf_groups(
            Z,
            distances=D,
            max_distance=mix_data.tmm.p.merge_max_distance,
            max_group_size=mix_data.tmm.p.max_group_size,
        )
        groups = [g for g in groups if unit_id in neighbors[list(g)].tolist()]
        assert len(groups) == 1
        group_ix = list(groups[0])
        group = neighbors[group_ix]
    else:
        group_ix = np.arange(neighbors.shape[0])
        group = neighbors
    del neighbors
    D = D[group_ix][:, group_ix]
    return group_ix, group, D


# -- one-offs


def vis_split_interpolation(
    mix_data: MixtureVisData,
    unit_id: int,
    erp: NeighborhoodFiller | None = None,
    whiten: bool = True,
    figscale=5,
    n_per_group=8,
    seed=0,
    layout="horz",
    overlay=True,
):
    if erp is None:
        erp = mix_data.tmm.erp
    assert erp is not None
    assert mix_data.tmm.noise is not None

    split_data = mix_data.train_data.dense_slice_by_unit(
        unit_id,
        gen=mix_data.tmm.rg,
        min_count=2 * mix_data.tmm.p.min_count,
        labels=None,
    )
    assert split_data is not None

    split_x, split_chans = interp_split_features(
        data=split_data,
        erp=erp,
        feature_rank=mix_data.tmm.noise.rank,
        min_channel_count=mix_data.tmm.p.min_channel_count,
        whiten=whiten,
    )
    kmeans_responsibilities, kmeans_x, kmeans_chans = try_kmeans(
        x=split_x,
        channels=split_chans,
        k=mix_data.tmm.p.split_k,
        gen=mix_data.tmm.rg,
        min_count=mix_data.tmm.p.min_count,
        debug=True,
    )

    n_spikes = split_data.N
    assert kmeans_x is not None
    assert kmeans_x.shape[0] == n_spikes
    assert kmeans_chans is not None
    if kmeans_responsibilities is not None:
        assert kmeans_responsibilities.shape[0] == n_spikes
        kmeans_labels = kmeans_responsibilities.argmax(dim=1)
        kmeans_labels = kmeans_labels.cpu()
    else:
        kmeans_labels = torch.zeros(n_spikes, dtype=torch.long)

    vis_ix = []
    rg = np.random.default_rng(seed)
    ulabels = kmeans_labels.unique()
    for ll in ulabels:
        (in_l,) = (kmeans_labels == ll).nonzero(as_tuple=True)
        in_l = in_l.numpy(force=True)
        if in_l.size > n_per_group:
            in_l = rg.choice(in_l, size=n_per_group, replace=False)
        vis_ix.append(in_l)

    # interpolated waveforms
    interp_wfs = []
    for vix in vis_ix:
        f = kmeans_x[vix].reshape(len(vix), -1)
        f = mix_data.reconstruct_flat(f)
        interp_wfs.append(f)

    # original observed waveforms
    orig_wfs = []
    orig_chans = []
    if whiten:
        orig_x = split_data.whitenedx
    else:
        orig_x = split_data.x()
        assert orig_x is not None
    for vix in vis_ix:
        f = orig_x[vix]
        f = mix_data.reconstruct_flat(f)
        orig_wfs.append(f)
        orig_chans.append(
            split_data.neighborhoods.b.neighborhoods[split_data.stable_neighb_ids[vix]]
        )

    # -- draw

    if layout == "horz":
        fig, axes = plt.subplots(
            nrows=2,
            ncols=ulabels.numel(),
            figsize=(figscale * ulabels.numel(), figscale * 2),
            layout="constrained",
        )
        axes = axes.T
    else:
        fig, axes = plt.subplots(
            ncols=2,
            nrows=ulabels.numel(),
            figsize=(figscale * 2, figscale * ulabels.numel()),
            layout="constrained",
        )
    maa = max([np.abs(w).max() for w in orig_wfs])

    for col, iwf, owf, ochans, c in zip(
        axes, interp_wfs, orig_wfs, orig_chans, "rgb", strict=True
    ):
        geomplot(
            waveforms=iwf,
            channels=kmeans_chans[None].broadcast_to(iwf.shape[0], *kmeans_chans.shape),
            geom=mix_data.prgeom,
            show_zero=False,
            subar=False,
            ax=col[1],
            max_abs_amp=maa,
            linewidth=1,
            color=c,
            zlim=None,
        )
        for ax in col[: 1 + overlay]:
            geomplot(
                waveforms=owf,
                channels=ochans,
                geom=mix_data.prgeom,
                show_zero=True,
                subar=True,
                ax=ax,
                max_abs_amp=maa,
                color="k",
                linewidth=1,
                zlim=None,
            )
    for ax in axes.flat:
        ax.axis("off")

    return fig


def vis_obs_interpolation(
    mix_data: MixtureVisData,
    unit_id: int,
    count: int = 256,
    erp_params: dict[str, InterpolationParams] | None = None,
    figscale=5.0,
    disp_colormap="viridis",
    time_colormap="plasma",
):
    (trix,) = (mix_data.train_labels == unit_id).nonzero()
    if trix.size > count:
        trix = np.random.default_rng(0).choice(trix, size=count, replace=False)
    trix = trix[np.argsort(mix_data.train_ixs[trix])]
    fix = mix_data.train_ixs[trix]
    n = len(trix)

    t_s = mix_data.train_times[trix]
    z = mix_data.sorting.slice_feature_by_name("point_source_localizations", fix)[:, 2]
    if mix_data.motion is None:
        disp = np.zeros_like(z)
    else:
        disp = mix_data.motion.disp_at_s(t_s, z)

    dev = mix_data.tmm.b.means.device
    sgeom = pad_geom(mix_data.sorting.geom, device=dev)
    tgeom = torch.asarray(mix_data.prgeom).to(sgeom)
    channel_index = torch.asarray(mix_data.sorting.channel_index, device=dev)
    erps = {}
    for k, ip in (erp_params or {}).items():
        erps[k] = StableFeaturesInterpolator(
            source_geom=sgeom,
            target_geom=tgeom,
            channel_index=channel_index,
            params=ip,
        )

    actual_x = mix_data.train_data.dense_slice(torch.asarray(trix)).x()
    assert actual_x is not None
    features = {"actual": actual_x}
    origf = mix_data.sorting.slice_feature_by_name(
        "collisioncleaned_tpca_features", fix
    )
    origf = torch.asarray(origf).to(sgeom)
    chans = torch.asarray(mix_data.sorting.channels[fix]).to(channel_index)
    shifts = torch.asarray(-disp).to(sgeom)
    tchans = mix_data.tmm.neighb_cov.b.obs_ix[
        mix_data.train_data.stable_neighb_ids[trix]
    ]
    for name, erp in (erps or {}).items():
        features[name] = erp.interp(
            features=origf,
            source_main_channels=chans,
            target_channels=tchans,
            source_shifts=shifts,
        )

    waveforms = {
        k: mix_data.reconstruct_flat(f.view(n, -1)) for k, f in features.items()
    }

    maa = origf.abs().nan_to_num_().max().cpu().item()
    dcolors = plt.get_cmap(disp_colormap)(spiketorch.minmax(disp))
    tcolors = plt.get_cmap(time_colormap)(spiketorch.minmax(t_s))

    ncols = 2
    nrows = len(features)
    fig = plt.figure(
        figsize=(ncols * figscale, (nrows + 0.5) * figscale),
        layout="constrained",
    )
    panels = fig.subfigures(
        nrows=nrows + 1,
        height_ratios=[1] + ([2] * nrows),
    )

    ax_top = panels[0].subplots()
    ax_top.scatter(t_s, disp, c=dcolors, s=3, lw=0)

    for row, (name, wf) in zip(panels[1:], waveforms.items(), strict=False):
        row_axs = row.subplots(ncols=2)
        row.suptitle(name, fontsize="small")
        for ax, cs in zip(row_axs, (dcolors, tcolors), strict=False):
            geomplot(
                waveforms=wf,
                channels=tchans.numpy(force=True),
                geom=mix_data.prgeom,
                colors=cs,
                subar=True,
                ax=ax,
                max_abs_amp=maa,
                lw=0.5,
            )
            ax.axis("off")

    return fig


def _bold(x):
    return f"$\\mathbf{{{x}}}$"


def fstr(x):
    return f"{x:0.2f}".lstrip("0")
