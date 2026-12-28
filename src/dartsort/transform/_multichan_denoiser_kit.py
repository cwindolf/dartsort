from queue import Empty, Queue
from threading import Lock, Thread, local
from typing import Literal

import h5py
import numba
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ..util import nn_util, spikeio
from ..util.logging_util import get_logger
from ..util.muon import MuonWithAuxAdamW
from ..util.spiketorch import get_relative_index, reindex, spawn_torch_rg
from ..util.waveform_util import regularize_channel_index
from .transform_base import BaseWaveformDenoiser

logger = get_logger(__name__)


class BaseMultichannelDenoiser(BaseWaveformDenoiser):
    def __init__(
        self,
        channel_index,
        geom,
        waveform_cfg,
        sampling_frequency=30_000.0,
        hidden_dims=(1024, 1024),
        norm_kind="none",
        name=None,
        name_prefix="",
        batch_size=256,
        learning_rate=3e-4,
        weight_decay=0.0,
        n_epochs=75,
        pad_depth_only=True,
        channelwise_dropout_p=0.0,
        svd_projection_rank: int | None = None,
        with_conv_fullheight=False,
        val_split_p=0.0,
        min_epochs=10,
        earlystop_eps=None,
        epoch_size=200 * 256,
        random_seed=0,
        res_type="none",
        lr_schedule="CosineAnnealingLR",
        lr_schedule_kwargs=None,
        warmup_epochs=0,
        inference_batch_size=1024,
        optimizer="Adam",
        optimizer_kwargs=None,
        muon_learning_rate: float | None = None,
        nonlinearity="PReLU",
        scaling="max",
        signal_gates=True,
        step_callback=None,
        fused_opt=True,
        conv_fullheight_width_mult=1,
        conv_fullheight_depth=1,
        conv_fullheight_channel_mix=False,
        architecture: Literal["mlp", "channel_mlp"] = "mlp",
        channel_embed_dim=64,
    ):
        super().__init__(
            geom=geom,
            channel_index=channel_index,
            name=name,
            name_prefix=name_prefix,
            waveform_cfg=waveform_cfg,
            sampling_frequency=sampling_frequency,
        )

        self.norm_kind = norm_kind
        self.hidden_dims = hidden_dims
        self.n_channels = len(geom)
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.channelwise_dropout_p = channelwise_dropout_p
        self.with_conv_fullheight = with_conv_fullheight
        self.lr_schedule = lr_schedule
        self.lr_schedule_kwargs = lr_schedule_kwargs
        self.warmup_epochs = warmup_epochs
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs
        self.muon_learning_rate = muon_learning_rate
        if optimizer == "MuonWithAuxAdamW":
            assert muon_learning_rate is not None
        self.mlp_nets: list[torch.nn.Module] = []
        self.nonlinearity = nonlinearity
        self.scaling = scaling
        self.signal_gates = signal_gates
        self.step_callback = step_callback
        self.val_split_p = val_split_p
        self.min_epochs = min_epochs
        self.earlystop_eps = earlystop_eps
        self.res_type = res_type
        self.inference_batch_size = inference_batch_size
        self.epoch_size = epoch_size
        self.svd_projection_rank = svd_projection_rank
        self.fused_opt = fused_opt
        self.conv_fullheight_width_mult = conv_fullheight_width_mult
        self.conv_fullheight_depth = conv_fullheight_depth
        self.conv_fullheight_channel_mix = conv_fullheight_channel_mix
        self.architecture = architecture
        self.channel_embed_dim = channel_embed_dim

        model_channel_index = regularize_channel_index(
            geom=self.geom, channel_index=channel_index, depth_only=pad_depth_only
        )
        self.register_buffer(
            "model_channel_index", torch.from_numpy(model_channel_index)
        )
        self.register_buffer(
            "relative_index",
            get_relative_index(self.channel_index, self.model_channel_index),
        )
        # suburban lawns -- janitor
        self.register_buffer(
            "irrelative_index",
            get_relative_index(self.model_channel_index, self.channel_index),
        )
        self._needs_fit = True
        self.random_seed = random_seed

    def forward_unbatched(self, waveforms, channels):
        raise NotImplementedError

    def forward(self, waveforms, *, channels, **unused):
        out = torch.empty_like(waveforms)
        odev = waveforms.device
        idev = self.device

        for bs in range(0, len(waveforms), self.inference_batch_size):
            be = min(bs + self.inference_batch_size, len(waveforms))
            pred = self.forward_unbatched(
                waveforms[bs:be].to(idev), channels[bs:be].to(idev)
            )
            out[bs:be] = pred.to(odev)

        return out

    def initialize_shapes(self):
        logger.dartsortdebug(
            f"Initialize {self.__class__.__name__} with {self.spike_length_samples=}."
        )
        # we don't know these dimensions til we see a spike
        assert self.spike_length_samples is not None
        if self.svd_projection_rank:
            dim0 = self.svd_projection_rank
        else:
            dim0 = self.spike_length_samples
        self.wf_dim = dim0 * self.b.model_channel_index.shape[1]
        self.output_dim = self.wf_dim

    def get_optimizer(self, params=None, lr=None):
        opt = self.optimizer
        okw = dict(self.optimizer_kwargs or {})
        if "fused" not in okw and self.fused_opt:
            okw["fused"] = True
        if opt == "MuonWithAuxAdamW":
            params = list(self.parameters() if params is None else params)
            hidden = [nn_util.hidden_linear_weights(net) for net in self.mlp_nets]
            hidden = {id(p) for weights in hidden for p in weights}
            return MuonWithAuxAdamW(
                [p for p in params if id(p) in hidden],
                [p for p in params if id(p) not in hidden],
                muon_lr=self.muon_learning_rate,
                lr=self.learning_rate if lr is None else lr,
                weight_decay=self.weight_decay,
                **okw,
            )
        if isinstance(opt, str):
            opt = getattr(torch.optim, opt)
        if opt is None:
            opt = torch.optim.AdamW
        assert issubclass(opt, torch.optim.Optimizer)
        return opt(
            self.parameters() if params is None else params,
            lr=self.learning_rate if lr is None else lr,
            weight_decay=self.weight_decay,
            **okw,
        )

    def get_scheduler(self, optimizer):
        if self.lr_schedule in (None, "none"):
            return None

        lr_schedule = self.lr_schedule
        if isinstance(lr_schedule, str):
            lr_schedule = getattr(torch.optim.lr_scheduler, lr_schedule)

        sched_kw = self.lr_schedule_kwargs or dict(
            T_max=self.n_epochs - self.warmup_epochs
        )
        assert issubclass(lr_schedule, torch.optim.lr_scheduler.LRScheduler)
        sched = lr_schedule(optimizer, **sched_kw)

        if self.warmup_epochs:
            warm_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1 / (self.warmup_epochs + 1),
                total_iters=self.warmup_epochs,
            )
            sched = torch.optim.lr_scheduler.SequentialLR(
                optimizer, [warm_sched, sched], milestones=[self.warmup_epochs]
            )

        return sched

    def step_scheduler(self, scheduler, loss, val_loss):
        if scheduler is None:
            return
        sc_args = ()
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sc_args = (val_loss,) if val_loss is not None else loss
        scheduler.step(*sc_args)

    @property
    def device(self) -> torch.device:
        return self.b.channel_index.device

    def needs_fit(self):
        return self._needs_fit

    def get_mlp(
        self,
        res_type="none",
        hidden_dims=None,
        output_layer=None,
        log_transform=False,
        message="",
    ):
        if hidden_dims is None:
            hidden_dims = self.hidden_dims
        if output_layer is None:
            output_layer = "gated_linear" if self.signal_gates else "linear"
        if self.svd_projection_rank:
            dim0 = self.svd_projection_rank
        else:
            dim0 = self.spike_length_samples
        if self.optimizer == "MuonWithAuxAdamW" and self.architecture == "mlp":
            assert res_type == "none"
            assert not self.with_conv_fullheight
        if self.architecture == "channel_mlp":
            unsupported = dict(
                res_type=res_type != "none",
                log_transform=log_transform,
                norm_kind=self.norm_kind != "none",
                channelwise_dropout_p=bool(self.channelwise_dropout_p),
                with_conv_fullheight=self.with_conv_fullheight,
            )
            unsupported = [k for k, v in unsupported.items() if v]
            assert not unsupported, str(unsupported)
            net = nn_util.get_channel_mlp(
                dim0,
                self.b.model_channel_index.shape[1],
                hidden_dims,
                self.channel_embed_dim,
                output_layer=output_layer,
                nonlinearity=self.nonlinearity,
                scaling=self.scaling,
            )
            self.mlp_nets.append(net)
            return net
        assert self.architecture == "mlp", self.architecture
        net = nn_util.get_waveform_mlp(
            dim0,
            self.b.model_channel_index.shape[1],
            hidden_dims,
            self.output_dim,
            norm_kind=self.norm_kind,
            channelwise_dropout_p=self.channelwise_dropout_p,
            separated_mask_input=True,
            return_initial_shape=True,
            initial_conv_fullheight=self.with_conv_fullheight,
            final_conv_fullheight=self.with_conv_fullheight,
            output_layer=output_layer,
            res_type=res_type,
            nonlinearity=self.nonlinearity,
            log_transform=log_transform,
            scaling=self.scaling,
            conv_fullheight_width_mult=self.conv_fullheight_width_mult,
            conv_fullheight_depth=self.conv_fullheight_depth,
            conv_fullheight_channel_mix=self.conv_fullheight_channel_mix,
        )
        self.mlp_nets.append(net)
        return net

    def to_nn_channels(self, waveforms, channels):
        waveforms = reindex(channels, waveforms, self.relative_index, pad_value=0.0)
        masks = self.get_masks(channels).to(waveforms)
        return waveforms, masks

    def to_orig_channels(self, waveforms, channels):
        return reindex(channels, waveforms, self.irrelative_index)

    def get_masks(self, channels):
        return self.b.model_channel_index[channels] < self.n_channels

    # -- these two below are used for storing pretrained net weights

    @classmethod
    def load_from_pt(cls, pretrained_path, **kwargs):
        net = cls(**kwargs)
        state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        net.spike_length_samples = state_dict.pop("spike_length_samples")
        net.initialize_spike_length_dependent_params()
        net.load_state_dict(state_dict)
        net._needs_fit = False
        return net

    def save_to_pt(self, pretrained_path):
        state = self.state_dict()
        state["spike_length_samples"] = self.spike_length_samples
        torch.save(state, pretrained_path)


# -- torch data / noise utilities


def get_noise(
    recording,
    channels,
    channel_index,
    spike_length_samples=121,
    rg: int | np.random.Generator | None = 0,
    generator: torch.Generator | None = None,
):
    if rg is not None:
        rg = np.random.default_rng(rg)
        # pick random times
        times_samples = rg.integers(
            recording.get_num_samples() - spike_length_samples,
            size=len(channels),
        )
    else:
        times_samples = torch.randint(
            low=0,
            high=recording.get_num_samples() - spike_length_samples,
            size=(len(channels),),
            device="cpu",
            generator=generator,
        ).numpy()

    order = np.argsort(times_samples)
    inv_order = np.argsort(order)

    # load waveforms on the same channels and channel neighborhoods
    noise_waveforms = spikeio.read_waveforms_channel_index(
        recording,
        times_samples[order],
        channel_index,
        channels[order],
        trough_offset_samples=0,
        spike_length_samples=spike_length_samples,
        fill_value=0.0,
    )

    # back to random order
    noise_waveforms = noise_waveforms[inv_order]

    return torch.from_numpy(noise_waveforms)


def get_noise_h5(
    dset,
    channels,
    channel_index,
    *,
    spike_length_samples=121,
    rg: np.random.Generator,
    count: int | None = None,
    local=True,
):
    if count is None:
        count = dset.shape[0]

    if local:
        ii0 = rg.integers(count - len(channels)).item()
        ii = slice(ii0, ii0 + len(channels))
    else:
        ii = rg.choice(count, size=len(channels), replace=False)
        ii.sort()

    if dset.shape[1] > spike_length_samples:
        pad = dset.shape[1] - spike_length_samples
        tt = rg.integers(pad)
        noise_waveforms = dset[ii, tt : tt + spike_length_samples]
    else:
        noise_waveforms = dset[ii]

    # channels...
    cc = channel_index[channels]
    targ_shp = (cc.shape[0], noise_waveforms.shape[1], cc.shape[1])
    out = np.empty_like(noise_waveforms, shape=targ_shp)
    take_along_dim2_masked(noise_waveforms, out, cc, channel_index.shape[0])

    return torch.from_numpy(out)


@numba.njit(parallel=True)
def take_along_dim2_masked(arr, out, channels, mask_val):
    for i in numba.prange(arr.shape[0]):
        wf = arr[i]
        cc = channels[i]
        for t in range(arr.shape[1]):
            for j, c in enumerate(cc):
                if c == mask_val:
                    out[i, t, j] = 0.0
                else:
                    out[i, t, j] = wf[t, c]


class NoneDataset(Dataset):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return None


class SameChannelNoiseDataset(Dataset):
    def __init__(
        self,
        recording,
        channels,
        channel_index,
        spike_length_samples=121,
        generator=None,
    ):
        super().__init__()
        self.recording = recording
        self.channels = channels
        self.spike_length_samples = spike_length_samples
        self.channel_index = channel_index
        self.generator = generator

    def __len__(self):
        return len(self.channels)

    def __getitem__(self, index):
        noise = get_noise(
            self.recording,
            self.channels[index],
            self.channel_index,
            spike_length_samples=self.spike_length_samples,
            rg=None,
            generator=self.generator,
        )
        return noise


class RefreshableSampler(Sampler):
    def refresh(self):
        pass


class RefreshableDataLoader(DataLoader):
    def refresh(self):
        pass

    def cleanup(self):
        pass


class RefreshableDataset(Dataset):
    def refresh(self, indices):
        pass


class AOTIndicesInOrderBatchSampler(RefreshableSampler):
    def __init__(self, n_examples: int, batch_size: int):
        super().__init__()
        self.n_examples = n_examples
        self.indices = torch.arange(n_examples)
        self.batch_size = batch_size

    def __iter__(self):
        if self.batch_size is None:
            yield from self.indices
        else:
            for bs in range(0, self.n_examples, self.batch_size):
                be = min(self.n_examples, bs + self.batch_size)
                yield self.indices[bs:be]


class AOTIndicesWeightedRandomBatchSampler(RefreshableSampler):
    def __init__(
        self,
        n_examples: int,
        weights=None,
        replacement=True,
        batch_size=None,
        generator=None,
        epoch_size=None,
    ):
        super().__init__()

        if weights is not None:
            weights = torch.as_tensor(weights, dtype=torch.double)

        self.n_examples = n_examples
        self.weights = weights
        self.replacement = replacement
        self.generator = generator
        self.epoch_size = epoch_size

        self.indices = None
        self.batch_size = batch_size

    def __len__(self):
        n = self.epoch_size or self.n_examples
        if self.batch_size is None:
            return n
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        assert self.indices is not None
        if self.batch_size is None:
            yield from self.indices
        else:
            n = self.epoch_size or self.n_examples
            for bs in range(0, n, self.batch_size):
                be = min(n, bs + self.batch_size)
                yield self.indices[bs:be]

    def refresh(self):
        if self.generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = self.generator

        n_draws = self.epoch_size or self.n_examples

        if self.weights is None:
            if self.replacement:
                self.indices = torch.randint(
                    high=self.n_examples,
                    size=(n_draws,),
                    dtype=torch.int64,
                    generator=generator,
                )
            else:
                self.indices = torch.randperm(self.n_examples, generator=generator)[
                    :n_draws
                ]
        else:
            self.indices = torch.multinomial(
                self.weights.to(generator.device),
                n_draws,
                self.replacement,
                generator=generator,
            )


class AOTIndicesRefreshableDataLoader(RefreshableDataLoader):
    def __init__(
        self,
        *,
        dataset,
        in_order=False,
        weights=None,
        replacement=True,
        batch_size: int,
        generator=None,
        epoch_size=None,
    ):
        if in_order:
            sampler = AOTIndicesInOrderBatchSampler(len(dataset), batch_size=batch_size)
        else:
            sampler = AOTIndicesWeightedRandomBatchSampler(
                len(dataset),
                weights=weights,
                replacement=replacement,
                batch_size=batch_size,
                generator=generator,
                epoch_size=epoch_size,
            )
        super().__init__(dataset, sampler=sampler)

    def refresh(self):
        self.sampler.refresh()  # type: ignore
        if hasattr(self.dataset, "refresh"):
            self.dataset.refresh(self.indices)  # type: ignore


class AsyncBatchDataset(RefreshableDataset):
    def __init__(
        self,
        n_examples,
        spike_length_samples=121,
        generator=None,
        rg=None,
        chunk_size=2048,
        queue_chunks=8,
        n_workers=1,
        pin_memory=False,
    ):
        super().__init__()
        self.spike_length_samples = spike_length_samples
        # note: although there's threading here, this is only used in one
        # thread, so that's okay.
        self._generator = generator
        self._rg = rg
        self.n_examples = n_examples
        self.n_workers = n_workers

        self.lock = Lock()
        self.locals = local()
        self.locals.rg = None
        self.locals.generator = None
        self.pin_memory = pin_memory

        self.chunk_size = chunk_size
        self._queue = Queue(maxsize=queue_chunks)
        self._batches = Queue()
        self._threads = None
        self._indices = None
        self._cur_data_ix = None
        self._cur_chunk = None
        self._cur_chunk_ix = None
        self.bye = False

    def __len__(self):
        return self.n_examples

    def destroy(self):
        self.bye = True
        if self._batches is not None:
            if hasattr(self._batches, "shutdown"):
                self._batches.shutdown(True)  # type: ignore
        if self._threads is not None:
            if hasattr(self._queue, "shutdown"):
                self._queue.shutdown(True)  # type: ignore
            while True:
                try:
                    self._queue.get()
                except Exception:  # noqa: BLE001
                    break
            for th in self._threads:
                th.join()
            for th in self._threads:
                assert not th.is_alive()
        self._threads = None

    def cleanup(self):
        if self._threads is not None:
            for th in self._threads:
                th.join()
            for th in self._threads:
                assert not th.is_alive()
        self._threads = None

    def refresh(self, indices):
        assert self._threads is None, "Run cleanup()!"
        self._cur_data_ix = 0
        self._indices = indices
        for batch in range(0, len(self._indices), self.chunk_size):
            self._batches.put(batch)
        self._run_thread()

    def __getitem__(self, index):
        assert self._indices is not None
        assert self._cur_data_ix is not None

        bs = len(index)
        # if self.n_workers == 1:
        # my_indices = self._indices[self._cur_data_ix : self._cur_data_ix + bs]
        # assert torch.equal(torch.asarray(index), my_indices)

        # need to batch up the chunks...
        if self._cur_chunk is None:
            self._cur_chunk = self._queue.get()
            if self.pin_memory:
                self._cur_chunk = self._cur_chunk.pin_memory()
            self._cur_chunk_ix = 0
        assert self._cur_chunk_ix is not None

        chunk_end_ix = min(self._cur_chunk_ix + bs, len(self._cur_chunk))
        noise_batch = self._cur_chunk[self._cur_chunk_ix : chunk_end_ix]

        # check if we are done with this chunk
        if chunk_end_ix == len(self._cur_chunk):
            self._cur_chunk = None
            self._cur_chunk_ix = None
        else:
            self._cur_chunk_ix = chunk_end_ix

        self._cur_data_ix += bs
        return noise_batch

    def _initialize_locals(self):
        if self._rg is not None and not hasattr(self.locals, "rg"):
            with self.lock:
                self.locals.rg = self._rg.spawn(1)[0]
        if self._generator is not None and not hasattr(self.locals, "generator"):
            with self.lock:
                self.locals.generator = spawn_torch_rg(self._generator)

    @property
    def rg(self):
        return self.locals.rg

    @property
    def generator(self):
        return self.locals.generator

    def _run_thread(self):
        self._threads = [
            Thread(target=self._thread_main, daemon=True) for _ in range(self.n_workers)
        ]
        for th in self._threads:
            th.start()

    def _thread_main(self):
        assert self._indices is not None
        assert self._batches is not None
        self._initialize_locals()
        while True:
            try:
                chunk_start = self._batches.get(timeout=0.01)

                chunk_end = min(len(self._indices), chunk_start + self.chunk_size)

                index = self._indices[chunk_start:chunk_end]
                noise = self.load_batch(index)

                self._queue.put(noise)
            except Empty:
                break
            if self.bye:
                break

    def load_batch(self, index):
        # subclasses must implement
        raise NotImplementedError


class AsyncSameChannelNoiseDataset(AsyncBatchDataset):
    def __init__(
        self,
        *,
        channel_index,
        n_examples=None,
        channels,
        spike_length_samples=121,
        generator=None,
        rg=None,
        chunk_size=2048,
        queue_chunks=8,
        n_workers=1,
        pin_memory=False,
    ):
        super().__init__(
            n_examples=len(channels) if channels is not None else torch.inf,
            spike_length_samples=spike_length_samples,
            generator=generator,
            rg=rg,
            chunk_size=chunk_size,
            queue_chunks=queue_chunks,
            n_workers=n_workers,
            pin_memory=pin_memory,
        )
        self.channels = channels
        self.channel_index = channel_index

    def __len__(self):
        if self.channels is None:
            return torch.inf
        return len(self.channels)


class AsyncSameChannelHDF5NoiseDataset(AsyncSameChannelNoiseDataset):
    def __init__(
        self,
        hdf5_filename,
        channels,
        channel_index,
        rg,
        spike_length_samples=121,
        generator=None,
        chunk_size=256,
        queue_chunks=8,
        n_workers=1,
        dataset_name="residual",
        count_name="n_residuals",
        memmap=True,
        memory=False,
        pin_memory=False,
    ):
        super().__init__(
            channels=channels,
            channel_index=channel_index,
            spike_length_samples=spike_length_samples,
            generator=generator,
            chunk_size=chunk_size,
            rg=rg,
            queue_chunks=queue_chunks,
            n_workers=n_workers,
            pin_memory=pin_memory,
        )
        if memory:
            with h5py.File(hdf5_filename, "r", locking=False) as h5:
                self.count = h5[count_name][()]
                self.dset = h5[dataset_name][: self.count]
            self.h5 = None
        elif memmap:
            # this only works with contiguous datasets
            # hacky but h5 reading is so slow... and this is so fast...
            with h5py.File(hdf5_filename, "r", locking=False) as h5:
                self.count = h5[count_name][()]
                # no links or funny business please. i can't check everything though!
                assert h5.get(dataset_name, getclass=True) == h5py.Dataset
                assert h5[dataset_name].chunks is None
                assert h5[dataset_name].compression is None
                dtype = h5[dataset_name].dtype
                offset = h5[dataset_name].id.get_offset()
                shape = h5[dataset_name].shape
            self.dset = np.memmap(
                hdf5_filename, dtype=dtype, mode="r", offset=offset, shape=shape
            )
            self.h5 = None
        else:
            self.h5 = h5py.File(
                hdf5_filename, "r", locking=False, libver="latest", swmr=True
            )
            self.dset = self.h5[dataset_name]
            self.count = self.h5[count_name][()]
        assert self.dset.shape[1] >= spike_length_samples
        assert self.dset.shape[2] == channel_index.shape[0]

    def destroy(self):
        super().destroy()
        del self.dset
        if self.h5 is not None:
            self.h5.close()

    def load_batch(self, index):
        return get_noise_h5(
            self.dset,
            self.channels[index],
            self.channel_index,
            spike_length_samples=self.spike_length_samples,
            rg=self.rg,
            count=self.count,
        )


class AsyncSameChannelRecordingNoiseDataset(AsyncSameChannelNoiseDataset):
    def __init__(
        self,
        recording,
        channels,
        channel_index,
        spike_length_samples=121,
        generator=None,
        chunk_size=2048,
        queue_chunks=8,
        n_workers=1,
        pin_memory=False,
    ):
        super().__init__(
            channels=channels,
            channel_index=channel_index,
            spike_length_samples=spike_length_samples,
            generator=generator,
            chunk_size=chunk_size,
            queue_chunks=queue_chunks,
            n_workers=n_workers,
            pin_memory=pin_memory,
        )
        self.recording = recording

    def load_batch(self, index):
        return get_noise(
            self.recording,
            self.channels[index],
            self.channel_index,
            spike_length_samples=self.spike_length_samples,
            rg=None,
            generator=self.generator,
        )
