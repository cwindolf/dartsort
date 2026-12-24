import torch

from dartsort.util.spiketorch import ptp

from ..util.internal_config import WaveformConfig, default_waveform_cfg
from .transform_base import BaseWaveformFeaturizer


class AmplitudeFeatures(BaseWaveformFeaturizer):
    """Extract spike amplitudes."""

    is_multi = True
    featurize_in_fit = True

    def __init__(
        self,
        channel_index,
        geom=None,
        waveform_cfg=None,
        sampling_frequency=None,
        dtype=torch.float,
        name_prefix="",
        ptp_max_amplitude=True,
        peak_amplitude_vectors=True,
        ptp_amplitude_vectors=True,
        log_peak_to_trough=True,
    ):
        self.shape = []
        names = []
        self.dtype = []

        self.ptp_max_amplitude = ptp_max_amplitude
        if ptp_max_amplitude:
            name = "ptp_amplitudes"
            if name_prefix:
                name = f"{name_prefix}_{name}"
            self.ptp_max_amplitude_name = name
            self.shape.append(())
            names.append(name)
            self.dtype.append(dtype)

        self.peak_amplitude_vectors = peak_amplitude_vectors
        if peak_amplitude_vectors:
            name = "peak_amplitude_vectors"
            if name_prefix:
                name = f"{name_prefix}_{name}"
            self.peak_amplitude_vectors_name = name
            self.shape.append((channel_index.shape[1],))
            names.append(name)
            self.dtype.append(dtype)

        self.ptp_amplitude_vectors = ptp_amplitude_vectors
        if ptp_amplitude_vectors:
            name = "ptp_amplitude_vectors"
            if name_prefix:
                name = f"{name_prefix}_{name}"
            self.ptp_amplitude_vectors_name = name
            self.shape.append((channel_index.shape[1],))
            names.append(name)
            self.dtype.append(dtype)

        self.log_peak_to_trough = log_peak_to_trough
        if log_peak_to_trough:
            name = "logpeaktotrough"
            if name_prefix:
                name = f"{name_prefix}_{name}"
            self.log_peak_to_trough_name = name
            self.shape.append(())
            names.append(name)
            self.dtype.append(dtype)

        self.compute_minmax_vectors = (
            ptp_max_amplitude or ptp_amplitude_vectors or log_peak_to_trough
        )
        self.compute_maxchan = ptp_max_amplitude or log_peak_to_trough
        self.just_maxptp = ptp_max_amplitude and not (
            log_peak_to_trough or ptp_amplitude_vectors or peak_amplitude_vectors
        )

        super().__init__(name=names)

    def transform(self, waveforms, **unused):
        features = {}
        if self.peak_amplitude_vectors:
            features[self.peak_amplitude_vectors_name] = waveforms.abs().amax(dim=1)

        max_vectors = min_vectors = ptp_vectors = None
        maxs = mins = ptps = None
        if self.compute_minmax_vectors:
            min_vectors, max_vectors = waveforms.aminmax(dim=1)
        if self.just_maxptp:
            assert min_vectors is not None
            assert max_vectors is not None
            ptp_vectors = max_vectors.sub_(min_vectors)
            ptps = ptp_vectors.nan_to_num_().amax(dim=1)
        elif self.compute_maxchan:
            assert min_vectors is not None
            assert max_vectors is not None
            ptp_vectors = max_vectors.sub(min_vectors)
            maxchans = torch.argmax(ptp_vectors.nan_to_num(), dim=1, keepdim=True)
            if self.log_peak_to_trough:
                assert max_vectors is not None
                assert min_vectors is not None
                maxs = torch.take_along_dim(max_vectors, maxchans, dim=1)[:, 0]
                mins = torch.take_along_dim(min_vectors, maxchans, dim=1)[:, 0]
                if self.ptp_max_amplitude:
                    ptps = maxs - mins
            elif self.ptp_max_amplitude:
                ptps = torch.take_along_dim(ptp_vectors, maxchans, dim=1)[:, 0]
        if self.ptp_amplitude_vectors:
            features[self.ptp_amplitude_vectors_name] = ptp_vectors
        if self.ptp_max_amplitude:
            assert ptps is not None
            features[self.ptp_max_amplitude_name] = ptps
        if self.log_peak_to_trough:
            assert maxs is not None
            assert mins is not None
            logptt = torch.log(maxs) - torch.log(mins.neg())
            features[self.log_peak_to_trough_name] = logptt

        return features


class AmplitudeVector(BaseWaveformFeaturizer):
    default_name = "amplitude_vectors"
    featurize_in_fit = True

    def __init__(
        self,
        channel_index,
        geom=None,
        waveform_cfg=None,
        sampling_frequency=None,
        kind="peak",
        dtype=torch.float,
        name=None,
        name_prefix="",
    ):
        assert kind in ("peak", "ptp")
        if name is None:
            name = f"{kind}_{self.default_name}"
            if name_prefix:
                name = f"{name_prefix}_{name}"
        super().__init__(name=name, name_prefix=name_prefix)
        self.kind = kind
        self.shape = (channel_index.shape[1],)
        self.dtype = dtype

    def transform(self, waveforms, **unused):
        if self.kind == "peak":
            return {self.name: waveforms.abs().amax(dim=1)}
        elif self.kind == "ptp":
            return {self.name: ptp(waveforms, dim=1)}


class MaxAmplitude(BaseWaveformFeaturizer):
    default_name = "amplitudes"
    featurize_in_fit = True
    shape = ()

    def __init__(
        self,
        channel_index=None,
        geom=None,
        waveform_cfg=None,
        sampling_frequency=None,
        kind="ptp",
        dtype=torch.float,
        name=None,
        name_prefix="",
    ):
        assert kind in ("peak", "ptp")
        if name is None:
            name = f"{kind}_{self.default_name}"
            if name_prefix:
                name = f"{name_prefix}_{name}"
        super().__init__(name=name, name_prefix=name_prefix)
        self.kind = kind
        self.dtype = dtype

    def transform(self, waveforms, **unused):
        if self.kind == "peak":
            return {self.name: torch.nan_to_num(waveforms.abs()).amax(dim=(1, 2))}
        elif self.kind == "ptp":
            return {self.name: torch.nan_to_num(ptp(waveforms, dim=1)).amax(dim=1)}


class Voltage(BaseWaveformFeaturizer):
    default_name = "voltages"
    shape = ()

    def __init__(
        self,
        channel_index,
        geom=None,
        dtype=torch.float,
        name=None,
        name_prefix="",
        waveform_cfg: WaveformConfig = default_waveform_cfg,
        sampling_frequency: float = 30_000.0,
    ):
        if name is None:
            name = self.default_name
            if name_prefix:
                name = f"{name_prefix}_{name}"
        super().__init__(
            name=name,
            name_prefix=name_prefix,
            channel_index=channel_index,
            waveform_cfg=waveform_cfg,
            sampling_frequency=sampling_frequency,
        )
        assert self.trough_offset_samples is not None
        self.dtype = dtype
        chans_arange = torch.arange(len(self.b.channel_index)).to(self.b.channel_index)
        my_ix = self.b.channel_index == chans_arange[:, None]
        cix, rel_inds = my_ix.nonzero(as_tuple=True)
        assert torch.equal(chans_arange, cix)
        self.register_buffer("main_channel_relative_inds", rel_inds)

    def transform(self, waveforms, *, channels, time_shifts=None, **unused):
        rel_inds = self.b.main_channel_relative_inds[channels]
        time_ix = torch.full_like(rel_inds, self.trough_offset_samples)
        if time_shifts is not None:
            time_ix += time_shifts.to(time_ix)
        waveforms = waveforms.to(device=rel_inds.device)
        main_traces = waveforms.take_along_dim(rel_inds[:, None, None], dim=2)[:, :, 0]
        v = main_traces.take_along_dim(time_ix[:, None], dim=1)[:, 0]
        return {self.name: v}
