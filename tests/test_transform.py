import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import spikeinterface.core as sc
import torch
from test_util import dense_layout

from dartsort.transform import WaveformPipeline, transformers_by_class_name
from dartsort.util.internal_config import default_waveform_cfg
from dartsort.util.job_util import get_global_computation_config
from dartsort.util.waveform_util import make_channel_index


def _check_state_equal(d1, d2, class_names_and_kwargs):
    for k1, v1 in d1.items():
        assert k1 in d2
        if isinstance(v1, dict):
            try:
                _check_state_equal(v1, d2[k1], class_names_and_kwargs)
            except ValueError as e:
                if k1.startswith("transformers."):
                    tfix = int(k1.split(".")[1])
                    raise ValueError(
                        f"while recursing {k1=} ({class_names_and_kwargs[tfix]=})"
                    ) from e
                else:
                    raise ValueError(f"while recursing {k1=}") from e
        elif torch.is_tensor(v1):
            if not torch.equal(v1, d2[k1]):
                raise ValueError(f"{k1}: {v1.shape=} tensor != {d2[k1].shape=} tensor")
        else:
            if v1 != d2[k1]:
                raise ValueError(f"{k1}: {v1=} != {d2[k1]=}")


def _check_saveload(geom, channel_index, pipeline, class_names_and_kwargs):
    # check saving and loading before fit
    with tempfile.TemporaryDirectory() as tdir:
        pt = Path(tdir) / "pt.pt"

        # try them individually first with save/load
        for f in pipeline.transformers:
            nf = f.needs_fit()
            try:
                torch.save(f, pt)
                ff = torch.load(pt, weights_only=True)
                assert ff.needs_fit() == nf
            except pickle.UnpicklingError as e:
                raise ValueError(f"Save/load failed for {f=}") from e
            pt.unlink()

        # individually with state dict
        for f in pipeline.transformers:
            nf = f.needs_fit()
            try:
                torch.save(f.state_dict(), pt)
                f.load_state_dict(torch.load(pt, weights_only=True))
                assert f.needs_fit() == nf
            except pickle.UnpicklingError as e:
                raise ValueError(f"Save/load failed for {f=}") from e
            pt.unlink()

        # now the full thing, save/load...
        nf = pipeline.needs_fit()
        orig_state_dict = pipeline.state_dict()
        torch.save(pipeline, pt)
        pipeline2 = torch.load(pt, weights_only=True)
        _check_state_equal(
            orig_state_dict, pipeline2.state_dict(), class_names_and_kwargs
        )
        assert pipeline2.needs_fit() == nf

        # now with state dict
        torch.save(pipeline.state_dict(), pt)
        pipeline.load_state_dict(torch.load(pt, weights_only=True))
        assert pipeline.needs_fit() == nf
        _check_state_equal(
            orig_state_dict, pipeline.state_dict(), class_names_and_kwargs
        )

        # now tith from_state_dict_pt
        pipeline2 = WaveformPipeline.from_state_dict_pt(geom, pt)
        assert pipeline2.needs_fit() == nf
        _check_state_equal(
            orig_state_dict, pipeline2.state_dict(), class_names_and_kwargs
        )


def test_all_transformers():
    # make a bunch of fake waveforms, put all of the transformers into
    # one long pipeline, and try running its fit and forward
    h = dense_layout()
    geom = np.c_[h["x"], h["y"]]
    channel_index = make_channel_index(geom, 150)
    rg = np.random.default_rng(0)
    n_spikes = 1001
    spike_length_samples = 121
    waveforms = rg.normal(size=(n_spikes, spike_length_samples, channel_index.shape[1]))
    waveforms = waveforms.astype(np.float32)
    channels = rg.integers(0, len(geom), size=n_spikes)
    # set channels to nan as they would be in a real context
    for i in range(n_spikes):
        rel_chans = channel_index[channels[i]] + 0
        rel_chans[rel_chans < len(geom)] -= channel_index[channels[i]][0]
        waveforms[i, :, rel_chans == len(geom)] = np.nan
    assert np.isnan(waveforms).any()
    assert not np.isnan(waveforms).all(axis=(1, 2)).any()

    # helper noise recording
    noise_rec = sc.NumpyRecording(
        rg.normal(size=(30_000, len(geom))).astype("float32"),
        sampling_frequency=30_000,
    )
    noise_rec.set_dummy_probe_from_locations(geom)

    smoke_test_kwargs = {
        "Decollider": dict(n_epochs=1, epoch_size=n_spikes),
        "AmortizedLocalization": dict(n_epochs=1, epoch_size=n_spikes),
    }
    skip_me = {
        "SupervisedDenoiser",
        "FixedProperty",
        "WaveformInterpolator",
        "FullProbeTemporalPCAEmbedder",
        "WaveformWhitener",
        "TruncatedMixtureModelTransformer",
        "ForwardMixtureModelTransformer",
        "DenoisingScorer",
    }
    class_names_and_kwargs: list[tuple[str, dict[str, Any]]] = [
        (name, {"name_prefix": j, **smoke_test_kwargs.get(name, {})})
        for j, name in enumerate(transformers_by_class_name)
        if name not in skip_me
    ]
    class_names_and_kwargs.append(
        (
            "Decollider",
            {
                "name_prefix": "with_tpcas",
                "svd_projection_rank": 4,
                "tpca_denoiser_rank": 4,
                **smoke_test_kwargs["Decollider"],
            },
        )
    )
    move_me_last = {"DebugMatchingPursuitDenoiser"}
    starters = [ck for ck in class_names_and_kwargs if ck[0] not in move_me_last]
    enders = [ck for ck in class_names_and_kwargs if ck[0] in move_me_last]
    class_names_and_kwargs = starters + enders

    pipeline = WaveformPipeline.from_class_names_and_kwargs(
        geom,
        channel_index,
        class_names_and_kwargs,
        waveform_cfg=default_waveform_cfg,
        sampling_frequency=30_000.0,
    )
    pipeline.safe = True
    if torch.cuda.is_available():
        pipeline = pipeline.to(torch.device("cuda"))

    # Stay on CPU here, for fit.
    waveforms = torch.from_numpy(waveforms)
    channels = torch.from_numpy(channels)
    print("-- Precompute")
    pipeline.precompute()
    print("-- Pre-fit check")
    _check_saveload(geom, channel_index, pipeline.cpu(), class_names_and_kwargs)
    if torch.cuda.is_available():
        pipeline = pipeline.to(torch.device("cuda"))
    print("-- Fit")
    pipeline.fit(
        recording=noise_rec,
        waveforms=waveforms,
        channels=channels,
        computation_cfg=get_global_computation_config(),
    )
    assert not pipeline.needs_fit()
    print("-- Forward")
    # now to device
    if torch.cuda.is_available():
        waveforms = waveforms.cuda()
        channels = channels.cuda()
    twaveforms, features = pipeline(waveforms, channels=channels)
    assert twaveforms.dtype == waveforms.dtype
    assert twaveforms.shape == waveforms.shape
    assert torch.equal(torch.isnan(twaveforms), torch.isnan(waveforms))
    assert torch.equal(
        torch.isnan(twaveforms[:, 0]).cpu(),
        torch.from_numpy(channel_index[channels.cpu()] == len(geom)),
    )
    for k, v in features.items():
        assert len(v) == n_spikes

        if v.ndim == 3 and v.shape[2] == waveforms.shape[2]:
            # TPCAs can have nans
            assert "pca" in k.lower() or "waveform" in k.lower()
            assert torch.equal(v[:, 0].isnan(), waveforms[:, 0].isnan())
        elif "amplitude_vector" in k.lower():
            assert v.ndim == 2 and v.shape[1] == waveforms.shape[2]
            assert torch.equal(v.isnan(), waveforms[:, 0].isnan())
        else:
            assert v.isfinite().all()
    print("-- Final check")
    _check_saveload(geom, channel_index, pipeline.cpu(), class_names_and_kwargs)


if __name__ == "__main__":
    test_all_transformers()
