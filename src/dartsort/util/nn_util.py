import itertools
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ..util.py_util import panic
from .spiketorch import TORCH_IS_OLD


def get_total_norm(tensors):
    if not TORCH_IS_OLD:
        return torch.nn.utils.get_total_norm(tensors)
    norms = [torch.linalg.vector_norm(t) for t in tensors]
    return torch.linalg.vector_norm(torch.stack(norms))


class AttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=1, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.scaling = embed_dim**-0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch_size, seq_length, embed_dim]
        q = self.q_proj(x)  # [batch_size, seq_length, embed_dim]
        k = self.k_proj(x)  # [batch_size, seq_length, embed_dim]
        v = self.v_proj(x)  # [batch_size, seq_length, embed_dim]

        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        # [batch_size, seq_length, seq_length]
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention weights
        # [batch_size, seq_length, embed_dim]
        attn_output = torch.matmul(attn_weights, v)
        return self.out_proj(attn_output)


class ResidualBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm_kind="batchnorm"):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.norm_kind = norm_kind

        self.linear = nn.Linear(input_dim, output_dim)
        self.norm = get_norm(output_dim, norm_kind)
        self.relu = nn.ReLU()
        self.projection = None
        if input_dim != output_dim:
            self.projection = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        residual = x
        out = self.linear(x)
        if self.norm is not None:
            out = self.norm(out)
        out = self.relu(out)
        if self.projection is not None:
            residual = self.projection(residual)
        return out + residual


class ConcatResidualBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm_kind="batchnorm"):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.norm_kind = norm_kind

        self.linear = nn.Linear(input_dim, output_dim)
        self.project_back = nn.Linear(input_dim + output_dim, output_dim)
        self.norm = get_norm(output_dim, norm_kind)

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.linear(x)
        if self.norm is not None:
            out = self.norm(out)
        out = self.relu(out)

        concatenated = torch.cat([x, out], dim=-1)
        projected = self.project_back(concatenated)
        return projected


class LinearResidualBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, norm_kind=None):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.norm_kind = norm_kind

        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, input_dim)
        self.norm = get_norm(hidden_dim, norm_kind)

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.linear1(x)
        if self.norm is not None:
            out = self.norm(out)
        out = self.relu(out)
        out = self.linear2(out)
        return out + x


class UNetLinear(nn.Module):
    def __init__(
        self,
        input_dim,
        half_hidden_dims,
        nonlinearity,
        norm_kind=None,
    ):
        super().__init__()
        self.blocks_in = nn.ModuleList()
        self.blocks_out = nn.ModuleList()

        inner_gated = nonlinearity == torch.nn.GLU

        *in_dims, middle_dim = half_hidden_dims
        out_dims = in_dims[::-1]

        current_dim = input_dim
        out_dims_in = []
        for out_dim in in_dims:
            block_layers = []
            block_layers.append(nn.Linear(current_dim, (1 + inner_gated) * out_dim))
            norm = get_norm((1 + inner_gated) * out_dim, norm_kind)
            if norm is not None:
                block_layers.append(norm)
            block_layers.append(nonlinearity())
            self.blocks_in.append(nn.Sequential(*block_layers))
            current_dim = out_dim
            out_dims_in.append(out_dim)

        block_layers = []
        block_layers.append(nn.Linear(current_dim, (1 + inner_gated) * middle_dim))
        norm = get_norm((1 + inner_gated) * middle_dim, norm_kind)
        if norm is not None:
            block_layers.append(norm)
        block_layers.append(nonlinearity())
        self.middle_block = nn.Sequential(*block_layers)
        current_dim = middle_dim

        for out_dim in out_dims:
            cat_dim = out_dims_in.pop()
            current_dim = current_dim + cat_dim

            block_layers: list[nn.Module] = [Cat()]
            block_layers.append(nn.Linear(current_dim, (1 + inner_gated) * out_dim))
            norm = get_norm((1 + inner_gated) * out_dim, norm_kind)
            if norm is not None:
                block_layers.append(norm)
            block_layers.append(nonlinearity())
            self.blocks_out.append(nn.Sequential(*block_layers))
            current_dim = out_dim
        self.final_dim = current_dim
        assert not out_dims_in

    def forward(self, x):
        stack = []
        for b in self.blocks_in:
            x = b(x)
            stack.append(x)
        x = self.middle_block(x)
        for b in self.blocks_out:
            x = b((x, stack.pop()))
        return x


def get_mlp(
    input_dim,
    hidden_dims,
    output_dim,
    norm_kind="batchnorm",
    res_type="none",
    output_layer="linear",
    nonlinearity="ReLU",
    attention_layer=False,
    num_heads=4,
):
    layers = []
    if isinstance(nonlinearity, str):
        nonlinearity = getattr(torch.nn, nonlinearity)
    gated = nonlinearity == torch.nn.GLU

    out_dim = -1

    if res_type == "blocks_concat":
        current_dim = input_dim
        for out_dim in hidden_dims:
            layers.append(ConcatResidualBlock(current_dim, out_dim, norm_kind))
            current_dim = out_dim
            if attention_layer:
                layers.append(AttentionBlock(current_dim, num_heads=num_heads))
        final_dim = current_dim

    elif res_type == "blocks_add":
        input_dims = [input_dim, *hidden_dims[:-1]]
        for ind, outd in zip(input_dims, hidden_dims, strict=True):
            layers.append(ResidualBlock(ind, outd, norm_kind))
            if attention_layer:
                layers.append(AttentionBlock(outd, num_heads=num_heads))
        final_dim = hidden_dims[-1] if hidden_dims else input_dim

    elif res_type == "blocks_linear":
        assert len(hidden_dims) > 1
        compression_dim = hidden_dims[0]
        layers.append(nn.Linear(input_dim, compression_dim))
        for hd in hidden_dims[1:]:
            layers.append(LinearResidualBlock(compression_dim, hd, norm_kind=norm_kind))
        final_dim = compression_dim

    elif res_type == "unet_linear":
        layers.append(UNetLinear(input_dim, hidden_dims, nonlinearity, norm_kind))
        final_dim = layers[-1].final_dim

    elif res_type in ("none", "outer"):
        # res_type == "none" is handled in get_waveform_mlp
        # res_type in get_mlp is the *inner* residual type in each block
        current_dim = input_dim
        for out_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, (1 + gated) * out_dim))
            norm = get_norm((1 + gated) * out_dim, norm_kind)
            if norm is not None:
                layers.append(norm)
            layers.append(nonlinearity())
            current_dim = out_dim
            if attention_layer:
                layers.append(AttentionBlock(current_dim, num_heads=num_heads))
        final_dim = current_dim

    else:
        raise ValueError(f"Unsupported res_type: {res_type}")

    if output_layer == "linear":
        assert isinstance(final_dim, int)
        layers.append(nn.Linear(final_dim, output_dim))
    elif output_layer == "gated_linear":
        assert isinstance(final_dim, int)
        layers.append(nn.Linear(final_dim, 2 * output_dim))
        layers.append(nn.GLU())
    else:
        panic(output_layer)

    return nn.Sequential(*layers)


def fullheight_layers(
    spike_length_samples,
    n_input_channels,
    norm_kind,
    width_mult=1,
    depth=1,
    channel_mix=False,
    end_linear=False,
):
    """By fullheight... conv1d's channels are time here, so this is time mixing."""
    t = spike_length_samples
    layers: Sequence[nn.Module] = []
    dims = [t]
    if width_mult > 1:
        dims += [width_mult * t] * depth
    else:
        dims += [t] * depth
    dims.append(t)

    def post(is_last):
        if end_linear and is_last:
            return
        norm = get_channel_norm(n_input_channels, norm_kind)
        if norm is not None:
            layers.append(norm)
        layers.append(nn.ReLU())

    n_blocks = len(dims) - 1
    for i, (din, dout) in enumerate(itertools.pairwise(dims)):
        layers.append(nn.Conv1d(din, dout, kernel_size=1))
        post(is_last=(i == n_blocks - 1) and not channel_mix)
    if channel_mix:
        # full matmul across channels
        layers.append(Permute(0, 2, 1))
        layers.append(nn.Conv1d(n_input_channels, n_input_channels, kernel_size=1))
        layers.append(Permute(0, 2, 1))
        post(is_last=True)
    return layers


def get_waveform_mlp(
    spike_length_samples,
    n_input_channels,
    hidden_dims,
    output_dim,
    input_includes_mask=True,
    norm_kind="batchnorm",
    scaling=None,
    log_transform=False,
    channelwise_dropout_p=0.0,
    separated_mask_input=False,
    initial_conv_fullheight=False,
    final_conv_fullheight=False,
    return_initial_shape=False,
    res_type="none",
    output_layer="linear",
    nonlinearity="ReLU",
    attention_layer=False,
    num_heads=4,
    conv_fullheight_width_mult=1,
    conv_fullheight_depth=1,
    conv_fullheight_channel_mix=False,
):
    input_dim = n_input_channels * (spike_length_samples + input_includes_mask)
    layers = []
    if log_transform:
        layers.append(WaveformOnly(LogTransform()))

    if initial_conv_fullheight:
        for layer in fullheight_layers(
            spike_length_samples,
            n_input_channels,
            norm_kind,
            width_mult=conv_fullheight_width_mult,
            depth=conv_fullheight_depth,
            channel_mix=conv_fullheight_channel_mix,
        ):
            layers.append(WaveformOnly(layer))

    if separated_mask_input:
        layers.append(Cat(dim=1))

    if channelwise_dropout_p:
        layers.append(ChannelwiseDropout(channelwise_dropout_p))

    layers.append(nn.Flatten())
    mlp = get_mlp(
        input_dim,
        hidden_dims,
        output_dim,
        norm_kind=norm_kind,
        res_type=res_type,
        nonlinearity=nonlinearity,
        attention_layer=attention_layer,
        output_layer=output_layer,
        num_heads=num_heads,
    )
    layers.append(mlp)

    if return_initial_shape:
        layers.append(nn.Unflatten(-1, (spike_length_samples, n_input_channels)))
    if final_conv_fullheight:
        norm = get_channel_norm(n_input_channels, norm_kind)
        if norm is not None:
            layers.append(norm)
        layers.append(nn.ReLU())
        layers.extend(
            fullheight_layers(
                spike_length_samples,
                n_input_channels,
                norm_kind,
                width_mult=conv_fullheight_width_mult,
                depth=conv_fullheight_depth,
                channel_mix=conv_fullheight_channel_mix,
                end_linear=True,
            )
        )

    net = nn.Sequential(*layers)

    if scaling not in (None, "none"):
        net = Rescaling(net, scaling, waveform_only=True)

    if res_type == "outer":
        net = WaveformOnlyResidualForm(net)

    if log_transform:
        layers.append(WaveformOnly(ExpTransform()))

    return net


def get_channel_mlp(
    spike_length_samples,
    n_input_channels,
    hidden_dims,
    embed_dim,
    output_layer="linear",
    nonlinearity="PReLU",
    scaling=None,
):
    net = ChannelMLP(
        spike_length_samples,
        n_input_channels,
        hidden_dims,
        embed_dim,
        output_layer=output_layer,
        nonlinearity=nonlinearity,
    )
    if scaling not in (None, "none"):
        net = Rescaling(net, scaling, waveform_only=True)
    return net


def hidden_linear_weights(net):
    linear = [m for m in net.modules() if isinstance(m, (nn.Linear, ChannelLinear))]
    return [m.weight for m in linear[1:-1]]


class ChannelLinear(nn.Module):
    def __init__(self, n_channels, n_in, n_out):
        super().__init__()
        bound = n_in**-0.5
        weight = torch.empty(n_channels, n_out, n_in).uniform_(-bound, bound)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.empty(n_channels, n_out).uniform_(-bound, bound))

    def forward(self, x):
        return torch.einsum("nci,coi->nco", x, self.weight) + self.bias


class ChannelMLP(nn.Module):
    def __init__(
        self,
        spike_length_samples,
        n_input_channels,
        hidden_dims,
        embed_dim,
        output_layer="linear",
        nonlinearity="PReLU",
    ):
        super().__init__()
        if isinstance(nonlinearity, str):
            nonlinearity = getattr(torch.nn, nonlinearity)
        if output_layer == "linear":
            n_values = embed_dim
        elif output_layer == "gated_linear":
            n_values = 2 * embed_dim
        else:
            panic(output_layer)
        self.output_layer = output_layer

        self.time_in = ChannelLinear(n_input_channels, spike_length_samples, embed_dim)
        self.nonlinearity_in = nonlinearity()
        layers = []
        width = (embed_dim + 1) * n_input_channels
        for next_width in hidden_dims:
            layers += [nn.Linear(width, next_width), nonlinearity()]
            width = next_width
        layers.append(nn.Linear(width, n_input_channels * n_values))
        self.mlp = nn.Sequential(*layers)
        self.time_out = ChannelLinear(n_input_channels, embed_dim, spike_length_samples)

    def forward(self, inputs):
        waveforms, masks = inputs
        x = self.nonlinearity_in(self.time_in(waveforms.mT))
        x = self.mlp(torch.cat([x.flatten(1), masks.flatten(1)], dim=1))
        x = x.unflatten(1, (waveforms.shape[2], -1))
        if self.output_layer == "gated_linear":
            x = F.glu(x, dim=2)
        return self.time_out(x).mT


class MaskedSetPooling(nn.Module):
    def forward(self, inputs):
        embeddings, mask = inputs
        mask = mask.unsqueeze(-1)
        keep = mask > 0
        denom = mask.sum(1).clamp(min=1.0)
        mean = embeddings.mul(mask).sum(1).div(denom)
        amax = embeddings.masked_fill(keep.logical_not(), -torch.inf).amax(1)
        amax = torch.where(keep.any(1), amax, torch.zeros_like(amax))
        return torch.cat((mean, amax), dim=1)


def get_waveform_deepsets_model(
    n_channel_features,
    channel_hidden_dims,
    readout_hidden_dims,
    output_dim,
    embed_dim=128,
    norm_kind="layernorm",
    nonlinearity="ReLU",
):
    # batchnorm would normalize over the channel axis here
    assert norm_kind in ("layernorm", "none", None)
    channel_encoder = get_mlp(
        n_channel_features,
        channel_hidden_dims,
        embed_dim,
        norm_kind=norm_kind,
        nonlinearity=nonlinearity,
    )
    readout = get_mlp(
        2 * embed_dim,
        readout_hidden_dims,
        output_dim,
        norm_kind=norm_kind,
        nonlinearity=nonlinearity,
    )
    return nn.Sequential(WaveformOnly(channel_encoder), MaskedSetPooling(), readout)


def get_norm(n_features, norm_kind=None):
    if norm_kind == "batchnorm":
        return nn.BatchNorm1d(n_features)
    if norm_kind == "layernorm":
        return nn.LayerNorm(n_features)
    assert norm_kind in ("none", None)
    return None


def get_channel_norm(n_input_channels, norm_kind=None):
    """Normalize over the channel axis of an (n, t, c) waveform batch."""
    norm = get_norm(n_input_channels, norm_kind)
    if norm is None:
        return None
    if isinstance(norm, nn.LayerNorm):
        return norm
    return nn.Sequential(Permute(0, 2, 1), norm, Permute(0, 2, 1))


class ResidualForm(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, input):
        output = self.module(input)
        return input + output


class Rescaling(nn.Module):
    def __init__(self, module, scale_kind="std", waveform_only=False):
        super().__init__()
        self.scale_kind = scale_kind
        self.module = module
        self.waveform_only = waveform_only

    def forward(self, input):
        if self.waveform_only:
            input, masks = input
        else:
            masks = None
        dim = tuple(range(1, input.ndim))
        if self.scale_kind == "max":
            scales = input.abs().amax(dim=dim, keepdim=True)
        elif self.scale_kind == "std":
            scales = input.std(dim=dim, keepdim=True)
        else:
            panic(self.scale_kind)
        if self.waveform_only:
            output = self.module((input / scales, masks))
        else:
            output = self.module(input / scales)
        return output * scales


class LogTransform(nn.Module):
    def forward(self, input):
        sgn = torch.sign(input)
        log = torch.log1p(input.abs())
        return log * sgn


class ExpTransform(nn.Module):
    def forward(self, input):
        sgn = torch.sign(input)
        exp = torch.expm1(input.abs())
        return exp * sgn


class WaveformOnlyResidualForm(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, inputs):
        waveforms, _masks = inputs
        output = self.module(inputs)
        return waveforms + output


class ChannelwiseDropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, waveforms):
        res = F.dropout1d(waveforms.permute(0, 2, 1), p=self.p, training=self.training)
        res = res.permute(0, 2, 1)
        return res


class Cat(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, inputs):
        return torch.cat(inputs, dim=self.dim)


class Permute(nn.Module):
    def __init__(self, *dims):
        super().__init__()
        self.dims = dims

    def forward(self, inputs):
        return inputs.permute(*self.dims)


class WaveformOnly(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, inputs):
        waveforms, masks = inputs
        return self.module(waveforms), masks


# is this what they want us to do??
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals(
        [
            ResidualForm,
            WaveformOnlyResidualForm,
            ChannelwiseDropout,
            MaskedSetPooling,
            Cat,
            Permute,
            WaveformOnly,
            Rescaling,
            LogTransform,
            ExpTransform,
            LinearResidualBlock,
            UNetLinear,
            ChannelLinear,
            ChannelMLP,
            nn.Flatten,
            nn.Linear,
            nn.Conv1d,
            nn.ReLU,
            nn.BatchNorm1d,
            nn.LayerNorm,
            nn.ELU,
            nn.PReLU,
            nn.GLU,
            nn.Unflatten,
        ]
    )
