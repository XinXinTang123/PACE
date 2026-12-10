import math
import numbers
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def to_3d(x):
    return rearrange(x, 'b c t f -> b (t f) c')


def to_4d(x, t, f):
    return rearrange(x, 'b (t f) c -> b c t f', t=t, f=f)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        t, f = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), t, f)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class RoPE(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        d1 = embed_dim // num_heads
        angle = 1.0 / (10000 ** torch.linspace(0, 1, d1 // 2))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        self.register_buffer('angle', angle)

    def forward(self, slen: Tuple[int]):
        t, f = slen[0], slen[1]
        index_f = torch.arange(f).to(self.angle)
        sin_f = torch.sin(index_f[:, None] * self.angle[None, :])
        cos_f = torch.cos(index_f[:, None] * self.angle[None, :])
        sin = sin_f.unsqueeze(0).repeat(t, 1, 1)
        cos = cos_f.unsqueeze(0).repeat(t, 1, 1)
        return sin.flatten(0, 1), cos.flatten(0, 1)


def rotate_every_two(x):
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    x = torch.stack([-x2, x1], dim=-1)
    return x.flatten(-2)


def theta_shift(x, sin, cos):
    return (x * cos) + (rotate_every_two(x) * sin)


class AcousticDecoupledLinearAttention(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkvo = nn.Conv2d(dim, dim * 4, 1, bias=bias)
        self.lepe = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim, bias=bias)
        self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.scale = self.head_dim ** -0.5
        self.elu = nn.ELU()

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
        b, c, t, f = x.shape
        position = torch.arange(t, dtype=x.dtype, device=x.device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, c, 2, dtype=x.dtype, device=x.device) * (-math.log(10000.0) / c))
        pe = torch.zeros(t, c, device=x.device, dtype=x.dtype)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        x = x + pe.view(1, c, t, 1)

        qkvo = self.qkvo(x)
        qkv = qkvo[:, :3 * self.dim, :, :]
        o = qkvo[:, 3 * self.dim:, :, :]
        lepe = self.lepe(qkv[:, 2 * self.dim:, :, :])

        q, k, v = rearrange(qkv, 'b (m n d) t f -> m b n (t f) d', m=3, n=self.num_heads)
        q = self.elu(q) + 1
        k = self.elu(k) + 1
        z = q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) * self.scale

        q = theta_shift(q, sin, cos)
        k = theta_shift(k, sin, cos)

        kv = (k.transpose(-2, -1) * (self.scale / (t * f)) ** 0.5) @ (v * (self.scale / (t * f)) ** 0.5)
        v_t_mean = v.unflatten(2, (t, f)).mean(dim=2, keepdim=True).expand(-1, -1, t, -1, -1).flatten(2, 3)
        res = q @ kv * (1 + 1 / (z + 1e-6)) - z * v_t_mean
        res = rearrange(res, 'b n (t f) d -> b (n d) t f', t=t, f=f)
        res = res + lepe
        return self.proj(res * o)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, shared_refine_att=None, qk_norm=1):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.rope = RoPE(embed_dim=dim, num_heads=dim // 8)
        self.tfdla = AcousticDecoupledLinearAttention(dim=dim, num_heads=dim // 8, bias=bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        normalized_x = self.norm1(x)
        t, f = x.shape[2:]
        sin, cos = self.rope((t, f))
        x = x + self.tfdla(normalized_x, sin, cos)
        x = x + self.ffn(self.norm2(x))
        return x


class MFEncoder(nn.Module):
    def __init__(self, dim, num_layers=1, num_heads=8, ffn_expansion_factor=2.66, bias=False,
                 LayerNorm_type='BiasFree', qk_norm=1):
        super().__init__()
        self.num_layers = num_layers
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(
                dim,
                num_heads=num_heads,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                LayerNorm_type=LayerNorm_type,
                qk_norm=qk_norm,
            )
            for _ in range(self.num_layers)
        ])

    def forward(self, x, size):
        t, f = size
        b = x.shape[0]
        x = x.reshape(b, t, f, -1).permute(0, 3, 1, 2).contiguous()
        for layer in self.transformer_layers:
            x = layer(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.Hardswish,
                 norm_layer=nn.BatchNorm2d):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.conv1 = Conv2d_BN(in_features, hidden_features, act_layer=act_layer)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=False, groups=hidden_features)
        self.act = act_layer()
        self.conv2 = Conv2d_BN(hidden_features, out_features)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        identity = x
        feat = self.conv1(x)
        feat = self.dwconv(feat)
        feat = self.act(feat)
        feat = self.conv2(feat)
        return identity + feat


class MF_stage(nn.Module):
    def __init__(self, embed_dim, out_embed_dim, num_layers=1, num_heads=8, ffn_expansion_factor=2.66,
                 num_path=4, bias=False, LayerNorm_type='BiasFree', qk_norm=1):
        super().__init__()
        self.mhca_blks = nn.ModuleList([
            MFEncoder(
                embed_dim,
                num_layers,
                num_heads,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias,
                LayerNorm_type=LayerNorm_type,
                qk_norm=qk_norm,
            )
            for _ in range(num_path)
        ])
        self.aggregate = SKFF(embed_dim, height=num_path)

    def forward(self, inputs):
        att_outputs = []
        for x, encoder in zip(inputs, self.mhca_blks):
            _, _, t, f = x.shape
            x = x.flatten(2).transpose(1, 2).contiguous()
            att_outputs.append(encoder(x, size=(t, f)))
        return self.aggregate(att_outputs)


class Conv2d_BN(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1, pad=0, dilation=1, groups=1, bn_weight_init=1,
                 norm_layer=nn.BatchNorm2d, act_layer=None):
        super().__init__()
        self.conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size, stride, pad, dilation, groups, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
        self.act_layer = act_layer() if act_layer is not None else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.act_layer(x)
        return x


class SKFF(nn.Module):
    def __init__(self, in_channels, height=2, reduction=8, bias=False):
        super(SKFF, self).__init__()
        self.height = height
        d = max(int(in_channels / reduction), 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(in_channels, d, 1, padding=0, bias=bias), nn.PReLU())
        self.fcs = nn.ModuleList([])
        for i in range(self.height):
            self.fcs.append(nn.Conv2d(d, in_channels, kernel_size=1, stride=1, bias=bias))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, inp_feats):
        batch_size = inp_feats[0].shape[0]
        n_feats = inp_feats[0].shape[1]
        inp_feats = torch.cat(inp_feats, dim=1)
        inp_feats = inp_feats.view(batch_size, self.height, n_feats, inp_feats.shape[2], inp_feats.shape[3])
        feats_U = torch.sum(inp_feats, dim=1)
        feats_S = self.avg_pool(feats_U)
        feats_Z = self.conv_du(feats_S)
        attention_vectors = [fc(feats_Z) for fc in self.fcs]
        attention_vectors = torch.cat(attention_vectors, dim=1)
        attention_vectors = attention_vectors.view(batch_size, self.height, n_feats, 1, 1)
        attention_vectors = self.softmax(attention_vectors)
        feats_V = torch.sum(inp_feats * attention_vectors, dim=1)
        return feats_V


class AAConv(nn.Module):
    def __init__(self, in_channels, out_channels, square_kernel_size=5, branch_ratio=0.125):
        super().__init__()
        gc = int(in_channels * branch_ratio)
        self.dwconv_hw = nn.Conv2d(gc, gc, square_kernel_size, padding=square_kernel_size // 2, groups=gc)
        self.dwconv_t = nn.Conv2d(gc, gc, kernel_size=(1, 11), padding=(0, 5), groups=gc)
        self.dwconv_f = nn.Conv2d(gc, gc, kernel_size=(11, 3), padding=(5, 1), groups=gc)
        self.split_indexes = (in_channels - 3 * gc, gc, gc, gc)
        self.pwconv = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, x):
        x = self.pwconv(x)
        x_id, x_hw, x_t, x_f = torch.split(x, self.split_indexes, dim=1)
        return torch.cat((x_id, self.dwconv_hw(x_hw), self.dwconv_t(x_t), self.dwconv_f(x_f)), dim=1)


class MB_Deform_Embedding(nn.Module):
    def __init__(self, in_chans=3, embed_dim=768, idx=0):
        super().__init__()
        self.patch_conv = AAConv(in_chans, embed_dim)

    def forward(self, x):
        return self.patch_conv(x)


class Patch_Embed_stage(nn.Module):
    def __init__(self, in_chans, embed_dim, num_path=4, isPool=False, offset_clamp=(-1, 1)):
        super(Patch_Embed_stage, self).__init__()
        self.patch_embeds = nn.ModuleList([
            MB_Deform_Embedding(
                in_chans=in_chans if idx == 0 else embed_dim,
                embed_dim=embed_dim,
                idx=idx,
            )
            for idx in range(num_path)
        ])

    def forward(self, x):
        att_inputs = []
        for pe in self.patch_embeds:
            x = pe(x)
            att_inputs.append(x)
        return att_inputs


class Downsample(nn.Module):
    def __init__(self, input_feat, out_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(input_feat, input_feat, kernel_size=3, stride=1, padding=1, groups=input_feat, bias=False),
            nn.Conv2d(input_feat, out_feat // 4, 1, 1, 0, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, input_feat, out_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(input_feat, input_feat, kernel_size=3, stride=1, padding=1, groups=input_feat, bias=False),
            nn.Conv2d(input_feat, out_feat * 4, 1, 1, 0, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Multi_transformer(nn.Module):
    def __init__(self,
                 dense_channel=64,
                 inp_channels=2,
                 out_channels=2,
                 num_blocks=[4, 4, 4, 4],
                 dec_num_blocks=[4, 4, 4, 4],
                 num_refinement_blocks=2,
                 heads=None,
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias',
                 num_path=[1, 1, 1, 1],
                 dec_num_path=[1, 1, 1, 1],
                 qk_norm=1,
                 offset_clamp=(-1, 1)):
        super(Multi_transformer, self).__init__()
        self.dim = [dense_channel, dense_channel * 2, dense_channel * 3, dense_channel * 4]
        dim = self.dim
        if heads is None:
            heads = [d // 8 for d in dim]
        if len(heads) != 4:
            raise ValueError(f"heads must provide 4 stage values, got {heads}")

        self.patch_embed_encoder_level1 = Patch_Embed_stage(dim[0], dim[0], num_path=num_path[0], isPool=False, offset_clamp=offset_clamp)
        self.encoder_level1 = MF_stage(dim[0], dim[0], num_layers=num_blocks[0], num_heads=heads[0],
                                       ffn_expansion_factor=ffn_expansion_factor, num_path=num_path[0],
                                       bias=False, LayerNorm_type='BiasFree', qk_norm=qk_norm)

        self.down1_2 = Downsample(dim[0], dim[1])
        self.patch_embed_encoder_level2 = Patch_Embed_stage(dim[1], dim[1], num_path=num_path[1], isPool=False, offset_clamp=offset_clamp)
        self.encoder_level2 = MF_stage(dim[1], dim[1], num_layers=num_blocks[1], num_heads=heads[1],
                                       ffn_expansion_factor=ffn_expansion_factor, num_path=num_path[1], bias=False,
                                       LayerNorm_type='BiasFree', qk_norm=qk_norm)

        self.down2_3 = Downsample(dim[1], dim[2])
        self.patch_embed_latent = Patch_Embed_stage(dim[2], dim[2], num_path=num_path[3], isPool=False, offset_clamp=offset_clamp)
        self.latent = MF_stage(dim[2], dim[2], num_layers=num_blocks[3], num_heads=heads[3],
                               ffn_expansion_factor=ffn_expansion_factor, num_path=num_path[3], bias=False,
                               LayerNorm_type='BiasFree', qk_norm=qk_norm)

        self.up3_2 = Upsample(int(dim[2]), dim[1])
        self.reduce_chan_level2 = nn.Sequential(
            nn.Conv2d(dim[1] * 2, dim[1], 1, 1, 0, bias=bias),
        )

        self.patch_embed_decoder_level2 = Patch_Embed_stage(dim[1], dim[1], num_path=dec_num_path[1], isPool=False, offset_clamp=offset_clamp)
        self.decoder_level2 = MF_stage(dim[1], dim[1], num_layers=dec_num_blocks[1], num_heads=heads[1],
                                       ffn_expansion_factor=ffn_expansion_factor, num_path=dec_num_path[1], bias=False,
                                       LayerNorm_type='BiasFree', qk_norm=qk_norm)

        self.up2_1 = Upsample(int(dim[1]), dim[0])
        self.reduce_chan_level1 = nn.Sequential(
            nn.Conv2d(dim[0] * 2, dim[0], 1, 1, 0, bias=bias),
        )

        self.patch_embed_decoder_level1 = Patch_Embed_stage(dim[0], dim[0], num_path=dec_num_path[0], isPool=False, offset_clamp=offset_clamp)
        self.decoder_level1 = MF_stage(dim[0], dim[0], num_layers=dec_num_blocks[0], num_heads=heads[0],
                                       ffn_expansion_factor=ffn_expansion_factor, num_path=dec_num_path[0], bias=False,
                                       LayerNorm_type='BiasFree', qk_norm=qk_norm)

        self.mag_patch_embed_refinement = Patch_Embed_stage(dim[0], dim[0], num_path=dec_num_path[0], isPool=False, offset_clamp=offset_clamp)
        self.mag_refinement = MF_stage(dim[0], dim[0], num_layers=dec_num_blocks[0], num_heads=heads[0],
                                       ffn_expansion_factor=ffn_expansion_factor, num_path=dec_num_path[0], bias=False,
                                       LayerNorm_type='BiasFree', qk_norm=qk_norm)
        self.mag_output = nn.Sequential(
            nn.Conv2d(dim[0], dim[0], kernel_size=3, stride=1, padding=1, bias=False),
        )

        self.pha_patch_embed_refinement = Patch_Embed_stage(dim[0], dim[0], num_path=dec_num_path[0], isPool=False, offset_clamp=offset_clamp)
        self.pha_refinement = MF_stage(dim[0], dim[0], num_layers=dec_num_blocks[0], num_heads=heads[0],
                                       ffn_expansion_factor=ffn_expansion_factor, num_path=dec_num_path[0], bias=False,
                                       LayerNorm_type='BiasFree', qk_norm=qk_norm)
        self.pha_output = nn.Sequential(
            nn.Conv2d(dim[0], dim[0], kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed_encoder_level1(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        inp_enc_level2 = self.patch_embed_encoder_level2(inp_enc_level2)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_latent = self.down2_3(out_enc_level2)
        inp_latent = self.patch_embed_latent(inp_latent)
        latent = self.latent(inp_latent)

        inp_dec_level2 = self.up3_2(latent)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        inp_dec_level2 = self.patch_embed_decoder_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        inp_dec_level1 = self.reduce_chan_level1(inp_dec_level1)
        inp_dec_level1 = self.patch_embed_decoder_level1(inp_dec_level1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        mag_out_dec_level1 = self.mag_patch_embed_refinement(out_dec_level1)
        mag_out_dec_level1 = self.mag_refinement(mag_out_dec_level1)
        mag_out_dec_level1 = self.mag_output(mag_out_dec_level1) + inp_enc_level1

        pha_out_dec_level1 = self.pha_patch_embed_refinement(out_dec_level1)
        pha_out_dec_level1 = self.pha_refinement(pha_out_dec_level1)
        pha_out_dec_level1 = self.pha_output(pha_out_dec_level1) + inp_enc_level1

        return mag_out_dec_level1, pha_out_dec_level1


def count_param(model):
    param_count = 0
    for param in model.parameters():
        param_count += param.view(-1).size()[0]
    return param_count
