"""Neural model registry, architectures and a single-resident model manager.

Honesty policy
--------------
* Every registry entry has a ``status`` computed at runtime: ``ready`` only if the architecture is
  implemented here AND weights are present and load without missing/unexpected keys.
* ``zero_dce_ttt`` needs no pretrained weights: it optimises a Zero-DCE curve network on the input image
  itself using the published zero-reference losses (real neural processing on MPS/CPU).
* Models that are not implemented in this build (Restormer, MPRNet, ...) are listed as ``unavailable``
  with a reason. They are never emulated by a classical filter under the same name.
"""
from __future__ import annotations

import gc
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import MODELS_DIR, process_tiled, torch_device

# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #


class CSDN(nn.Module):  # depthwise-separable conv used by Zero-DCE++
    def __init__(self, i, o):
        super().__init__()
        self.depth_conv = nn.Conv2d(i, i, 3, 1, 1, groups=i)
        self.point_conv = nn.Conv2d(i, o, 1, 1, 0)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class DCENet(nn.Module):
    """Zero-DCE++ curve-estimation network (Li et al., TPAMI 2021). Official layer naming for weight compat."""

    def __init__(self, scale_factor: int = 1, n_iter: int = 8, nf: int = 32):
        super().__init__()
        self.scale_factor, self.n_iter = scale_factor, n_iter
        self.e_conv1 = CSDN(3, nf)
        self.e_conv2 = CSDN(nf, nf)
        self.e_conv3 = CSDN(nf, nf)
        self.e_conv4 = CSDN(nf, nf)
        self.e_conv5 = CSDN(nf * 2, nf)
        self.e_conv6 = CSDN(nf * 2, nf)
        self.e_conv7 = CSDN(nf * 2, 3)

    def alpha_maps(self, x):
        xd = x if self.scale_factor == 1 else F.interpolate(x, scale_factor=1 / self.scale_factor, mode="bilinear", align_corners=True)
        x1 = F.relu(self.e_conv1(xd))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if self.scale_factor != 1:
            r = F.interpolate(r, size=x.shape[-2:], mode="bilinear", align_corners=True)
        return r

    def forward(self, x, return_alpha=False):
        r = self.alpha_maps(x)
        y = x
        for _ in range(self.n_iter):
            y = y + r * (y**2 - y)
        return (y, r) if return_alpha else y


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, 1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c, dw=2, ffn=2):
        super().__init__()
        d = c * dw
        self.conv1 = nn.Conv2d(c, d, 1)
        self.conv2 = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.conv3 = nn.Conv2d(d // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d // 2, d // 2, 1))
        self.sg = SimpleGate()
        f = ffn * c
        self.conv4 = nn.Conv2d(c, f, 1)
        self.conv5 = nn.Conv2d(f // 2, c, 1)
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.beta, self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1)), nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFNet(nn.Module):
    """NAFNet (Chen et al., ECCV 2022, MIT). Same module names as the official implementation."""

    def __init__(self, width=32, middle=12, enc=(2, 2, 4, 8), dec=(2, 2, 2, 2)):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, 1, 1)
        self.ending = nn.Conv2d(width, 3, 3, 1, 1)
        self.encoders, self.decoders, self.ups, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c) for _ in range(middle)])
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        self.pad = 2 ** len(enc)

    def forward(self, inp):
        _, _, H, W = inp.shape
        ph, pw = (-H) % self.pad, (-W) % self.pad
        x0 = F.pad(inp, (0, pw, 0, ph))
        x = self.intro(x0)
        skips = []
        for e, d in zip(self.encoders, self.downs):
            x = e(x)
            skips.append(x)
            x = d(x)
        x = self.middle_blks(x)
        for dcd, up, s in zip(self.decoders, self.ups, skips[::-1]):
            x = dcd(up(x) + s)
        return (self.ending(x) + x0)[:, :, :H, :W]


# --------------------------------------------------------------------------- #
# Restormer (Zamir et al., CVPR 2022) – re-implemented with the official module names so the official
# checkpoints strict-load. Multi-Dconv-head transposed attention (channel attention) + gated-Dconv FFN.
# --------------------------------------------------------------------------- #
class _RLayerNorm(nn.Module):
    def __init__(self, dim, with_bias=True):
        super().__init__()
        self.body = _RLNBody(dim, with_bias)

    def forward(self, x):
        b, c, h, w = x.shape
        y = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return self.body(y).reshape(b, h, w, c).permute(0, 3, 1, 2)


class _RLNBody(nn.Module):
    def __init__(self, dim, with_bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if with_bias else None

    def forward(self, x):
        mu = x.mean(-1, keepdim=True) if self.bias is not None else 0
        var = (x - mu).pow(2).mean(-1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + 1e-5) * self.weight
        return y + self.bias if self.bias is not None else y


class _RFeedForward(nn.Module):
    def __init__(self, dim, expansion=2.66, bias=False):
        super().__init__()
        hid = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, 1, 1, groups=hid * 2, bias=bias)
        self.project_out = nn.Conv2d(hid, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class _RAttention(nn.Module):
    def __init__(self, dim, heads, bias=False):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.heads, c // self.heads, h * w) for t in (q, k, v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        return self.project_out((attn @ v).reshape(b, c, h, w))


class _RBlock(nn.Module):
    def __init__(self, dim, heads, expansion, bias, with_bias_ln):
        super().__init__()
        self.norm1 = _RLayerNorm(dim, with_bias_ln)
        self.attn = _RAttention(dim, heads, bias)
        self.norm2 = _RLayerNorm(dim, with_bias_ln)
        self.ffn = _RFeedForward(dim, expansion, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class _ROverlapPatchEmbed(nn.Module):
    def __init__(self, c_in=3, dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(c_in, dim, 3, 1, 1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class _Body(nn.Module):  # the official checkpoints name these `<module>.body.0.weight`
    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, x):
        return self.body(x)


class Restormer(nn.Module):
    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement=4, heads=(1, 2, 4, 8), expansion=2.66, bias=False, with_bias_ln=True):
        super().__init__()
        mk = lambda d, h, n: nn.Sequential(*[_RBlock(d, h, expansion, bias, with_bias_ln) for _ in range(n)])
        down = lambda c: _Body(nn.Sequential(nn.Conv2d(c, c // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2)))
        up = lambda c: _Body(nn.Sequential(nn.Conv2d(c, c * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2)))
        self.patch_embed = _ROverlapPatchEmbed(3, dim, bias)
        self.encoder_level1 = mk(dim, heads[0], num_blocks[0]); self.down1_2 = down(dim)
        self.encoder_level2 = mk(dim * 2, heads[1], num_blocks[1]); self.down2_3 = down(dim * 2)
        self.encoder_level3 = mk(dim * 4, heads[2], num_blocks[2]); self.down3_4 = down(dim * 4)
        self.latent = mk(dim * 8, heads[3], num_blocks[3])
        self.up4_3 = up(dim * 8); self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = mk(dim * 4, heads[2], num_blocks[2])
        self.up3_2 = up(dim * 4); self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = mk(dim * 2, heads[1], num_blocks[1])
        self.up2_1 = up(dim * 2)
        self.decoder_level1 = mk(dim * 2, heads[0], num_blocks[0])
        self.refinement = mk(dim * 2, heads[0], num_refinement)
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=bias)

    def forward(self, inp):
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        z = self.latent(self.down3_4(e3))
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(z), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        return self.output(self.refinement(d1)) + inp


# --------------------------------------------------------------------------- #
# MPRNet (Zamir et al., CVPR 2021) – multi-stage progressive restoration, re-implemented with the official
# module names (deblurring configuration: n_feat=96, 3 stages, 4->2->1 patch hierarchy).
# --------------------------------------------------------------------------- #
def _mconv(i, o, k, bias=False, stride=1):
    return nn.Conv2d(i, o, k, padding=k // 2, bias=bias, stride=stride)


class _CALayer(nn.Module):
    def __init__(self, ch, reduction=16, bias=False):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(ch, ch // reduction, 1, bias=bias), nn.ReLU(inplace=True), nn.Conv2d(ch // reduction, ch, 1, bias=bias), nn.Sigmoid())

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class _CAB(nn.Module):
    def __init__(self, n, k, red, bias, act):
        super().__init__()
        self.body = nn.Sequential(_mconv(n, n, k, bias), act, _mconv(n, n, k, bias))
        self.CA = _CALayer(n, red, bias)

    def forward(self, x):
        return self.CA(self.body(x)) + x


class _SAM(nn.Module):
    def __init__(self, n, k, bias):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = _mconv(n, n, k, bias), _mconv(n, 3, k, bias), _mconv(3, n, k, bias)

    def forward(self, x, x_img):
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img
        return x1 * torch.sigmoid(self.conv3(img)) + x, img


class _MDown(nn.Module):
    def __init__(self, c, s):
        super().__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode="bilinear", align_corners=False), nn.Conv2d(c, c + s, 1, bias=False))

    def forward(self, x):
        return self.down(x)


class _MUp(nn.Module):
    def __init__(self, c, s):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(c + s, c, 1, bias=False))

    def forward(self, x):
        return self.up(x)


class _MSkipUp(_MUp):
    def forward(self, x, y):
        return self.up(x) + y


class _MEncoder(nn.Module):
    def __init__(self, n, k, red, act, bias, s, csff):
        super().__init__()
        mk = lambda c: nn.Sequential(*[_CAB(c, k, red, bias, act) for _ in range(2)])
        self.encoder_level1, self.encoder_level2, self.encoder_level3 = mk(n), mk(n + s), mk(n + 2 * s)
        self.down12, self.down23 = _MDown(n, s), _MDown(n + s, s)
        if csff:
            for i, c in enumerate((n, n + s, n + 2 * s), 1):
                setattr(self, f"csff_enc{i}", nn.Conv2d(c, c, 1, bias=bias))
                setattr(self, f"csff_dec{i}", nn.Conv2d(c, c, 1, bias=bias))

    def forward(self, x, enc=None, dec=None):
        fuse = enc is not None and dec is not None
        e1 = self.encoder_level1(x)
        if fuse:
            e1 = e1 + self.csff_enc1(enc[0]) + self.csff_dec1(dec[0])
        e2 = self.encoder_level2(self.down12(e1))
        if fuse:
            e2 = e2 + self.csff_enc2(enc[1]) + self.csff_dec2(dec[1])
        e3 = self.encoder_level3(self.down23(e2))
        if fuse:
            e3 = e3 + self.csff_enc3(enc[2]) + self.csff_dec3(dec[2])
        return [e1, e2, e3]


class _MDecoder(nn.Module):
    def __init__(self, n, k, red, act, bias, s):
        super().__init__()
        mk = lambda c: nn.Sequential(*[_CAB(c, k, red, bias, act) for _ in range(2)])
        self.decoder_level1, self.decoder_level2, self.decoder_level3 = mk(n), mk(n + s), mk(n + 2 * s)
        self.skip_attn1, self.skip_attn2 = _CAB(n, k, red, bias, act), _CAB(n + s, k, red, bias, act)
        self.up21, self.up32 = _MSkipUp(n, s), _MSkipUp(n + s, s)

    def forward(self, outs):
        e1, e2, e3 = outs
        d3 = self.decoder_level3(e3)
        d2 = self.decoder_level2(self.up32(d3, self.skip_attn2(e2)))
        d1 = self.decoder_level1(self.up21(d2, self.skip_attn1(e1)))
        return [d1, d2, d3]


class _ORB(nn.Module):
    def __init__(self, n, k, red, act, bias, num_cab):
        super().__init__()
        self.body = nn.Sequential(*[_CAB(n, k, red, bias, act) for _ in range(num_cab)], _mconv(n, n, k))

    def forward(self, x):
        return self.body(x) + x


class _ORSNet(nn.Module):
    def __init__(self, n, so, k, red, act, bias, s, num_cab):
        super().__init__()
        self.orb1, self.orb2, self.orb3 = (_ORB(n + so, k, red, act, bias, num_cab) for _ in range(3))
        self.up_enc1, self.up_dec1 = _MUp(n, s), _MUp(n, s)
        self.up_enc2 = nn.Sequential(_MUp(n + s, s), _MUp(n, s))
        self.up_dec2 = nn.Sequential(_MUp(n + s, s), _MUp(n, s))
        for i in (1, 2, 3):
            setattr(self, f"conv_enc{i}", nn.Conv2d(n, n + so, 1, bias=bias))
            setattr(self, f"conv_dec{i}", nn.Conv2d(n, n + so, 1, bias=bias))

    def forward(self, x, enc, dec):
        x = self.orb1(x)
        x = x + self.conv_enc1(enc[0]) + self.conv_dec1(dec[0])
        x = self.orb2(x)
        x = x + self.conv_enc2(self.up_enc1(enc[1])) + self.conv_dec2(self.up_dec1(dec[1]))
        x = self.orb3(x)
        return x + self.conv_enc3(self.up_enc2(enc[2])) + self.conv_dec3(self.up_dec2(dec[2]))


class MPRNet(nn.Module):
    """Deblurring config. Input H and W must be multiples of 8 (handled by process_tiled(multiple=16))."""

    def __init__(self, n_feat=96, s_unet=48, s_ors=32, num_cab=8, k=3, red=4, bias=False):
        super().__init__()
        act = nn.PReLU()  # one shared PReLU, as in the official code
        sh = lambda: nn.Sequential(_mconv(3, n_feat, k, bias), _CAB(n_feat, k, red, bias, act))
        self.shallow_feat1, self.shallow_feat2, self.shallow_feat3 = sh(), sh(), sh()
        self.stage1_encoder = _MEncoder(n_feat, k, red, act, bias, s_unet, csff=False)
        self.stage1_decoder = _MDecoder(n_feat, k, red, act, bias, s_unet)
        self.stage2_encoder = _MEncoder(n_feat, k, red, act, bias, s_unet, csff=True)
        self.stage2_decoder = _MDecoder(n_feat, k, red, act, bias, s_unet)
        self.stage3_orsnet = _ORSNet(n_feat, s_ors, k, red, act, bias, s_unet, num_cab)
        self.sam12, self.sam23 = _SAM(n_feat, 1, bias), _SAM(n_feat, 1, bias)
        self.concat12 = _mconv(n_feat * 2, n_feat, k, bias)
        self.concat23 = _mconv(n_feat * 2, n_feat + s_ors, k, bias)
        self.tail = _mconv(n_feat + s_ors, 3, k, bias)

    def forward(self, x3_img):
        H, W = x3_img.shape[2:]
        top, bot = x3_img[:, :, : H // 2], x3_img[:, :, H // 2:]
        quads = [top[..., : W // 2], top[..., W // 2:], bot[..., : W // 2], bot[..., W // 2:]]
        f1 = [self.stage1_encoder(self.shallow_feat1(q)) for q in quads]
        f1_top = [torch.cat((a, b), 3) for a, b in zip(f1[0], f1[1])]
        f1_bot = [torch.cat((a, b), 3) for a, b in zip(f1[2], f1[3])]
        r1_top, r1_bot = self.stage1_decoder(f1_top), self.stage1_decoder(f1_bot)
        s2_top, _ = self.sam12(r1_top[0], top)
        s2_bot, _ = self.sam12(r1_bot[0], bot)
        x2_top = self.concat12(torch.cat([self.shallow_feat2(top), s2_top], 1))
        x2_bot = self.concat12(torch.cat([self.shallow_feat2(bot), s2_bot], 1))
        f2_top = self.stage2_encoder(x2_top, f1_top, r1_top)
        f2_bot = self.stage2_encoder(x2_bot, f1_bot, r1_bot)
        f2 = [torch.cat((a, b), 2) for a, b in zip(f2_top, f2_bot)]
        r2 = self.stage2_decoder(f2)
        s3, _ = self.sam23(r2[0], x3_img)
        x3 = self.concat23(torch.cat([self.shallow_feat3(x3_img), s3], 1))
        return self.tail(self.stage3_orsnet(x3, f2, r2)) + x3_img


# --------------------------------------------------------------------------- #
# RetinexNet (Wei et al., BMVC 2018) – Decom-Net + Relight-Net, layer names follow the PyTorch port
# aasharma90/RetinexNet_PyTorch whose checkpoints we load (original is TensorFlow).
# --------------------------------------------------------------------------- #
class _DecomNet(nn.Module):
    def __init__(self, ch=64, k=3):
        super().__init__()
        rp = dict(padding_mode="replicate")
        self.net1_conv0 = nn.Conv2d(4, ch, k * 3, padding=4, **rp)
        layers = []
        for _ in range(5):
            layers += [nn.Conv2d(ch, ch, k, padding=1, **rp), nn.ReLU()]
        self.net1_convs = nn.Sequential(*layers)
        self.net1_recon = nn.Conv2d(ch, 4, k, padding=1, **rp)

    def forward(self, x):
        x = torch.cat((x.max(dim=1, keepdim=True)[0], x), 1)
        o = self.net1_recon(self.net1_convs(self.net1_conv0(x)))
        return torch.sigmoid(o[:, 0:3]), torch.sigmoid(o[:, 3:4])


class _RelightNet(nn.Module):
    def __init__(self, ch=64, k=3):
        super().__init__()
        rp = dict(padding_mode="replicate")
        self.net2_conv0_1 = nn.Conv2d(4, ch, k, padding=1, **rp)
        self.net2_conv1_1 = nn.Conv2d(ch, ch, k, stride=2, padding=1, **rp)
        self.net2_conv1_2 = nn.Conv2d(ch, ch, k, stride=2, padding=1, **rp)
        self.net2_conv1_3 = nn.Conv2d(ch, ch, k, stride=2, padding=1, **rp)
        self.net2_deconv1_1 = nn.Conv2d(ch * 2, ch, k, padding=1, **rp)
        self.net2_deconv1_2 = nn.Conv2d(ch * 2, ch, k, padding=1, **rp)
        self.net2_deconv1_3 = nn.Conv2d(ch * 2, ch, k, padding=1, **rp)
        self.net2_fusion = nn.Conv2d(ch * 3, ch, 1, padding=1, **rp)
        self.net2_output = nn.Conv2d(ch, 1, 3, padding=0)

    def forward(self, L, R):
        up = lambda t, ref: F.interpolate(t, size=ref.shape[2:])
        o0 = self.net2_conv0_1(torch.cat((R, L), 1))
        o1 = F.relu(self.net2_conv1_1(o0))
        o2 = F.relu(self.net2_conv1_2(o1))
        o3 = F.relu(self.net2_conv1_3(o2))
        d1 = F.relu(self.net2_deconv1_1(torch.cat((up(o3, o2), o2), 1)))
        d2 = F.relu(self.net2_deconv1_2(torch.cat((up(d1, o1), o1), 1)))
        d3 = F.relu(self.net2_deconv1_3(torch.cat((up(d2, o0), o0), 1)))
        fus = self.net2_fusion(torch.cat((up(d1, R), up(d2, R), d3), 1))
        return self.net2_output(fus)


class RetinexNet(nn.Module):
    """Inference wrapper: decompose, relight the illumination, recombine S = R * I_delta."""

    def __init__(self):
        super().__init__()
        self.DecomNet, self.RelightNet = _DecomNet(), _RelightNet()

    def forward(self, low):
        R, L = self.DecomNet(low)
        d = self.RelightNet(L, R)
        return R * torch.cat((d, d, d), 1)


# --------------------------------------------------------------------------- #
# AHDRNet (Yan et al., CVPR 2019) – attention-guided ghost-free HDR merge from 3 aligned exposures.
# --------------------------------------------------------------------------- #
class _DilDense(nn.Module):
    def __init__(self, c, g):
        super().__init__()
        self.conv = nn.Conv2d(c, g, 3, padding=2, dilation=2)

    def forward(self, x):
        return torch.cat((x, F.relu(self.conv(x))), 1)


class _DRDB(nn.Module):
    def __init__(self, c, n, g):
        super().__init__()
        self.dense_layers = nn.Sequential(*[_DilDense(c + i * g, g) for i in range(n)])
        self.conv_1x1 = nn.Conv2d(c + n * g, c, 1)

    def forward(self, x):
        return self.conv_1x1(self.dense_layers(x)) + x


class AHDR(nn.Module):
    def __init__(self, nChannel=6, nDenselayer=6, nFeat=64, growthRate=32):
        super().__init__()
        c = nFeat
        self.conv1 = nn.Conv2d(nChannel, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c * 3, c, 3, padding=1)
        self.att11, self.att12 = nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.Conv2d(c * 2, c, 3, padding=1)
        self.attConv1 = nn.Conv2d(c, c, 3, padding=1)
        self.att31, self.att32 = nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.Conv2d(c * 2, c, 3, padding=1)
        self.attConv3 = nn.Conv2d(c, c, 3, padding=1)
        self.RDB1, self.RDB2, self.RDB3 = (_DRDB(c, nDenselayer, growthRate) for _ in range(3))
        self.GFF_1x1, self.GFF_3x3 = nn.Conv2d(c * 3, c, 1), nn.Conv2d(c, c, 3, padding=1)
        self.conv_up = nn.Conv2d(c, c, 3, padding=1)
        self.conv3 = nn.Conv2d(c, 3, 3, padding=1)
        self.relu = nn.LeakyReLU()

    def forward(self, x1, x2, x3):
        f1, f2, f3 = (self.relu(self.conv1(x)) for x in (x1, x2, x3))
        f1 = f1 * torch.sigmoid(self.att12(self.relu(self.att11(torch.cat((f1, f2), 1)))))
        f3 = f3 * torch.sigmoid(self.att32(self.relu(self.att31(torch.cat((f3, f2), 1)))))
        f0 = self.conv2(torch.cat((f1, f2, f3), 1))
        r1 = self.RDB1(f0); r2 = self.RDB2(r1); r3 = self.RDB3(r2)
        fgf = self.GFF_3x3(self.GFF_1x1(torch.cat((r1, r2, r3), 1)))
        return torch.sigmoid(self.conv3(self.conv_up(fgf + f2)))


# --------------------------------------------------------------------------- #
# DeblurGAN-v2 (Kupyn et al., ICCV 2019), FPN-Inception generator. Follows the official VITA-Group code; the
# InceptionResNetV2 backbone comes from the `pretrainedmodels` package (architecture only, no ImageNet download).
# --------------------------------------------------------------------------- #
class _InstanceStatsNorm(nn.InstanceNorm2d):
    """Official inference runs these layers in train mode (per-image statistics). Same keys as the checkpoint
    (running_mean/var/num_batches_tracked) but the running statistics are ignored."""

    def forward(self, x):
        return F.instance_norm(x, None, None, None, None, True, 0.0, self.eps)


def _gv2_norm(c):
    return _InstanceStatsNorm(c, affine=False, track_running_stats=True)


class _GV2Head(nn.Module):
    def __init__(self, i, m, o):
        super().__init__()
        self.block0 = nn.Conv2d(i, m, 3, padding=1, bias=False)
        self.block1 = nn.Conv2d(m, o, 3, padding=1, bias=False)

    def forward(self, x):
        return F.relu(self.block1(F.relu(self.block0(x))))


class _GV2FPN(nn.Module):
    def __init__(self, nf=256):
        super().__init__()
        from pretrainedmodels import inceptionresnetv2

        self.inception = inceptionresnetv2(num_classes=1000, pretrained=None)
        inc = self.inception
        self.enc0 = inc.conv2d_1a
        self.enc1 = nn.Sequential(inc.conv2d_2a, inc.conv2d_2b, inc.maxpool_3a)
        self.enc2 = nn.Sequential(inc.conv2d_3b, inc.conv2d_4a, inc.maxpool_5a)
        self.enc3 = nn.Sequential(inc.mixed_5b, inc.repeat, inc.mixed_6a)
        self.enc4 = nn.Sequential(inc.repeat_1, inc.mixed_7a)
        td = lambda: nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), _gv2_norm(nf), nn.ReLU(inplace=True))
        self.td1, self.td2, self.td3 = td(), td(), td()
        self.pad = nn.ReflectionPad2d(1)
        self.lateral4, self.lateral3 = nn.Conv2d(2080, nf, 1, bias=False), nn.Conv2d(1088, nf, 1, bias=False)
        self.lateral2, self.lateral1 = nn.Conv2d(192, nf, 1, bias=False), nn.Conv2d(64, nf, 1, bias=False)
        self.lateral0 = nn.Conv2d(32, nf // 2, 1, bias=False)

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(e0); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        l4, l3 = self.pad(self.lateral4(e4)), self.pad(self.lateral3(e3))
        l2, l1, l0 = self.lateral2(e2), self.pad(self.lateral1(e1)), self.lateral0(e0)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")
        m4 = l4
        m3 = self.td1(l3 + up(m4))
        m2 = self.td2(F.pad(l2, (1, 2, 1, 2), "reflect") + up(m3))
        m1 = self.td3(l1 + up(m2))
        return F.pad(l0, (0, 1, 0, 1), "reflect"), m1, m2, m3, m4


class DeblurGANv2(nn.Module):
    """Inference wrapper: [0,1] RGB in/out; pads to a multiple of 32 internally."""

    def __init__(self, nf=128, nf_fpn=256):
        super().__init__()
        self.fpn = _GV2FPN(nf_fpn)
        self.head1, self.head2, self.head3, self.head4 = (_GV2Head(nf_fpn, nf, nf) for _ in range(4))
        self.smooth = nn.Sequential(nn.Conv2d(4 * nf, nf, 3, padding=1), _gv2_norm(nf), nn.ReLU())
        self.smooth2 = nn.Sequential(nn.Conv2d(nf, nf // 2, 3, padding=1), _gv2_norm(nf // 2), nn.ReLU())
        self.final = nn.Conv2d(nf // 2, 3, 3, padding=1)

    def train(self, mode: bool = True):
        """The official inference script runs the whole generator with ``model.train(True)``: BatchNorm layers of the
        Inception backbone then use the statistics of the image being processed. Without this the output is much worse
        (17.2 dB vs 26.2 dB on a test blur). We keep that behaviour after ``.eval()`` and freeze the stored statistics."""
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train(True)
                m.momentum = 0.0
        return self

    def _core(self, x):
        up = lambda t, k: F.interpolate(t, scale_factor=k, mode="nearest")
        m0, m1, m2, m3, m4 = self.fpn(x)
        m4, m3, m2, m1 = up(self.head4(m4), 8), up(self.head3(m3), 4), up(self.head2(m2), 2), self.head1(m1)
        sm = up(self.smooth(torch.cat([m4, m3, m2, m1], 1)), 2)
        sm = up(self.smooth2(sm + m0), 2)
        return torch.clamp(torch.tanh(self.final(sm)) + x, -1, 1)

    def forward(self, x01):
        h, w = x01.shape[2:]
        ph, pw = (-h) % 32, (-w) % 32
        x = F.pad(x01 * 2 - 1, (0, pw, 0, ph), "reflect") if (ph or pw) else x01 * 2 - 1
        return ((self._core(x)[:, :, :h, :w]) + 1) / 2


# --------------------------------------------------------------------------- #
# DeepISP-style network (Schwartz et al., TIP 2019 architecture idea) and HDRNet-style bilateral-grid network
# (Gharbi et al., SIGGRAPH 2017 architecture idea). NO public pretrained weights exist for either, so both are
# trained LOCALLY by scripts/train_unet.py on synthetic data: demonstration-grade and labelled as such.
# --------------------------------------------------------------------------- #
class DeepISPNet(nn.Module):
    """Low-level: 15 residual 3x3 conv layers (local demosaic/denoise corrections). High-level: strided conv stack ->
    global pooling -> per-image 3x4 affine colour transform applied to the low-level output."""

    def __init__(self, ch=48, n=15):
        super().__init__()
        layers = [nn.Conv2d(3, ch, 3, padding=1), nn.ReLU()]
        for _ in range(n - 2):
            layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        layers += [nn.Conv2d(ch, 3, 3, padding=1)]
        self.low = nn.Sequential(*layers)
        self.high = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 12))
        nn.init.zeros_(self.high[-1].weight)
        with torch.no_grad():
            self.high[-1].bias.copy_(torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], dtype=torch.float32))

    def forward(self, x):
        y = x + self.low(x)
        t = self.high(y).view(-1, 3, 4, 1, 1)
        return (t[:, :, :3] * y[:, None]).sum(2) + t[:, :, 3]


class HDRNet(nn.Module):
    """Bilateral-grid coefficient predictor on a 256x256 copy (16x16x8 grid of 3x4 affine colour transforms), a learned
    guide map, and trilinear slicing at full resolution (2D grid_sample + explicit depth interpolation: MPS friendly)."""

    def __init__(self, grid=16, depth=8, low=256):
        super().__init__()
        self.depth, self.low = depth, low
        c = [3, 8, 16, 32, 64]
        self.splat = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 3, 2, 1), nn.ReLU())])  # 256 -> 16
        self.g1 = nn.Sequential(nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU())  # 16 -> 4
        self.g2 = nn.Sequential(nn.Flatten(), nn.Linear(64 * 16, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))
        self.l1 = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1))
        self.pred = nn.Conv2d(64, 12 * depth, 1)
        self.ccm = nn.Conv2d(3, 3, 1)
        self.curve_a = nn.Parameter(torch.full((3, 16), 1.0 / 16 * 1.0))
        self.curve_b = nn.Parameter(torch.zeros(3, 1))
        self.mix = nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            self.ccm.weight.copy_(torch.eye(3).view(3, 3, 1, 1)); self.ccm.bias.zero_()
            self.mix.weight.fill_(1 / 3); self.mix.bias.zero_()
            self.pred.weight.mul_(0.1)
            b = torch.zeros(12, depth); b[0], b[5], b[10] = 1, 1, 1  # identity affine at init
            self.pred.bias.copy_(b.reshape(-1))

    def forward(self, x):
        n, _, H, W = x.shape
        small = F.interpolate(x, size=(self.low, self.low), mode="bilinear", align_corners=False)
        f = self.splat(small)
        fused = F.relu(self.l1(f) + self.g2(self.g1(f))[:, :, None, None])
        coef = self.pred(fused)  # (n, 12*D, 16, 16)
        g = self.ccm(x)
        knots = torch.linspace(0, 1, 17, device=x.device, dtype=x.dtype)[:-1].view(1, 1, 16, 1, 1)
        g = (self.curve_a.view(1, 3, 16, 1, 1).to(x.dtype) * F.relu(g[:, :, None] - knots)).sum(2) + self.curve_b.view(1, 3, 1, 1).to(x.dtype)
        g = torch.clamp(self.mix(g), 0, 1)  # (n,1,H,W)
        ys = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype)
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], -1)[None].expand(n, H, W, 2)
        sl = F.grid_sample(coef, grid, mode="bilinear", padding_mode="border", align_corners=True).view(n, 12, self.depth, H, W)
        z = g * (self.depth - 1)
        w = F.relu(1 - (z[:, :, None] - torch.arange(self.depth, device=x.device, dtype=x.dtype).view(1, 1, -1, 1, 1)).abs())  # (n,1,D,H,W)
        a = (sl * w).sum(2).view(n, 3, 4, H, W)
        return (a[:, :, :3] * x[:, None]).sum(2) + a[:, :, 3]


def hdrnet_prepare(rad: np.ndarray) -> np.ndarray:
    """Exposure-normalise a linear radiance map (geometric-mean key 0.18) and log-compress it for the HDRNet-style net."""
    y = np.maximum(rad @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-6)
    r = rad / np.exp(np.mean(np.log(y))) * 0.18
    return r.astype(np.float32)


def hdrnet_input(rad_norm: np.ndarray) -> np.ndarray:
    return (np.log1p(10.0 * np.maximum(rad_norm, 0)) / np.log1p(10.0 * 64)).astype(np.float32)


class UNet(nn.Module):
    """Compact residual U-Net (trainable locally with scripts/train_unet.py)."""

    def __init__(self, base=24, depth=3):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GELU())

        chs = [base * 2**i for i in range(depth + 1)]
        self.inc = blk(3, chs[0])
        self.down = nn.ModuleList([blk(chs[i], chs[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, 2) for i in reversed(range(depth))])
        self.upb = nn.ModuleList([blk(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(chs[0], 3, 1)
        self.depth = depth

    def forward(self, x):
        s = [self.inc(x)]
        for d in self.down:
            s.append(d(F.max_pool2d(s[-1], 2)))
        y = s.pop()
        for u, b in zip(self.up, self.upb):
            y = b(torch.cat([u(y), s.pop()], 1))
        return x + self.out(y)


# --------------------------------------------------------------------------- #
# Zero-reference losses (Zero-DCE) for test-time optimisation
# --------------------------------------------------------------------------- #
def _l_spa(enh, org):
    k = lambda v: torch.tensor(v, dtype=enh.dtype, device=enh.device).view(1, 1, 3, 3)
    kl, kr, ku, kd = k([[0, 0, 0], [-1, 1, 0], [0, 0, 0]]), k([[0, 0, 0], [0, 1, -1], [0, 0, 0]]), k([[0, -1, 0], [0, 1, 0], [0, 0, 0]]), k([[0, 0, 0], [0, 1, 0], [0, -1, 0]])
    om, em = F.avg_pool2d(org.mean(1, keepdim=True), 4), F.avg_pool2d(enh.mean(1, keepdim=True), 4)
    tot = 0
    for kk in (kl, kr, ku, kd):
        tot = tot + ((F.conv2d(om, kk, padding=1).abs() - F.conv2d(em, kk, padding=1).abs()) ** 2).mean()
    return tot


def _l_exp(enh, mean_val=0.6, patch=16):
    return ((F.avg_pool2d(enh.mean(1, keepdim=True), patch) - mean_val) ** 2).mean()


def _l_col(enh):
    m = enh.mean((2, 3))
    r, g, b = m[:, 0], m[:, 1], m[:, 2]
    return (((r - g) ** 2 + (r - b) ** 2 + (b - g) ** 2) ** 0.5).mean()


def _l_tv(a):
    h, w = a.shape[-2:]
    return (((a[..., 1:, :] - a[..., :-1, :]) ** 2).mean() + ((a[..., :, 1:] - a[..., :, :-1]) ** 2).mean()) * 2


def zero_dce_test_time(img: np.ndarray, iters: int = 60, target_exposure: float = 0.55, lr: float = 2e-3, max_side: int = 768, seed: int = 0, progress=None) -> Dict:
    """Fit a Zero-DCE++ curve network to *this image* with zero-reference losses and apply it.

    Optimisation runs at <= max_side (curves are smooth), then the estimated alpha maps are upsampled
    and applied at full resolution, so cost is independent of image size.
    """
    torch.manual_seed(seed)
    dev = torch_device()
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    import cv2

    small = cv2.resize(img, (max(16, int(w * s)), max(16, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    x = torch.from_numpy(small.transpose(2, 0, 1)[None].copy()).to(dev)
    net = DCENet(scale_factor=1).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    for i in range(iters):
        y, a = net(x, return_alpha=True)
        loss = 20 * _l_tv(a) + _l_spa(y, x) + 10 * _l_exp(y, target_exposure) + 5 * _l_col(y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss.item()))
        if progress and i % 10 == 0:
            progress(i / iters)
    with torch.no_grad():
        full = torch.from_numpy(img.transpose(2, 0, 1)[None].copy()).to(dev)
        r = net.alpha_maps(x)
        r = F.interpolate(r, size=(h, w), mode="bilinear", align_corners=True)
        y = full
        for _ in range(net.n_iter):
            y = y + r * (y**2 - y)
        out = y[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
    del net, opt, x, full
    _free()
    return {"image": out, "loss_first": hist[0], "loss_last": hist[-1], "device": str(dev), "iters": iters}


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
UNAVAILABLE_REASON = (
    "Architecture not implemented in this build and no verifiable pretrained weights are bundled. "
    "It is listed for transparency and is never emulated by a classical filter."
)

REGISTRY: Dict[str, Dict] = {
    # --- Night mode ---------------------------------------------------------
    "zero_dce_ttt": dict(label="Zero-DCE (test-time, zero-reference)", tasks=["night"], kind="builtin", license="Own implementation of Li et al. losses/arch (research use; paper: TPAMI 2021)", needs_weights=False,
                         note="Trains the curve network on the input image at runtime; no pretrained weights."),
    "zero_dce_pp": dict(label="Zero-DCE++ (pretrained)", tasks=["night"], kind="weights", file="zero_dce_pp.pth", license="Source repo has NO LICENSE file: academic use only, do not redistribute weights",
                        note="Official Epoch99.pth via scripts/download_models.py"),
    "zero_dce_pp_mlx": dict(label="Zero-DCE++ (native MLX, Apple GPU)", tasks=["night"], kind="mlx", file="zero_dce_pp.pth", license="Same weights/licence as zero_dce_pp (no LICENSE file: academic use only)",
                            note="Same official checkpoint run through a native MLX re-implementation (no PyTorch at inference); validated numerically against the PyTorch path"),
    "zero_dce_pp_coreml": dict(label="Zero-DCE++ (Core ML, ANE/GPU)", tasks=["night"], kind="coreml", file="zero_dce_pp.pth", license="Same weights/licence as zero_dce_pp (no LICENSE file: academic use only)",
                               note="Converted on first use per image size with coremltools from the official checkpoint; Core ML picks ANE/GPU/CPU"),
    "unet_night": dict(label="U-Net (locally trained)", tasks=["night"], kind="weights", file="unet_night.pt", license="Weights trained locally by scripts/train_unet.py on synthetic degradations", note="See docs/METHODOLOGY.md for limits"),
    "nafnet_night": dict(label="NAFNet-width32", tasks=["night", "denoise"], kind="weights", file="nafnet_sidd32.pth", license="MIT (megvii-research/NAFNet)", note="Official SIDD-width32 weights (hash-pinned HF mirror via scripts/download_models.py). SIDD is a denoiser: it runs on the auto-gained input"),
    "retinexnet": dict(label="RetinexNet (Decom + Relight)", tasks=["night"], kind="weights", file="retinexnet_decom.pth", files={"DecomNet": "retinexnet_decom.pth", "RelightNet": "retinexnet_relight.pth"},
                       license="No LICENSE file in aasharma90/RetinexNet_PyTorch (original weichen582/RetinexNet is MIT): treat as research use, do not redistribute", note="PyTorch-port checkpoints (step 9200); trained on LOL; feeds the denoised dark image"),
    "restormer_denoise": dict(label="Restormer (real denoising)", tasks=["night", "denoise"], kind="weights", file="restormer_real_denoising.pth", license="Academic/non-commercial research use (swz30/Restormer; official GitHub release)", note="Official real_denoising.pth (SIDD). Runs on the auto-gained input like NAFNet"),
    "diffusion_light": dict(label="Lightweight diffusion enhancement", tasks=["night"], kind="unavailable", license="n/a", note="Not implemented: no small pretrained low-light diffusion model fit the machine's free disk (about 2 GB) during development."),
    # --- HDR ----------------------------------------------------------------
    "hdrnet": dict(label="HDRNet-style bilateral-grid tone mapper (locally trained)", tasks=["hdr"], kind="weights", file="hdrnet.pt", license="Architecture after Gharbi et al. 2017; weights trained locally by scripts/train_unet.py", note="No public weights exist. Distilled from this app's Durand tone mapper on synthetic radiance maps (not a retouching dataset): its quality = fidelity to that teacher"),
    "ahdrnet": dict(label="AHDRNet (attention-guided HDR merge)", tasks=["hdr"], kind="weights", file="ahdrnet.pt", license="No LICENSE file in qingsenyangit/AHDRNet: research use only, do not redistribute", note="Official trained-model/ahdr_model.pt; needs exactly 3 frames; trained on Kalantari data"),
    # --- ISP ----------------------------------------------------------------
    "unet_isp": dict(label="U-Net ISP (locally trained)", tasks=["isp"], kind="weights", file="unet_isp.pt", license="Trained locally", note="Learns demosaic+denoise residual on synthetic mosaics"),
    "light_cnn_isp": dict(label="Lightweight CNN ISP (locally trained)", tasks=["isp"], kind="weights", file="light_cnn_isp.pt", license="Trained locally", note="Small U-Net (base=12)"),
    "deepisp": dict(label="DeepISP-style network (locally trained)", tasks=["isp"], kind="weights", file="deepisp.pt", license="Architecture idea after Schwartz et al. 2019; weights trained locally", note="Authors released no weights. Trained on synthetic RAW (bilinear demosaic + noise -> clean camera-space RGB) like the other local ISP nets"),
    "pynet": dict(label="PyNET (RAW->RGB, replaces the whole ISP)", tasks=["isp"], kind="weights", file="pynet_level_0.pth", license="CC BY-NC-SA 4.0 (aiff22/pynet-pytorch): non-commercial research only, do not redistribute", note="Official level-0 checkpoint trained on Huawei P20 RAW -> Canon 5D photos (Zurich dataset); end-to-end, so every manual ISP stage is bypassed. Out of domain on other sensors"),
    # --- Deblur -------------------------------------------------------------
    "unet_deblur": dict(label="U-Net deblur (locally trained)", tasks=["deblur"], kind="weights", file="unet_deblur.pt", license="Trained locally", note="Trained on synthetic motion blur"),
    "nafnet_deblur": dict(label="NAFNet-GoPro-width32", tasks=["deblur"], kind="weights", file="nafnet_gopro32.pth", license="MIT (megvii-research/NAFNet)", note="Official GoPro-width32 (hash-pinned HF mirror). Trained on real GoPro blur, not on synthetic PSFs"),
    "restormer_deblur": dict(label="Restormer (motion deblurring)", tasks=["deblur"], kind="weights", file="restormer_motion_deblurring.pth", license="Academic/non-commercial research use (swz30/Restormer; official GitHub release)", note="Official motion_deblurring.pth (GoPro/HIDE/RealBlur)"),
    "mprnet": dict(label="MPRNet (deblurring)", tasks=["deblur"], kind="weights", file="mprnet_deblurring.pth", license="Academic public licence (swz30/MPRNet); weights fetched from a single third-party HF mirror (hash recorded, no second source)", note="GoPro-trained deblurring checkpoint"),
    "deblurgan_v2": dict(label="DeblurGAN-v2 (FPN-Inception)", tasks=["deblur"], kind="weights", file="deblurgan_v2_fpn_inception.h5", license="VITA-Group/DeblurGANv2: BSD-3 per its README (no LICENSE file detected): research use, do not redistribute; weights from a single third-party HF mirror", note="Official fpn_inception checkpoint (GoPro); InstanceNorm uses per-image statistics as in official inference"),
    "raft": dict(label="RAFT-small optical flow (torchvision)", tasks=["flow"], kind="torchvision", license="BSD-3 (torchvision) / BSD-3 (princeton-vl/RAFT)", note="Weights fetched by torchvision on first use"),
}

NAF_CFG = {
    "nafnet_night": dict(width=32, middle=12, enc=(2, 2, 4, 8), dec=(2, 2, 2, 2)),
    "nafnet_deblur": dict(width=32, middle=1, enc=(1, 1, 1, 28), dec=(1, 1, 1, 1)),
}


def _build(name: str) -> nn.Module:
    if name == "zero_dce_pp":
        return DCENet(scale_factor=12)
    if name in NAF_CFG:
        return NAFNet(**NAF_CFG[name])
    if name == "restormer_denoise":
        return Restormer(with_bias_ln=False)  # real_denoising.yml: LayerNorm_type BiasFree
    if name == "deepisp":
        return DeepISPNet()
    if name == "hdrnet":
        return HDRNet()
    if name == "pynet":
        from .pynet_arch import PyNET

        return PyNET(level=0, instance_norm=True, instance_norm_level_1=True)
    if name == "mprnet":
        return MPRNet()
    if name == "deblurgan_v2":
        return DeblurGANv2()
    if name == "retinexnet":
        return RetinexNet()
    if name == "ahdrnet":
        return AHDR()
    if name == "restormer_deblur":
        return Restormer(with_bias_ln=True)
    if name == "light_cnn_isp":
        return UNet(base=12, depth=2)
    if name.startswith("unet_"):
        return UNet(base=24, depth=3)
    raise KeyError(name)


def _load_state(path: Path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("params", "params_ema", "state_dict", "model"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    return {k.replace("module.", ""): v for k, v in sd.items()}


def model_status(name: str) -> Dict:
    e = REGISTRY[name]
    d = {"id": name, **{k: v for k, v in e.items() if k != "kind"}, "kind": e["kind"]}
    if e["kind"] == "unavailable":
        d["status"], d["reason"] = "unavailable", e["note"]
    elif e["kind"] == "builtin":
        d["status"] = "ready"
    elif e["kind"] == "coreml":
        from . import coreml_backend

        if not coreml_backend.AVAILABLE:
            d["status"], d["reason"] = "unavailable", coreml_backend.WHY
        elif not (MODELS_DIR / e["file"]).exists():
            d["status"], d["reason"] = "no_weights", f"missing {e['file']}. Run scripts/download_models.py --fetch zero_dce_pp"
        else:
            d["status"] = "ready"
    elif e["kind"] == "mlx":
        from . import mlx_backend

        if not mlx_backend.AVAILABLE:
            d["status"], d["reason"] = "unavailable", mlx_backend.WHY
        elif not (MODELS_DIR / e["file"]).exists():
            d["status"], d["reason"] = "no_weights", f"missing {e['file']}. Run scripts/download_models.py --fetch zero_dce_pp"
        else:
            d["status"] = "ready"
    elif e["kind"] == "torchvision":
        try:
            from torchvision.models.optical_flow import raft_small  # noqa: F401

            d["status"] = "ready"
            d["reason"] = "weights downloaded by torchvision on first use (network needed once)"
        except Exception as ex:
            d["status"], d["reason"] = "unavailable", str(ex)
    elif e.get("files") and not all((MODELS_DIR / f).exists() for f in e["files"].values()):
        miss = [f for f in e["files"].values() if not (MODELS_DIR / f).exists()]
        d["status"], d["reason"] = "no_weights", f"missing {', '.join(miss)}. Run scripts/download_models.py"
    else:
        p = MODELS_DIR / e["file"]
        if p.exists():
            d["status"] = "ready"
            d["size_mb"] = round(p.stat().st_size / 2**20, 1)
            meta = p.with_suffix(".json")
            if meta.exists():
                d["training"] = json.loads(meta.read_text())
        else:
            d["status"], d["reason"] = "no_weights", f"missing {p.name}. Run scripts/download_models.py or scripts/train_unet.py"
    return d


def list_models(task: Optional[str] = None) -> List[Dict]:
    out = [model_status(n) for n in REGISTRY]
    return [m for m in out if task is None or task in m["tasks"]]


class ModelManager:
    """Keeps at most ONE large network resident; unloads on switch (24 GB unified-memory friendly)."""

    def __init__(self):
        self.name: Optional[str] = None
        self.model: Optional[nn.Module] = None
        self.lock = threading.Lock()
        self.fp16 = False
        self.load_report: Dict = {}

    def get(self, name: str, fp16: bool = True):
        with self.lock:
            if self.name == name and self.model is not None and self.fp16 == fp16:
                return self.model
            self.unload_locked()
            st = model_status(name)
            if st["status"] != "ready":
                raise RuntimeError(f"Model '{name}' unavailable: {st.get('reason', st['status'])}")
            m = _build(name)
            if REGISTRY[name].get("files"):
                sd = {f"{pre}.{k}": v for pre, fn in REGISTRY[name]["files"].items() for k, v in _load_state(MODELS_DIR / fn).items()}
            else:
                sd = _load_state(MODELS_DIR / REGISTRY[name]["file"])
            res = m.load_state_dict(sd, strict=False)
            self.load_report = {"missing": list(res.missing_keys)[:6], "unexpected": list(res.unexpected_keys)[:6],
                                "n_missing": len(res.missing_keys), "n_unexpected": len(res.unexpected_keys)}
            if res.missing_keys:
                raise RuntimeError(f"Weights for '{name}' do not match architecture ({len(res.missing_keys)} missing keys, e.g. {res.missing_keys[:3]})")
            dev = torch_device()
            m = m.eval().to(dev)
            self.fp16 = bool(fp16 and dev.type in ("mps", "cuda") and name not in ("zero_dce_pp", "retinexnet", "pynet", "hdrnet", "nafnet_deblur"))  # nafnet_deblur: fp16 on MPS collapses to identity output (measured)
            if self.fp16:
                m = m.half()
            self.model, self.name = m, name
            return m

    def unload_locked(self):
        self.model, self.name = None, None
        _free()

    def unload(self):
        with self.lock:
            self.unload_locked()

    def status(self):
        return {"loaded": self.name, "fp16": self.fp16, "load_report": self.load_report}


MANAGER = ModelManager()


def _free():
    gc.collect()
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_network(name: str, img: np.ndarray, tile: int = 512, fp16: bool = True) -> Dict:
    """Run a weight-based image->image network with tiling. Returns image + device info."""
    if REGISTRY[name]["kind"] in ("mlx", "coreml"):
        st = model_status(name)
        if st["status"] != "ready":
            raise RuntimeError(f"Model '{name}' unavailable: {st.get('reason', st['status'])}")
        MANAGER.unload()  # one large model resident at a time (frees any torch model first)
        if REGISTRY[name]["kind"] == "coreml":
            from . import coreml_backend

            return coreml_backend.run(name, img)
        from . import mlx_backend

        return mlx_backend.run(name, img)
    m = MANAGER.get(name, fp16)
    dev = next(m.parameters()).device
    dt = next(m.parameters()).dtype

    def fn(patch: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(patch.transpose(2, 0, 1)[None].copy()).to(dev, dt)
        with torch.no_grad():
            y = m(t)
        return y[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    out = process_tiled(img, fn, tile=tile, overlap=24, multiple=16)
    return {"image": out, "device": str(dev), "dtype": str(dt).replace("torch.", ""), "model": name}


# --------------------------------------------------------------------------- #
# Optical flow (RAFT via torchvision)
# --------------------------------------------------------------------------- #
_RAFT = {"m": None, "tf": None}


def raft_flow(a: np.ndarray, b: np.ndarray, size: int = 512) -> np.ndarray:
    """Return flow (H,W,2) from a to b at the resolution of ``a`` using RAFT-small."""
    import cv2
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    dev = torch_device()
    if _RAFT["m"] is None:
        w = Raft_Small_Weights.DEFAULT
        _RAFT["m"] = raft_small(weights=w).eval().to(dev)
        _RAFT["tf"] = w.transforms()
    h, w = a.shape[:2]
    s = size / max(h, w)
    nh, nw = max(64, int(round(h * s / 8)) * 8), max(64, int(round(w * s / 8)) * 8)
    ra, rb = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA), cv2.resize(b, (nw, nh), interpolation=cv2.INTER_AREA)
    ta = torch.from_numpy(ra.transpose(2, 0, 1)[None].copy()).to(dev)
    tb = torch.from_numpy(rb.transpose(2, 0, 1)[None].copy()).to(dev)
    ta, tb = _RAFT["tf"](ta, tb)
    with torch.no_grad():
        f = _RAFT["m"](ta, tb)[-1][0].permute(1, 2, 0).float().cpu().numpy()
    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
    f[..., 0] *= w / nw
    f[..., 1] *= h / nh
    return f



def run_ahdr(frames_srgb: List[np.ndarray], evs: List[float], tile: int = 512, overlap: int = 32, fp16: bool = True) -> Dict:
    """AHDRNet merge. ``frames_srgb``: 3 aligned LDR frames sorted dark->bright, ``evs`` their EVs (middle = reference).
    Input encoding follows the official MATLAB code: per exposure [LDR, LDR^2.2 / t_i] with t_i = 2^(EV_i - EV_ref).
    Returns the linear radiance in reference-exposure units (the net's sigmoid output, so values are capped at 1.0)."""
    if len(frames_srgb) != 3:
        raise ValueError(f"AHDRNet is a 3-exposure network; got {len(frames_srgb)} frames")
    m = MANAGER.get("ahdrnet", fp16)
    dev, dt = next(m.parameters()).device, next(m.parameters()).dtype
    ref = evs[1]
    ins = [np.concatenate([f, np.power(np.clip(f, 0, 1), 2.2) / (2.0 ** (e - ref))], -1).astype(np.float32) for f, e in zip(frames_srgb, evs)]
    stack = np.concatenate(ins, -1)  # (H, W, 18)
    H, W = stack.shape[:2]
    out = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    step = max(tile - 2 * overlap, 64)
    ys = sorted(set(list(range(0, max(H - tile, 0) + 1, step)) + [max(H - tile, 0)]))
    xs = sorted(set(list(range(0, max(W - tile, 0) + 1, step)) + [max(W - tile, 0)]))
    for y in ys:
        for x in xs:
            p = stack[y:y + tile, x:x + tile]
            ph, pw = p.shape[:2]
            t = torch.from_numpy(p.transpose(2, 0, 1)[None].copy()).to(dev, dt)
            sel = lambda i: t[:, 6 * i:6 * i + 6]  # stack layout is [LDR_i, LDR_i^2.2/t_i] per exposure
            with torch.no_grad():
                y_ = m(sel(0), sel(1), sel(2))[0].float().permute(1, 2, 0).cpu().numpy()
            wy = np.minimum(np.arange(ph) + 1, ph - np.arange(ph))[:, None].clip(1, overlap) / overlap
            wx = np.minimum(np.arange(pw) + 1, pw - np.arange(pw))[None, :].clip(1, overlap) / overlap
            w_ = (wy * wx).astype(np.float32)[..., None]
            out[y:y + ph, x:x + pw] += y_ * w_
            wsum[y:y + ph, x:x + pw] += w_
    return {"radiance": out / np.maximum(wsum, 1e-6), "device": str(dev), "dtype": str(dt).replace("torch.", "")}


def run_pynet(raw_dn: np.ndarray, pattern: str = "RGGB") -> Dict:
    """PyNET end-to-end RAW -> RGB. ``raw_dn``: Bayer mosaic in 10-bit DN units. The official input is the four packed
    channels (B, Gb, R, Gr) at half resolution divided by 4*255; output is the full-resolution sRGB photo in [0,1]."""
    pr, pc = next((r, c) for r in range(2) for c in range(2) if pattern[2 * r + c] == "R")  # roll so the top-left pixel is R
    m = raw_dn[pr:, pc:]
    h, w = (m.shape[0] // 32) * 32, (m.shape[1] // 32) * 32  # 4 pooling levels -> multiple of 16 in packed space
    m = m[:h, :w].astype(np.float32)
    packed = np.dstack((m[1::2, 1::2], m[0::2, 1::2], m[0::2, 0::2], m[1::2, 0::2])) / (4 * 255)
    net = MANAGER.get("pynet", fp16=False)
    dev = next(net.parameters()).device
    with torch.no_grad():
        y = net(torch.from_numpy(packed.transpose(2, 0, 1)[None].copy()).to(dev))[0].float().permute(1, 2, 0).cpu().numpy()
    out = np.clip(y, 0, 1)
    full = np.pad(out, ((pr, raw_dn.shape[0] - pr - out.shape[0]), (pc, raw_dn.shape[1] - pc - out.shape[1]), (0, 0)), mode="edge")
    return {"image": full.astype(np.float32), "device": str(dev), "dtype": "float32", "cropped_px": (raw_dn.shape[0] - out.shape[0], raw_dn.shape[1] - out.shape[1])}


def run_hdrnet(rad: np.ndarray) -> Dict:
    """Tone-map a linear radiance map with the HDRNet-style network. Returns an sRGB display image in [0,1]."""
    net = MANAGER.get("hdrnet", fp16=False)
    dev = next(net.parameters()).device
    x = hdrnet_input(hdrnet_prepare(rad))
    with torch.no_grad():
        y = net(torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(dev))[0].permute(1, 2, 0).float().cpu().numpy()
    return {"image": np.clip(y, 0, 1).astype(np.float32), "device": str(dev), "dtype": "float32"}
