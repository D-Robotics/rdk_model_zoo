"""Qwen3.5 vision encoder rewritten for the RDK X5 BPU (Bayes-e).

Same weights and same maths as the Hugging Face Qwen3_5VisionModel, but:
  * fixed image size, batch 1, everything is a 4-D tensor;
  * Linear -> 1x1 Conv2d (the BPU's native op);
  * Conv3d patch embed with two identical frames -> one Conv2d (temporal weights summed);
  * patches stay in raster order. Attention does not care about token order as long as the
    position embeddings follow, so the 2x2 "merge order" shuffle disappears;
  * the 2x2 merger's first Linear -> Conv2d(kernel=2, stride=2);
  * bilinear position embedding and 2-D RoPE tables are baked in as constants.
Output: [1, 1024, H/32, W/32]; flattening H,W in raster order gives the LLM image tokens.
"""
import json, math, os
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open


def load_vision_state(hf_dir):
    idx = json.load(open(os.path.join(hf_dir, "model.safetensors.index.json")))["weight_map"]
    out, pre = {}, "model.visual."
    for fn in sorted({f for k, f in idx.items() if k.startswith(pre)}):
        with safe_open(os.path.join(hf_dir, fn), "pt") as f:
            for k in f.keys():
                if k.startswith(pre):
                    out[k[len(pre):]] = f.get_tensor(k).float()
    return out


# Channels of the residual stream that carry "massive activations": |x| reaches 90 from block 6 on and 2500
# after the last block, while everything else stays around 1. One scale per tensor cannot hold both, so these
# channels are moved to the end and live in their own tensor. Found with calibration images; see README.
OUTLIERS = [67, 301, 145, 650, 34, 750, 428, 593, 483, 720, 616, 96, 402, 264, 342, 120]


class SplitLayerNorm(nn.Module):
    """LayerNorm over the channels of a stream stored as (main, outlier) tensors; returns the same pair."""
    def __init__(self, cm, co, eps=1e-6, t=None):
        super().__init__()
        self.fm, self.fo, self.eps, self.t = cm / (cm + co), co / (cm + co), eps, t
        self.clip = None if t is None else math.sqrt((cm + co) * t)
        self.wm = nn.Parameter(torch.ones(1, cm, 1, 1)); self.bm = nn.Parameter(torch.zeros(1, cm, 1, 1))
        self.wo = nn.Parameter(torch.ones(1, co, 1, 1)); self.bo = nn.Parameter(torch.zeros(1, co, 1, 1))

    def forward(self, xm, xo):
        mean = xm.mean(1, keepdim=True) * self.fm + xo.mean(1, keepdim=True) * self.fo
        dm, do = xm - mean, xo - mean
        vm = (dm * dm).mean(1, keepdim=True) * self.fm
        var = vm + (do * do).mean(1, keepdim=True) * self.fo
        if self.t is None:
            r = rsqrt(var + self.eps)  # separate node, so its product with d can be int16 x int16
        else:
            # Variances from 0.7 to 15000 in one int16 tensor leave a step of 0.5. With f = 1/sqrt and any t:
            #   f(var) = f(min(var, t)) + f(max(var, t)) - f(t)
            # and min(var, t) can be computed from outlier channels clipped at sqrt(C t), which never changes it,
            # so the small variances get their own fine scale all the way from the squares on.
            dc = torch.clamp(do, -self.clip, self.clip)
            low = narrow(vm + (dc * dc).mean(1, keepdim=True) * self.fo, 0.0, self.t)
            high = torch.clamp(var, self.t, 1e9)
            r = rsqrt(low + self.eps) + (rsqrt(high) - self.t ** -0.5)
        return dm * r * self.wm + self.bm, do * r * self.wo + self.bo


# The BPU evaluates exp / gelu / 1/sqrt with a piecewise-linear table that has a fixed number of segments spread over
# the calibrated input range. A wide range means coarse segments: exp over [-59, 0] was 19% off, gelu over +-100 22%.
# The helpers below only send the curved part of each function through a table.
def narrow(x, lo, hi):
    """Clip and give the result its own quantisation scale. hb_mapper lets Clip keep the scale of its *input*, so a
    bare Clip does not narrow the table behind it; the multiplication becomes a node with its own threshold."""
    return torch.clamp(x, lo, hi) * 0.9999


def gelu(x, c=5.0):
    """gelu(x) = gelu(clip(x, -c, c)) + relu(x - c), up to 1.5e-6 for c = 5. The erf form fuses into one table."""
    return F.gelu(narrow(x, -c, c)) + F.relu(x - c)


def rsqrt(x):
    return 1.0 / torch.sqrt(x)


class SplitConv(nn.Module):
    """Conv2d whose input and/or output is a (main, outlier) pair."""
    def __init__(self, ci, co, k=1, split_in=0, split_out=0):
        super().__init__()
        self.si, self.so = split_in, split_out
        if split_in:
            self.a = nn.Conv2d(ci - split_in, co, k, k); self.b = nn.Conv2d(split_in, co, k, k, bias=False)
        else:
            self.a = nn.Conv2d(ci, co - split_out, k, k); self.b = nn.Conv2d(ci, split_out, k, k)

    def forward(self, *x):
        if self.si:
            return self.a(x[0]) + self.b(x[1])
        return self.a(x[0]), self.b(x[0])

    def load(self, w, b):  # channels are already permuted: outliers last
        if self.si:
            self.a.weight.copy_(w[:, :-self.si]); self.b.weight.copy_(w[:, -self.si:]); self.a.bias.copy_(b)
        else:
            self.a.weight.copy_(w[:-self.so]); self.b.weight.copy_(w[-self.so:])
            self.a.bias.copy_(b[:-self.so]); self.b.bias.copy_(b[-self.so:])


class Attention(nn.Module):
    T = 1.0 / 16

    def __init__(self, dim, heads, n, k):
        super().__init__()
        self.h, self.d, self.n = heads, dim // heads, n
        self.q, self.k, self.v = (SplitConv(dim, dim, split_in=k) for _ in range(3))
        self.proj = SplitConv(dim, dim, split_out=k)
        # RoPE tables. The minus sign of rotate_half lives in `sin`, and q's tables also carry
        # the 1/sqrt(d) attention scale, so no Neg (CPU-only on Bayes-e) or extra Mul is needed.
        for t in ("qcos", "qsin", "kcos", "ksin"):
            self.register_buffer(t, torch.zeros(1, 1, self.d, n))

    def rope(self, x, cos, sin):  # [1, heads, d, N]
        x = x.reshape(1, self.h, self.d, self.n)
        a, b = x[:, :, : self.d // 2], x[:, :, self.d // 2:]
        return x * cos + torch.cat((b, a), 2) * sin

    def forward(self, xm, xo):
        _, _, hh, ww = xm.shape
        q = self.rope(self.q(xm, xo), self.qcos, self.qsin)
        k = self.rope(self.k(xm, xo), self.kcos, self.ksin)
        v = self.v(xm, xo)
        v1 = v.reshape(1, self.h, self.d, self.n)
        # hb_mapper generates clashing scale names when one tensor feeds two MatMuls, and merges plain copies,
        # so the second MatMul gets a scaled copy that is undone after the product
        v2 = v1 * 1.5
        # Bayes-e MatMul takes int8 on both sides, and softmax output (mean 1/784) does not fit int8. So:
        #   e = exp(s - max)      every query peaks at exactly 1 and fills the int8 range;
        #   e = lo + hi           values below T get their own, 16x finer scale;
        #   the 1/sum factor is applied after the product, in int16.
        # Algebraically identical to softmax(s) @ v. Everything is kept transposed, scores as [key, query] and
        # features as [d, N], so none of the 784x784 maps has to be transposed: they dominate DDR traffic.
        s = torch.matmul(k.permute(0, 1, 3, 2), q)
        e = torch.exp(narrow(s - s.amax(2, keepdim=True), -12.0, 0.0))  # e^-12 is noise
        inv = rsqrt(e.sum(2, keepdim=True))  # squared below: 1/sqrt is much flatter than 1/x, so its table is better
        inv = inv * inv
        hi = F.relu(e - self.T)
        lo = e - hi
        y = torch.matmul(v1, lo) + torch.matmul(v2, hi) * (1 / 1.5)
        y = (y * inv).reshape(1, self.h * self.d, hh, ww)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, dim, heads, ff, n, k):
        super().__init__()
        self.norm1, self.norm2 = SplitLayerNorm(dim - k, k), SplitLayerNorm(dim - k, k)
        self.attn = Attention(dim, heads, n, k)
        self.fc1, self.fc2 = SplitConv(dim, ff, split_in=k), SplitConv(ff, dim, split_out=k)
        self.act = gelu

    def forward(self, xm, xo):
        ym, yo = self.attn(*self.norm1(xm, xo))
        xm, xo = xm + ym, xo + yo
        ym, yo = self.fc2(self.act(self.fc1(*self.norm2(xm, xo))))
        return xm + ym, xo + yo


class VisionBPU(nn.Module):
    def __init__(self, cfg, h, w):
        super().__init__()
        p, m, k = cfg["patch_size"], cfg["spatial_merge_size"], len(OUTLIERS)
        assert h % (p * m) == 0 and w % (p * m) == 0
        self.cfg, self.gh, self.gw = cfg, h // p, w // p
        c = cfg["hidden_size"]
        self.patch = SplitConv(3, c, p, split_out=k)
        self.register_buffer("posm", torch.zeros(1, c - k, self.gh, self.gw))
        self.register_buffer("poso", torch.zeros(1, k, self.gh, self.gw))
        self.blocks = nn.ModuleList(
            Block(c, cfg["num_heads"], cfg["intermediate_size"], self.gh * self.gw, k) for _ in range(cfg["depth"]))
        self.norm = SplitLayerNorm(c - k, k, t=100.0)
        self.fc1 = SplitConv(c, c * m * m, m, split_in=k)
        self.fc2 = nn.Conv2d(c * m * m, cfg["out_hidden_size"], 1)

    def forward(self, x):
        xm, xo = self.patch(x)
        xm, xo = xm + self.posm, xo + self.poso
        for b in self.blocks:
            xm, xo = b(xm, xo)
        return self.fc2(gelu(self.fc1(*self.norm(xm, xo))))

    @torch.no_grad()
    def load(self, sd):
        c, m, k = self.cfg["hidden_size"], self.cfg["spatial_merge_size"], len(OUTLIERS)
        perm = torch.tensor([i for i in range(c) if i not in set(OUTLIERS)] + OUTLIERS)
        w4 = lambda w: w[:, :, None, None]

        def norm(l, n):
            w, b = sd[n + ".weight"][perm].view(1, -1, 1, 1), sd[n + ".bias"][perm].view(1, -1, 1, 1)
            l.wm.copy_(w[:, :-k]); l.wo.copy_(w[:, -k:]); l.bm.copy_(b[:, :-k]); l.bo.copy_(b[:, -k:])
        self.patch.load(sd["patch_embed.proj.weight"].sum(2)[perm], sd["patch_embed.proj.bias"][perm])
        # learned position grid, bilinear + align_corners, as in the HF model
        g = int(math.isqrt(self.cfg["num_position_embeddings"]))
        grid = sd["pos_embed.weight"].view(g, g, c).permute(2, 0, 1)[None][:, perm]
        pos = F.interpolate(grid, size=(self.gh, self.gw), mode="bilinear", align_corners=True)
        self.posm.copy_(pos[:, :-k]); self.poso.copy_(pos[:, -k:])
        # 2-D RoPE: first half of each half rotates with the row, second with the column
        d = c // self.cfg["num_heads"]
        inv = 1.0 / (10000.0 ** (torch.arange(0, d // 2, 2).float() / (d // 2)))
        r, cc = torch.meshgrid(torch.arange(self.gh), torch.arange(self.gw), indexing="ij")
        f = torch.cat((r.reshape(-1, 1).float() * inv, cc.reshape(-1, 1).float() * inv), 1)
        cos = torch.cat((f, f), 1).cos().T[None, None]
        sin = torch.cat((-f.sin(), f.sin()), 1).T[None, None]
        scale = d ** -0.5
        for i, b in enumerate(self.blocks):
            s = f"blocks.{i}."
            norm(b.norm1, s + "norm1"); norm(b.norm2, s + "norm2")
            for l, w, bb in zip((b.attn.q, b.attn.k, b.attn.v), sd[s + "attn.qkv.weight"].chunk(3), sd[s + "attn.qkv.bias"].chunk(3)):
                l.load(w4(w[:, perm]), bb)
            b.attn.proj.load(w4(sd[s + "attn.proj.weight"][perm]), sd[s + "attn.proj.bias"][perm])
            b.fc1.load(w4(sd[s + "mlp.linear_fc1.weight"][:, perm]), sd[s + "mlp.linear_fc1.bias"])
            b.fc2.load(w4(sd[s + "mlp.linear_fc2.weight"][perm]), sd[s + "mlp.linear_fc2.bias"][perm])
            b.attn.qcos.copy_(cos * scale); b.attn.qsin.copy_(sin * scale)
            b.attn.kcos.copy_(cos); b.attn.ksin.copy_(sin)
        norm(self.norm, "merger.norm")
        w = sd["merger.linear_fc1.weight"]  # inputs ordered (row, col, channel) -> 2x2 kernel
        self.fc1.load(w.view(w.shape[0], m, m, c)[..., perm].permute(0, 3, 1, 2), sd["merger.linear_fc1.bias"])
        self.fc2.weight.copy_(w4(sd["merger.linear_fc2.weight"])); self.fc2.bias.copy_(sd["merger.linear_fc2.bias"])
        return self


def build(hf_dir, h, w):
    cfg = json.load(open(os.path.join(hf_dir, "config.json")))["vision_config"]
    return VisionBPU(cfg, h, w).load(load_vision_state(hf_dir)).eval()


def preprocess(path, h, w):
    """RGB, bicubic resize to the fixed size, (x/255-0.5)/0.5, NCHW float32."""
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((w, h), Image.BICUBIC)
    return ((np.asarray(im, np.float32) / 127.5) - 1.0).transpose(2, 0, 1)[None].copy()
