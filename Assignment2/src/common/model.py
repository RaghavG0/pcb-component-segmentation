import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def sine_pos(x, dim):
    b, _, h, w = x.shape
    half = dim // 2
    y = torch.arange(h, device=x.device, dtype=torch.float32).add_(0.5).div_(h) * 2 * math.pi
    xx = torch.arange(w, device=x.device, dtype=torch.float32).add_(0.5).div_(w) * 2 * math.pi
    t = 10000 ** (2 * (torch.arange(half // 2, device=x.device, dtype=torch.float32)) / half)
    py = y[:, None] / t
    px = xx[:, None] / t
    py = torch.cat([py.sin(), py.cos()], 1)
    px = torch.cat([px.sin(), px.cos()], 1)
    pos = torch.cat([py[:, None, :].expand(h, w, -1), px[None, :, :].expand(h, w, -1)], 2)
    return pos.permute(2, 0, 1).unsqueeze(0).expand(b, -1, -1, -1).to(x.dtype)


def ms_deform_attn(value, shapes, loc, attw):
    b, _, nh, hd = value.shape
    _, nq, _, nl, npt, _ = loc.shape
    vals = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * loc - 1
    out = []
    for l, (h, w) in enumerate(shapes):
        v = vals[l].flatten(2).transpose(1, 2).reshape(b * nh, hd, h, w)
        g = grids[:, :, :, l].transpose(1, 2).flatten(0, 1)
        out.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    attw = attw.transpose(1, 2).reshape(b * nh, 1, nq, nl * npt)
    o = (torch.stack(out, -2).flatten(-2) * attw).sum(-1)
    return o.view(b, nh * hd, nq).transpose(1, 2)


class MSDeformAttn(nn.Module):
    def __init__(self, dim, levels, heads, points):
        super().__init__()
        self.h, self.l, self.p = heads, levels, points
        self.offsets = nn.Linear(dim, heads * levels * points * 2)
        self.weights = nn.Linear(dim, heads * levels * points)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.offsets.weight)
        th = torch.arange(heads, dtype=torch.float32) * (2 * math.pi / heads)
        grid = torch.stack([th.cos(), th.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(heads, 1, 1, 2).repeat(1, levels, points, 1)
        for i in range(points):
            grid[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.offsets.bias.copy_(grid.view(-1))
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def forward(self, q, ref, src, shapes):
        b, nq, _ = q.shape
        v = self.value(src).view(b, src.shape[1], self.h, -1)
        off = self.offsets(q).view(b, nq, self.h, self.l, self.p, 2)
        w = self.weights(q).view(b, nq, self.h, self.l * self.p).softmax(-1).view(b, nq, self.h, self.l, self.p)
        norm = torch.tensor([[w_, h_] for h_, w_ in shapes], device=q.device, dtype=q.dtype)
        loc = ref[:, :, None, :, None, :] + off / norm[None, None, None, :, None, :]
        return self.out(ms_deform_attn(v, shapes, loc, w.flatten(-2)))


class EncLayer(nn.Module):
    def __init__(self, dim, levels, heads, points, ffn):
        super().__init__()
        self.attn = MSDeformAttn(dim, levels, heads, points)
        self.n1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))
        self.n2 = nn.LayerNorm(dim)

    def forward(self, x, pos, ref, shapes):
        x = self.n1(x + self.attn(x + pos, ref, x, shapes))
        return self.n2(x + self.ffn(x))


class PixelDecoder(nn.Module):
    def __init__(self, in_ch, dim, layers, heads, points, ffn):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, dim, 1), nn.GroupNorm(32, dim)) for c in in_ch[1:][::-1]])
        self.level_embed = nn.Parameter(torch.zeros(3, dim))
        nn.init.normal_(self.level_embed)
        self.layers = nn.ModuleList([EncLayer(dim, 3, heads, points, ffn) for _ in range(layers)])
        self.lateral = nn.Sequential(nn.Conv2d(in_ch[0], dim, 1, bias=False), nn.GroupNorm(32, dim))
        self.out = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.GroupNorm(32, dim), nn.ReLU())
        self.mask_proj = nn.Conv2d(dim, dim, 1)
        self.dim = dim

    @staticmethod
    def ref_points(shapes, device):
        refs = []
        for h, w in shapes:
            y, x = torch.meshgrid(torch.linspace(0.5, h - 0.5, h, device=device) / h, torch.linspace(0.5, w - 0.5, w, device=device) / w, indexing="ij")
            refs.append(torch.stack([x.reshape(-1), y.reshape(-1)], -1))
        return torch.cat(refs, 0)

    def forward(self, feats):
        srcs = [p(f) for p, f in zip(self.proj, feats[1:][::-1])]
        shapes = [s.shape[-2:] for s in srcs]
        shapes = [(int(h), int(w)) for h, w in shapes]
        pos = [sine_pos(s, self.dim) + self.level_embed[i].view(1, -1, 1, 1).to(s.dtype) for i, s in enumerate(srcs)]
        x = torch.cat([s.flatten(2).transpose(1, 2) for s in srcs], 1)
        p = torch.cat([q.flatten(2).transpose(1, 2) for q in pos], 1)
        ref = self.ref_points(shapes, x.device).to(x.dtype)
        ref = ref[None, :, None, :].expand(x.shape[0], -1, 3, -1)
        for layer in self.layers:
            x = layer(x, p, ref, shapes)
        b = x.shape[0]
        outs = [t.transpose(1, 2).reshape(b, self.dim, h, w) for t, (h, w) in zip(x.split([h * w for h, w in shapes], 1), shapes)]
        lat = self.lateral(feats[0])
        y = self.out(lat + F.interpolate(outs[-1], size=lat.shape[-2:], mode="bilinear", align_corners=False))
        return self.mask_proj(y), outs, x, p, shapes


class DecLayer(nn.Module):
    def __init__(self, dim, heads, ffn):
        super().__init__()
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.ReLU(), nn.Linear(ffn, dim))
        self.n3 = nn.LayerNorm(dim)

    def forward(self, q, qpos, mem, mpos, attn_mask):
        q = self.n1(q + self.cross(q + qpos, mem + mpos, mem, attn_mask=attn_mask, need_weights=False)[0])
        q = self.n2(q + self.self_attn(q + qpos, q + qpos, q, need_weights=False)[0])
        return self.n3(q + self.ffn(q))


class MLP(nn.Module):
    def __init__(self, i, h, o, n):
        super().__init__()
        dims = [i] + [h] * (n - 1) + [o]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for k, l in enumerate(self.layers):
            x = l(x)
            if k < len(self.layers) - 1:
                x = F.relu(x)
        return x


class PCBMask2Former(nn.Module):
    def __init__(self, backbone="convnext_nano.in12k_ft_in1k", num_classes=25, dim=192, queries=300, enc_layers=3, dec_layers=6,
                 ffn=512, heads=8, points=4, query_mode="select", pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        ch = self.backbone.feature_info.channels()
        self.pixel_decoder = PixelDecoder(ch, dim, enc_layers, heads, points, ffn)
        self.num_classes, self.nq, self.query_mode, self.heads = num_classes, queries, query_mode, heads
        if query_mode == "learned":
            self.query_feat = nn.Embedding(queries, dim)
            self.query_pos = nn.Embedding(queries, dim)
        else:
            self.enc_norm = nn.LayerNorm(dim)
            self.enc_class = nn.Linear(dim, num_classes + 1)
            self.query_in = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
            self.pos_in = MLP(dim, dim, dim, 2)
        self.layers = nn.ModuleList([DecLayer(dim, heads, ffn) for _ in range(dec_layers)])
        self.level_embed = nn.Embedding(3, dim)
        self.norm = nn.LayerNorm(dim)
        self.class_head = nn.Linear(dim, num_classes + 1)
        self.mask_head = MLP(dim, dim, dim, 3)

    def predict(self, q, mask_feat, size):
        q = self.norm(q)
        logits = self.class_head(q)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_head(q), mask_feat)
        am = F.interpolate(masks, size=size, mode="bilinear", align_corners=False)
        am = (am.sigmoid().flatten(2) < 0.5).detach()
        am[am.all(-1)] = False
        am = am.unsqueeze(1).repeat(1, self.heads, 1, 1).flatten(0, 1)
        return logits, masks, am

    def init_queries(self, mem, mpos, b):
        if self.query_mode == "learned":
            return self.query_feat.weight[None].expand(b, -1, -1), self.query_pos.weight[None].expand(b, -1, -1), None
        m = self.enc_norm(mem)
        enc_logits = self.enc_class(m)
        score = 1 - enc_logits.float().softmax(-1)[..., -1]
        idx = score.topk(self.nq, dim=1).indices
        g = lambda t: torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1]))
        q = self.query_in(g(m).detach())
        pos = self.pos_in(g(mpos))
        return q, pos, (enc_logits, idx)

    def forward(self, x):
        feats = self.backbone(x)
        mask_feat, outs, mem, mpos, shapes = self.pixel_decoder(feats)
        b = x.shape[0]
        q, qpos, enc = self.init_queries(mem, mpos, b)
        levels = [o.flatten(2).transpose(1, 2) for o in outs]
        lpos = [sine_pos(o, o.shape[1]).flatten(2).transpose(1, 2) + self.level_embed.weight[i].to(o.dtype) for i, o in enumerate(outs)]
        preds = []
        logits, masks, am = self.predict(q, mask_feat, shapes[0])
        preds.append((logits, masks))
        for i, layer in enumerate(self.layers):
            l = i % 3
            q = layer(q, qpos, levels[l], lpos[l], am)
            logits, masks, am = self.predict(q, mask_feat, shapes[(i + 1) % 3])
            preds.append((logits, masks))
        out = {"logits": preds[-1][0], "masks": preds[-1][1], "aux": preds[:-1]}
        if enc is not None:
            out["enc_logits"], out["enc_idx"] = enc
        return out


def build_model(mcfg, query_mode, pretrained=False):
    return PCBMask2Former(mcfg["backbone"], 25, mcfg["hidden_dim"], mcfg["num_queries"], mcfg["enc_layers"], mcfg["dec_layers"],
                          mcfg["ffn_dim"], mcfg["heads"], mcfg["points"], query_mode, pretrained)
