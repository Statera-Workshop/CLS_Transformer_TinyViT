"""edge_cls.py - Phase 5 edge backbones (registry E04-E12), first-pass check (S-train) on Crop36.

    python p5/edge_cls.py --model regnet
    # regnet ghostnet shufflenet repvgg mobilenetv4 efficientformer fastvit edgenext tinyvit
Start: the public ImageNet weights of a small variant (timm / torchvision). The whole network is fine-tuned with one
fixed recipe for all models: 1000 steps x 64 crops, AdamW 3e-4, cosine, crops 64 -> 224 px, no augmentation, no tuning.
Metric: top-1 on the Crop36 test crops (36 classes). Reference: linear probe on the same network with random weights.
Pass: the training loss falls clearly and top-1 is above the reference.
A run cut by the time limit is recorded as blocked (to be run again), not as a failure: the GPU may be shared.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import common, finish, loss_decreased, make_run, seed  # noqa: E402

MODELS = {
    "regnet": ("timm", "regnety_002.pycls_in1k", "RegNetY-200MF (Radosavovic et al. 2020)"),
    "ghostnet": ("timm", "ghostnet_100.in1k", "GhostNet 1.0x (Han et al. 2020)"),
    "shufflenet": ("tv", "shufflenet_v2_x1_0", "ShuffleNet V2 1.0x (Ma et al. 2018), torchvision"),
    "repvgg": ("timm", "repvgg_a0.rvgg_in1k", "RepVGG-A0 (Ding et al. 2021), multi-branch training form"),
    "mobilenetv4": ("timm", "mobilenetv4_conv_small.e2400_r224_in1k", "MobileNetV4-Conv-Small (Qin et al. 2024), weights "
                    "trained by timm"),
    "efficientformer": ("timm", "efficientformer_l1.snap_dist_in1k", "EfficientFormer-L1 (Li et al. 2022)"),
    "fastvit": ("timm", "fastvit_t8.apple_in1k", "FastViT-T8 (Vasu et al. 2023), training form"),
    "edgenext": ("timm", "edgenext_x_small.in1k", "EdgeNeXt-XS (Maaz et al. 2022)"),
    "tinyvit": ("timm", "tiny_vit_5m_224.dist_in22k_ft_in1k", "TinyViT-5M (Wu et al. 2022), distilled on ImageNet-22k"),
}


def build(kind, name, pretrained):
    """Encoder with pooled features, its feature size, input mean / std."""
    m, s = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if kind == "tv":
        import torchvision
        net = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
        net.fc = nn.Identity()
    else:
        import timm
        net = timm.create_model(name, pretrained=pretrained, num_classes=0)
        m, s = net.pretrained_cfg.get("mean", m), net.pretrained_cfg.get("std", s)
    net.eval()
    with torch.no_grad():
        dim = net(torch.zeros(2, 3, 224, 224)).shape[1]
    return net, dim, m, s


class Classifier(nn.Module):
    def __init__(self, enc, dim, mean, std):
        super().__init__()
        self.enc, self.fc = enc, nn.Linear(dim, 36)
        self.register_buffer("m", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(std).view(1, 3, 1, 1))

    def features(self, x):
        x = F.interpolate((x + 1) / 2, size=224, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return self.enc((x - self.m) / self.s)

    def forward(self, x):
        return self.fc(self.features(x))


def amp(dev):
    return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")


@torch.no_grad()
def batched(fn, x, dev, bs=256):
    with amp(dev):
        return torch.cat([fn(x[i:i + bs]).float() for i in range(0, len(x), bs)])


def probe(f, y, ft, yt):
    """Linear probe on standardised features, 300 full-batch Adam steps."""
    mu, sd = f.mean(0), f.std(0) + 1e-6
    f, ft = ((f - mu) / sd).clamp(-10, 10), ((ft - mu) / sd).clamp(-10, 10)
    fc = nn.Linear(f.shape[1], 36).to(f.device)
    opt = torch.optim.Adam(fc.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad()
        F.cross_entropy(fc(f), y).backward()
        opt.step()
    return (fc(ft).argmax(1) == yt).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind, name, what = MODELS[a.model]
    pre = os.environ.get("P5_NO_WEIGHTS") != "1"                       # code test without a network
    run = make_run(f"edge_{a.model}", "EDGE", "S-train", a.max_min)
    data, _ = common.load_crops(dev)
    (xtr, ytr), (xte, yte) = data["train"], data["test"]
    sub = torch.from_numpy(rng.choice(len(xtr), min(8000, len(xtr)), replace=False)).to(dev)

    enc, dim, m, sd = build(kind, name, False)
    rnd = Classifier(enc, dim, m, sd).to(dev).eval()
    ref = probe(batched(rnd.features, xtr[sub], dev), ytr[sub], batched(rnd.features, xte, dev), yte)
    del rnd, enc
    net = Classifier(*build(kind, name, pre)).to(dev)
    npar = sum(p.numel() for p in net.enc.parameters()) / 1e6
    prb = probe(batched(net.features, xtr[sub], dev), ytr[sub], batched(net.features, xte, dev), yte)

    net.train()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 50) * 0.5
                                              * (1 + np.cos(np.pi * min(1, i / a.steps))))
    cut = False
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xtr), a.bs, replace=False)).to(dev)
        with amp(dev):
            out = net(xtr[i])
        loss = F.cross_entropy(out.float(), ytr[i])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time() and step < a.steps - 1:
            cut = True
            break
    note = (f"{what}; {name}, {npar:.1f} M parameters; "
            f"{'ImageNet weights' if pre else 'NO PRETRAINED WEIGHTS (code test)'}; {step + 1} steps x {a.bs} crops at "
            f"224 px; linear probe on the frozen ImageNet features {prb:.4f}; "
            f"{len(xtr)} / {len(xte)} crops")
    if cut:
        finish(run, "blocked", f"time limit after {step + 1} of {a.steps} steps (GPU shared?), run again", notes=note)
        print(f"edge_{a.model}: blocked, time limit")
        return
    net.eval()
    acc = (batched(net, xte, dev).argmax(1) == yte).float().mean().item()
    conv = loss_decreased(run)
    ok = conv and acc > ref
    finish(run, "pass" if ok else "fail", "converged, above the random-weight probe" if ok else
           ("no loss decrease" if not conv else "not above the random-weight probe"),
           "top-1 accuracy (36 classes)", round(acc, 4), round(ref, 4), note)
    print(f"edge_{a.model}: {'pass' if ok else 'fail'} top-1 {acc:.4f} (reference {ref:.4f}) | {note}")


if __name__ == "__main__":
    main()
