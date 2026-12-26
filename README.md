# CLS_Transformer_TinyViT

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.observed_attribute` |
| Learning paradigm (method) | supervised (ImageNet weights, fine-tuned here); public weights were distilled |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 (36-class letter crops, 224 px) |
| Verdict | **pass** - converged, above the random-weight probe |
| Metric | top-1 accuracy (36 classes) = **0.933** (reference: chance / trivial baseline = 0.567) |
| Training loss, first 10 % → last 10 % | 2.47422 → 0.13824 |
| Compute | 0.012 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

TinyViT-5M (Wu et al. 2022), distilled on ImageNet-22k; tiny_vit_5m_224.dist_in22k_ft_in1k, 5.1 M parameters; ImageNet weights; 1000 steps x 64 crops at 224 px; linear probe on the frozen ImageNet features 0.8339; 26716 / 6699 crops; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/edge_cls.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/edge_cls.py --model tinyvit
python - <<'EOF'
import json; print(json.load(open("runs/edge_tinyvit/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
