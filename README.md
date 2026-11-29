# GDNuSeg

Official implementation of **GDNuSeg: Integrating GLCM-based Uncertainty Learning with Density Map Guidance for Nuclei Segmentation**.

GDNuSeg is a nuclei segmentation framework that combines **GLCM-based statistical texture learning** with **density-map-guided positional prompts**. The model is designed to enhance the representation of nuclear texture patterns and spatial distribution cues for robust nuclei segmentation in histopathological images.

---

## Overview

Nuclei segmentation is a fundamental task in computational pathology. However, accurate segmentation remains challenging due to complex nuclear morphology, dense cell distribution, blurred boundaries, and heterogeneous tissue textures.

GDNuSeg addresses these challenges using two complementary components:

- **Dirichlet Texture Learner (DTL)**  
  Extracts online normalized 2D GLCM co-occurrence matrices $P(i, j \mid d, \theta)$ from the augmented input image, encodes them through a learnable GLCM encoder, and adaptively fuses them with deep semantic features via Dirichlet uncertainty-aware weighting.

- **Position Hint Encoder (PH-Encoder)**  
  Generates nuclear density maps from ground-truth masks during training and uses them as positional and semantic prompts to guide feature learning. During training, stochastic prompt dropout (`--prompt_drop_prob`) aligns the prompted and prompt-free pathways so that during validation and testing, the model operates cleanly with learned queries without requiring ground-truth point hints or density maps.

---

## Main Features

- Online 2D GLCM co-occurrence matrix statistical texture learning
- Density-map-guided positional and semantic prompt encoding
- Dirichlet uncertainty-based feature fusion (DUU)
- Support for both binary (`--n_classes 1`) and multi-class (`--n_classes K`) nuclei segmentation
- Training-stage density map guidance with unified prompt-free inference
- Compatible with datasets such as MoNuSeg, TNBC, DSB2018, CoNIC, and CoNSeP

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Data Structure

```text
data_root/
├── images/
│   └── xxx.png
├── masks/
│   └── xxx.png
└── glcm/        # optional precomputed GLCMs
```

- **Binary segmentation (`--n_classes 1`)**: masks contain `0/1` or `0/255`.
- **Multi-class segmentation (`--n_classes K`)**: masks contain integer class IDs in `[0, K-1]`.
- Use matching filenames before the extension for images and masks. Training and validation require masks. Testing computes metrics for images with matching masks and can also run with only `images/`.
- Training computes GLCMs online from the same randomly cropped, flipped, and rotated image seen by the image encoder. `--use_precomputed_glcm` is available for validation and testing.
- Supply the benchmark's original splits and evaluation patches to reproduce its evaluation. The test script can also resize other inputs to the network size.

---

## Network Input

```python
# Training (with GT-derived density map)
logits = model(image, glcm, densitymap)

# Validation / Testing (prompt-free inference)
logits = model(image, glcm, None)
```

---

## Usage

### Training

The paper uses PyTorch 2.2.1 on an RTX 4090, 256×256 crops, a batch size of 8, an initial learning rate of `1e-3`, and up to 200 epochs. Early stopping monitors validation Dice. The paper leaves the stopping patience unspecified, so the script uses a configurable default of 50 epochs (`--patience`).

The `--dataset` option selects the paper's settings. Pass explicit values to override individual parameters.

| Dataset | Output channels | GLCM distance | Gaussian radius |
| --- | ---: | ---: | ---: |
| MoNuSeg | 1 | 5 | 2 |
| TNBC | 1 | 4 | 3 |
| DSB2018 | 1 | 4 | 4 |
| CoNIC | 7 | 6 | 4 |
| CoNSeP | 5 | 7 | 6 |

```bash
python train_gdnuseg.py \
    --train_root /path/to/train \
    --val_root /path/to/val \
    --dataset MoNuSeg \
    --prompt_drop_prob 0.5 \
    --epochs 200 \
    --batch_size 8 \
    --lr 1e-3 \
    --amp \
    --save_dir ./checkpoints/GDNuSeg/MoNuSeg
```

### Testing

Use a checkpoint trained with this version of GDNuSeg and the same class count and GLCM settings used during training.

```bash
python test_gdnuseg.py \
    --test_root /path/to/test \
    --checkpoint ./checkpoints/GDNuSeg/MoNuSeg/best.pth \
    --dataset MoNuSeg \
    --save_dir ./results/GDNuSeg/MoNuSeg \
    --save_color \
    --save_overlay
```

### Instance evaluation

For CoNIC or CoNSeP, pair the exported `pred_masks/` with reference class masks and reference instance-ID maps. Store class masks and instance-ID maps in separate directories with matching filenames before the extension. Use 7 total classes for CoNIC and 5 for CoNSeP.

```bash
python eval_multiclass_metrics.py \
    --pred_dir /path/to/results/pred_masks \
    --gt_dir /path/to/reference/class_masks \
    --gt_instance_dir /path/to/reference/instance_ids \
    --num_classes 7 \
    --save_csv /path/to/metrics.csv
```

Predicted instances are same-class 8-connected components. DQ, SQ, and PQ share one-to-one matches at IoU > 0.5. The per-image summary reports mean and sample standard deviation across images. F1 uses the existing column-wise macro calculation for the previous results. Without `--gt_instance_dir`, reference instances are approximated by connected components.

For binary counting, use `--num_classes 2` in this evaluator. Predicted components smaller than five pixels are excluded from the count. Binary overlap scores are available from `test_gdnuseg.py`. To compare two result CSVs generated with the same metric settings, run `python eval_multiclass_metrics.py --paired_test baseline.csv new.csv`.

## Third-party code

`GDNuSeg/common.py`, `GDNuSeg/PromptEncoder.py`, and `GDNuSeg/transformer.py` include code adapted from Meta's [Segment Anything](https://github.com/facebookresearch/segment-anything). The upstream [Apache 2.0 license](LICENSES/segment-anything.txt) is included with the source.
