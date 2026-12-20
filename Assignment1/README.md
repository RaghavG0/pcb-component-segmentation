# PCB Component Classification & Instance Segmentation

CS F425 Deep Learning, Project Assignment-I (BITS Pilani Hyderabad, Sem I 2026-27).

Two tasks on the canonical **25-class FPIC taxonomy**:

1. **Exercise 1 - Component classification**: classify every annotated component instance (crop) into one of 25 classes; full boards are visualised with boxes coloured by the predicted class.
2. **Exercise 2 - Instance segmentation**: predict a separate pixel mask + class for every component instance; translucent predicted masks are overlaid on test boards in the same palette.

I mostly used small models (0.1 M - 4 M parameters) since the dataset is small and parameter efficiency is part of the evaluation.

---

## 1. Repository layout

```
CSF425_2026_13/
├── README.md                   this file
├── config.yml                  environment + all hyper-parameters / trial definitions
├── requirements-lock.txt       pip freeze of the training environment
├── data_mapping.json           25-class taxonomy, palette, source-label mapping rules
├── src/
│   ├── prepare_data.py         raw GraphPCB -> instance crops (cls) + YOLO-seg tiles (seg)
│   ├── classification/         models.py, train.py   (Exercise 1 training/evaluation)
│   └── segmentation/           train.py              (Exercise 2 training/evaluation)
├── scripts/
│   ├── download_data.py        fetches GraphPCB from Kaggle (HTTP range reads, no API key needed)
│   ├── hpc_job.slurm           SLURM job for BITS Sharanga HPC
│   ├── hpc_pipeline.sh         main training pipeline (4 cls + 3 seg trials + inference)
│   ├── hpc_extra_cls.sh        extra classification ablations and seed repeats
│   ├── hpc_job_seg_long.slurm  continued training of the best segmentation model
│   ├── make_report.py          renders the result tables below from the JSON stats
│   └── make_submission.sh      builds the submission zip from the committed files (without git housekeeping files)
├── run_classification.sh  -> inference_classification.py   (standalone)
├── run_segmentation.sh    -> inference_segmentation.py     (standalone)
├── checkpoints/            best_classification.ckpt, best_segment.ckpt
└── results/
    ├── classification/     classification_stats.json, plots, test_*_pred_boxes.png
    └── segmentation/       segmentation_stats.json, plots, test_*_pred_masks.png
```

---

## 2. Environment

| Item | Version |
|---|---|
| Training hardware | BITS Sharanga HPC, `gpunode8`, NVIDIA RTX PRO 6000 Blackwell (96 GB), shared via MPS (`--gres=mps:50`), 4 CPU cores, 78 GB RAM |
| OS / driver | Rocky Linux 8.10, NVIDIA driver 580.126.20, SLURM |
| Python | 3.11.13 |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 (a CUDA 12.8 build is needed for Blackwell GPUs) |
| Ultralytics | 8.4.176 |
| timm | 1.0.30 |
| Others | numpy 2.4.6, opencv-python-headless 5.0.0.93, scikit-learn 1.9.1, matplotlib 3.11.2, pandas 3.0.6, pillow 12.3.0 |

Full package list: `requirements-lock.txt` (pip freeze of the training environment).

```bash
# Sharanga: the login node's /usr/bin/python3.11 does not exist on the GPU node, so use a
# self-contained CPython in /home (shared by all nodes) as the venv base interpreter.
curl -LsSf https://astral.sh/uv/install.sh | sh && ~/.local/bin/uv python install 3.11.13
$(~/.local/bin/uv python find 3.11.13) -m venv ~/venv_csf425 && source ~/venv_csf425/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.176 timm==1.0.30 huggingface_hub scikit-learn matplotlib seaborn opencv-python-headless pyyaml pandas tqdm
```

(Any CUDA >= 11.8 GPU also works with the matching PyTorch wheel; the code falls back to CPU for inference.)

---

## 3. Data

### 3.1 Sources & official splits
| Dataset | Train | Test | Images | Annotations used |
|---|---:|---:|---|---|
| **Graph-W** (from WACV 2019 PCB) | 37 | 10 | `Graph-W/image_dir/*.jpg` | Pascal-VOC XML boxes, label `"<type> <designator>"` |
| **Graph-F** (from FPIC) | 115 | 47 | `Graph-F/image_dir/*_image.png` (up to ~8k x 5.5k) | RGB semantic masks `*_mask.png` (FPIC palette) |

The **official train/test partition** is read from the GraphPCB file names `graphs/{train,test}/graph_<id>_<image>.pt`.
**Validation** = a seeded (42) random 15 % of the *training images* of each dataset (Graph-W 31/6, Graph-F 98/17 train/val images).
Test images are never used for training, model selection, threshold selection or early stopping; `prepare_data.py` asserts the splits are disjoint.

```bash
python scripts/download_data.py --out data/raw          # ~6 GB, resumable, no Kaggle API key needed
python src/prepare_data.py --workers 4                   # -> data/processed/{cls,seg}
```

### 3.2 Label mapping to the canonical 25 classes (`data_mapping.json`)
* **Graph-F / FPIC**: the mask colours are the official FPIC/PCBSegClassNet palette (e.g. R = (255,0,0), C = (255,255,0), U = (0,234,255) ...; taken from `CandleLabAI/PCBSegClassNet/src/data/create_mask.py`), whose class order is *identical* to the assignment's 25 IDs. Each colour -> class id; **instances = 8-connected components** of each class colour (components < 40 px are dropped as annotation noise). Masks are pixel-accurate.
* **Graph-W / WACV**: free-text labels `"<component type> <designator>"` are mapped by type, using the designator prefix to disambiguate:

| WACV type | -> class | | WACV type | -> class |
|---|---|---|---|---|
| resistor | R | | led | LED |
| capacitor, electrolytic capacitor | C | | button | BTN |
| ic (designator U) / clock | U | | ferrite bead | FB |
| ic (designator IC) | IC | | switch (SW) / switch (S) | SW / S |
| transistor (Q) / (CR) | Q / CR | | transformer | T |
| connector (J, CN) / (P) / (JP) | J / P / JP | | fuse | F |
| inductor | L | | jumper, resistor jumper, capacitor jumper | JP |
| diode, zener diode, diode zener array | D | | resistor network | RN |
| test point | TP | | | |

  **Ignored / void**: `text`, `component text`, `pads`, `pins`, `unknown`, `emi filter`, `potentiometer`, `display`, `heatsink`, `battery`, `buzzer` (silkscreen text or classes outside the taxonomy). Graph-W provides boxes only, so for segmentation its instance mask is the filled box.

### 3.3 Instance statistics after mapping (crops)
| Split | R | C | U | Q | J | L | RA | D | RN | TP | IC | P | CR | M | BTN | FB | CRA | SW | T | F | V | LED | S | QA | JP | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---:|
| train | 8832 | 7994 | 906 | 676 | 898 | 601 | 343 | 388 | 360 | 418 | 233 | 294 | 192 | 12 | 109 | 94 | 42 | 70 | 44 | 51 | 26 | 176 | 38 | 29 | 173 | 22999 |
| val | 1761 | 1791 | 108 | 135 | 120 | 83 | 90 | 86 | 32 | 52 | 88 | 33 | 32 | 2 | 32 | 29 | 12 | 23 | 5 | 7 | 15 | 26 | 0 | 8 | 81 | 4651 |
| test | 2033 | 2580 | 313 | 93 | 156 | 92 | 5 | 64 | 56 | 95 | 61 | 34 | 31 | 65 | 16 | 11 | 0 | 14 | 7 | 18 | 0 | 57 | 3 | 0 | 28 | 5832 |

Extremely imbalanced (R + C ~ 75 %). Macro metrics are averaged over the classes present in the evaluated split (22 classes in test).
Segmentation tiles: Graph-F boards are downscaled by 0.5 and cut into 1024x1024 tiles with 20 % overlap; Graph-W boards are used at native resolution -> **1357 / 265 / 611** train/val/test tiles.

**No external data was added: data ratio r = 1.0 (A_i = 1).** On-the-fly augmentation only.

---

## 4. Exercise 1 - Classification

### Method
* **Input**: crop of each annotated component box (+15 % context padding), resized to 96x96 (upsampled to 128x128 on the GPU for the `*_strong128` trials).
* **Imbalance strategy**: (i) class-weighted loss with weights ∝ 1/√freq, (ii) focal loss (γ = 2) with label smoothing 0.05, (iii) √-balanced sampling (sampling weight ∝ 1/√freq); compared across trials.
* **Augmentation** (GPU, on-the-fly): h/v flips, transpose (90° rotations - PCB parts are orientation-free), brightness/contrast and per-channel colour jitter.
* **Optimiser**: AdamW (wd 0.02), One-Cycle LR, bf16 autocast; best epoch selected on **validation macro-F1**.
* **Threshold t\***: prediction = argmax if max-softmax >= t, otherwise *abstain* (counts as a miss). P(t), R(t), F1(t) are computed on validation for t ∈ [0, 1] (step 0.01); **t\* = argmax validation macro-F1 is frozen** and only then applied to test.
* **Model selection**: the checkpoint copied to `checkpoints/best_classification.ckpt` is the trial with the highest **validation** S_cls (never test).

| Trial | Architecture / source | Why |
|---|---|---|
| `cls_scratch_cnn` | custom depthwise-separable CNN (~0.12 M params), random init | extreme efficiency baseline |
| `cls_mnv3s_partial` | MobileNetV3-Small-100 (timm, ImageNet-1k weights), only last 2 blocks + head trainable | transfer learning with very few trainable params |
| `cls_mnv3s_finetune` | MobileNetV3-Small-100 (timm, ImageNet), full fine-tune | ablation: frozen vs. full fine-tune |
| `cls_effb0_finetune` | EfficientNet-B0 (timm, ImageNet), full fine-tune | larger-capacity reference |
| `cls_mnv3s_strong128` | MobileNetV3-Small-100 (ImageNet), full fine-tune, 128 px input, **strong aug** | ablation: input resolution + geometric aug (random rotation ±14°, scale ±20 %, shift ±5 %, blur) |
| `cls_effb0_strong128` | EfficientNet-B0 (ImageNet), same recipe | capacity ablation under the strong recipe |
| `cls_scratch_strong` | scratch CNN, strong aug, focal + √-balanced sampling, 60 epochs | does strong aug help a tiny model? |
| `<best>_seed1`, `<best>_seed2` | best-by-validation configuration re-run with seeds 1, 2 | mean ± std over 3 seeds |

S_cls = 0.20·P_macro + 0.20·R_macro + 0.60·F1_macro.

### Results (test split, threshold frozen from validation)
<!-- RESULTS_CLS -->
| Trial | Arch (init) | Loss / sampler | Total params | Trainable params | Epochs | t* (val) | Val S_cls | Test P_macro | Test R_macro | Test F1_macro | **Test S_cls** | Runtime (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls_scratch_cnn | scratch_cnn (scratch) | ce_weighted / none | 115,705 | 115,705 | 30 | 0.36 | 0.8493 | 0.4213 | 0.3424 | 0.3645 | **0.3715** | 85.0 |
| cls_mnv3s_partial | mobilenetv3_small_100 (ImageNet, last-2-blocks+head trainable) | focal / sqrt_balanced | 1,543,481 | 1,352,961 | 25 | 0.36 | 0.8635 | 0.4749 | 0.4088 | 0.4186 | **0.4279** | 51.6 |
| cls_mnv3s_finetune | mobilenetv3_small_100 (ImageNet) | focal / sqrt_balanced | 1,543,481 | 1,543,481 | 25 | 0.57 | 0.8877 | 0.5712 | 0.3783 | 0.4307 | **0.4483** | 83.9 |
| cls_effb0_finetune | efficientnet_b0 (ImageNet) | focal / sqrt_balanced | 4,039,573 | 4,039,573 | 20 | 0.54 | 0.8849 | 0.4930 | 0.3868 | 0.4190 | **0.4274** | 152.4 |
| cls_mnv3s_strong128 (selected) | mobilenetv3_small_100 (ImageNet) | focal / sqrt_balanced | 1,543,481 | 1,543,481 | 40 | 0.67 | 0.9252 | 0.6035 | 0.3962 | 0.4549 | **0.4729** | 105.4 |
| cls_effb0_strong128 | efficientnet_b0 (ImageNet) | focal / sqrt_balanced | 4,039,573 | 4,039,573 | 30 | 0.59 | 0.9099 | 0.5698 | 0.4044 | 0.4561 | **0.4685** | 257.8 |
| cls_scratch_strong | scratch_cnn (scratch) | focal / sqrt_balanced | 115,705 | 115,705 | 60 | 0.51 | 0.7803 | 0.3827 | 0.3411 | 0.3470 | **0.3530** | 97.6 |
| cls_mnv3s_strong128_seed1 | mobilenetv3_small_100 (ImageNet) | focal / sqrt_balanced | 1,543,481 | 1,543,481 | 40 | 0.55 | 0.9074 | 0.5413 | 0.4333 | 0.4691 | **0.4764** | 118.1 |
| cls_mnv3s_strong128_seed2 | mobilenetv3_small_100 (ImageNet) | focal / sqrt_balanced | 1,543,481 | 1,543,481 | 40 | 0.71 | 0.9165 | 0.5683 | 0.4029 | 0.4560 | **0.4678** | 116.3 |

**Seed repeats of `cls_mnv3s_strong128`** (seeds 42, 1, 2), test mean ± std over 3 runs:

| Metric | Mean ± std |
|---|---|
| precision_macro | 0.5711 ± 0.0312 |
| recall_macro | 0.4108 ± 0.0198 |
| f1_macro | 0.4600 ± 0.0079 |
| S_cls | 0.4724 ± 0.0043 |

Per-class test metrics of the selected model (**cls_mnv3s_strong128**, chosen by validation S_cls, t* = 0.67):

| Class | Support | P | R | F1 |
|---|---:|---:|---:|---:|
| R | 2033 | 0.9710 | 0.9208 | 0.9452 |
| C | 2580 | 0.9741 | 0.9167 | 0.9445 |
| U | 313 | 0.7432 | 0.7029 | 0.7225 |
| Q | 93 | 0.6071 | 0.5484 | 0.5763 |
| J | 156 | 0.7101 | 0.6282 | 0.6667 |
| L | 92 | 0.5417 | 0.4239 | 0.4756 |
| RA | 5 | 0.0000 | 0.0000 | 0.0000 |
| D | 64 | 0.3333 | 0.1875 | 0.2400 |
| RN | 56 | 0.8864 | 0.6964 | 0.7800 |
| TP | 95 | 0.9355 | 0.3053 | 0.4603 |
| IC | 61 | 0.0519 | 0.0656 | 0.0580 |
| P | 34 | 0.6486 | 0.7059 | 0.6761 |
| CR | 31 | 0.9000 | 0.2903 | 0.4390 |
| M | 65 | 0.0000 | 0.0000 | 0.0000 |
| BTN | 16 | 1.0000 | 0.4375 | 0.6087 |
| FB | 11 | 1.0000 | 0.2727 | 0.4286 |
| SW | 14 | 0.7143 | 0.3571 | 0.4762 |
| T | 7 | 0.0000 | 0.0000 | 0.0000 |
| F | 18 | 0.5000 | 0.1111 | 0.1818 |
| LED | 57 | 0.9608 | 0.8596 | 0.9074 |
| S | 3 | 0.0000 | 0.0000 | 0.0000 |
| JP | 28 | 0.8000 | 0.2857 | 0.4211 |
<!-- /RESULTS_CLS -->

Plots per trial in `results/classification/`: `<trial>_PRF_threshold.png` (P(t), R(t), F1(t) on val & test with t\*), `<trial>_loss_acc.png` (train/val loss, accuracy, val macro-F1), `<trial>_confusion_matrix.png`, `<trial>_per_class.png`, `trial_comparison.png`; board visualisations `test_<dataset>_<board>_pred_boxes.png`.

---

## 5. Exercise 2 - Instance segmentation

### Method
* **Model**: Ultralytics YOLO-seg (one-stage detector + prototype-mask head), initialised from COCO weights and **fully fine-tuned** on my tiles with the 25-class head.
* **Tiling**: high-resolution boards -> 1024x1024 tiles (Graph-F at 0.5 scale) so that 0402/0603 passives stay >= 8-10 px; inference re-tiles full boards and merges with class-wise NMS (IoU 0.5).
* **Loss terms** (logged per epoch): box (CIoU), seg (mask BCE), cls (BCE), DFL - see `<trial>_losses_metrics.png`.
* **Augmentation**: mosaic, random rotation up to ±90°, h/v flips, HSV, scale/translate (close-mosaic in the last 5 epochs).
* **Threshold t\***: mean mask-F1(t) over classes on **validation** -> t\* = argmax, frozen and embedded in `best_segment.ckpt`; test mask-F1 is read at t\*.
* **Selection**: `best_segment.ckpt` = trial with the highest **validation** S_seg.

| Trial | Model | Input | Why |
|---|---|---|---|
| `seg_yolo11n_1024` | YOLO11n-seg (~2.9 M) | 1024 | main configuration, full-tile resolution |
| `seg_yolo11n_640` | YOLO11n-seg | 640 | ablation: input resolution vs. small parts |
| `seg_yolov8n_1024` | YOLOv8n-seg (~3.4 M) | 1024 | ablation: architecture generation |
| `seg_yolo11n_1024_long` | YOLO11n-seg, initialised from the best `seg_yolo11n_1024` weights | 1024 | ablation: longer training (continued for another 0.6 h) |

All segmentation trials use a fixed wall-clock budget (Ultralytics `time=` argument) because my HPC allocation is half of one GPU with 4 CPU cores, so the number of epochs differs between trials.

S_seg = 0.20·AP50 + 0.50·mAP50:95 + 0.30·F1_mask (mask AP as defined by Ultralytics / COCO 101-point interpolation, IoU 0.50:0.05:0.95).

### Results (test tiles, t\* frozen from validation)
<!-- RESULTS_SEG -->
| Trial | Init weights | imgsz | Params (all trainable) | Epochs | t* (val) | Val S_seg | Test AP50 | Test mAP50:95 | Test mask F1@t* | **Test S_seg** | Final train loss | Final val loss | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seg_yolo11n_1024 | yolo11n-seg.pt (COCO) | 1024 | 2,863,483 | 18 | 0.208 | 0.5424 | 0.2015 | 0.1102 | 0.2226 | **0.1622** | 4.6731 | 4.9106 | 1406.5 |
| seg_yolo11n_640 | yolo11n-seg.pt (COCO) | 640 | 2,863,483 | 25 | 0.265 | 0.4572 | 0.1337 | 0.0684 | 0.1672 | **0.1111** | 5.3441 | 5.5777 | 563.5 |
| seg_yolov8n_1024 | yolov8n-seg.pt (COCO) | 1024 | 3,396,603 | 21 | 0.260 | 0.5108 | 0.1695 | 0.0965 | 0.2068 | **0.1442** | 4.8950 | 5.0577 | 924.1 |
| seg_yolo11n_1024_long (selected) | warm start from seg_yolo11n_1024 | 1024 | 2,863,483 | 47 | 0.482 | 0.6518 | 0.2405 | 0.1376 | 0.2691 | **0.1976** | 3.9317 | 4.3054 | 2165.2 |

Class-wise test metrics of the selected model (**seg_yolo11n_1024_long**, chosen by validation S_seg, t* = 0.482):

| Class | AP50 | AP50:95 | F1@t* |
|---|---:|---:|---:|
| R | 0.7194 | 0.3221 | 0.7406 |
| C | 0.5329 | 0.2376 | 0.5975 |
| U | 0.4541 | 0.3311 | 0.4911 |
| Q | 0.3329 | 0.1868 | 0.4141 |
| J | 0.2999 | 0.1990 | 0.2970 |
| L | 0.1254 | 0.0887 | 0.2232 |
| RA | 0.0818 | 0.0415 | 0.0000 |
| D | 0.0464 | 0.0286 | 0.0685 |
| RN | 0.5401 | 0.2358 | 0.5599 |
| TP | 0.0454 | 0.0268 | 0.1024 |
| IC | 0.0186 | 0.0141 | 0.0205 |
| P | 0.4421 | 0.3352 | 0.5044 |
| CR | 0.2138 | 0.1524 | 0.2873 |
| M | 0.0000 | 0.0000 | 0.0000 |
| BTN | 0.3171 | 0.1928 | 0.4479 |
| FB | 0.1313 | 0.0814 | 0.2026 |
| SW | 0.1407 | 0.1240 | 0.1766 |
| T | 0.0227 | 0.0173 | 0.0445 |
| F | 0.0005 | 0.0003 | 0.0000 |
| LED | 0.5773 | 0.2943 | 0.5101 |
| S | 0.0070 | 0.0061 | 0.0000 |
| JP | 0.2423 | 0.1109 | 0.2311 |
<!-- /RESULTS_SEG -->

Plots in `results/segmentation/`: `<trial>_losses_metrics.png` (all loss terms, val AP per epoch, P/R/F1 vs confidence with t\*), `<trial>_PR_curve.png` (class-wise mask PR), `<trial>_classwise.png` (class-wise AP50, AP50:95, F1), `trial_comparison.png`; overlays `test_<dataset>_<board>_pred_masks.png`.

---

## 6. Discussion

**Validation vs. test gap.** Both tasks score much higher on validation than on test (e.g. S_cls ~ 0.92 vs 0.47). The validation images come from the same boards as training (many Graph-F boards have a front `f` and back `b` image, and boards are split by image), while the official test split contains boards that are never seen in training. The test class distribution is also different: Motor (M) has 65 test instances but only 12 in train, and RA has 343 train vs 5 test instances. Since macro averaging weights every class equally, a few rare, poorly-represented classes pull the macro scores down even though R and C are classified with F1 ~ 0.94. I did not use the test split for any decision, so I report these numbers as they are.

**Classification ablations.**
* Pretraining matters: the 0.12 M scratch CNN reaches 0.37 test S_cls, ImageNet-initialised MobileNetV3-Small 0.43-0.47.
* Freezing the early layers (`partial`) saves only 12 % of the parameters and costs ~0.02 S_cls compared to full fine-tuning.
* Bigger is not better here: EfficientNet-B0 (4.0 M) is never better than MobileNetV3-Small (1.5 M) under the same recipe.
* The largest gain came from the input pipeline: 128 px input plus geometric augmentation (rotation/scale/shift/blur) improved MobileNetV3-Small from 0.448 to 0.473. The same augmentation hurts the tiny scratch CNN (0.372 -> 0.353), which underfits.
* Threshold: t\* chosen on validation (0.55-0.71) mostly trades recall for precision. On test, F1(t) is fairly flat up to t ~ 0.6, so the frozen t\* costs little.
* Seeds: three seeds of the selected configuration give S_cls 0.472 ± 0.004, so the differences between configurations above ~0.01 are meaningful.

**Segmentation ablations.**
* Input resolution is the most important factor: the same YOLO11n-seg trained on 640 px inputs (tiles downsampled from 1024) loses about a third of its mAP, because 0402/0603 passives become only a few pixels wide.
* YOLO11n-seg (2.9 M) beats YOLOv8n-seg (3.4 M) at equal resolution and budget.
* Validation mAP was still increasing when the time budget ended, so I continued training from the best `seg_yolo11n_1024` checkpoint for another 0.6 h (`seg_yolo11n_1024_long`). This improved test S_seg from 0.162 to 0.198 (AP50 0.202 -> 0.241, mAP50:95 0.110 -> 0.138, mask F1 0.223 -> 0.269) with the same 2.86 M parameters, and it is the model in `best_segment.ckpt` (selected by validation S_seg).
* Per class (final model), R, C, LED and RN (AP50 0.53-0.72) and U, P (~0.45) are segmented reasonably, J reaches 0.30; rare classes such as M, F, S and T stay close to 0, and Graph-W-only classes have box-shaped masks, which lowers their mask AP.

**Limitations.** Single seed for segmentation (compute budget), short training schedules, Graph-W masks are box-shaped, and some FPIC colours are close to each other, so a few instances may be merged when touching components share a class.

---

## 7. Reproduction

### 7.1 On BITS Sharanga HPC
```bash
git clone <this repo> ~/CSF425_2026_13 && cd ~/CSF425_2026_13
python scripts/download_data.py --out data/raw
python src/prepare_data.py --workers 4
touch READY && sbatch scripts/hpc_job.slurm                     # runs scripts/hpc_pipeline.sh (4 cls + 3 seg trials)
srun --jobid=<jobid> --overlap bash scripts/hpc_extra_cls.sh    # extra cls ablations + seed repeats, inside the same allocation
sbatch scripts/hpc_job_seg_long.slurm                           # seg_yolo11n_1024_long (needs checkpoints/seg_yolo11n_1024.pt)
```
Partition `gpu_rtx_pro_6000_6_csis_hyd`, QoS `gpu_csis_course` (<= 4 CPU, <= 50 % of one GPU via MPS).

### 7.2 Individual steps
```bash
python src/classification/train.py --trial cls_mnv3s_partial         # any trial name from config.yml
python src/segmentation/train.py  --trial seg_yolo11n_1024 --hours 0.4
python scripts/make_report.py                                        # refresh tables in this README
```

### 7.3 Inference (standalone, uses only external packages)
```bash
bash run_classification.sh                                  # official test boards -> results/classification/
bash run_classification.sh --image board.jpg --xml board.xml
bash run_segmentation.sh                                    # official test boards + test metrics -> results/segmentation/
bash run_segmentation.sh --image board.jpg --scale 1.0 --no-eval
```
Both scripts default to `checkpoints/best_*.ckpt` and `data/raw/GraphPCB`, and run on CPU if no GPU is present.

Seeds: 42 everywhere (`config.yml`). The selected classification configuration was repeated with seeds 1 and 2 and is reported as mean ± std over 3 seeds (Section 4); segmentation trials are single-seed because of the time budget.

---

## 8. Citations / third-party material
* **GraphPCB** dataset (Graph-W, Graph-F; MIT): https://github.com/BlueSkyLT/GraphPCB, Kaggle `irislan/graphpcb`.
* **WACV 2019 PCB dataset**: Kuo et al., *Data-Efficient Graph Embedding Learning for PCB Component Detection*, WACV 2019.
* **FPIC / FPIC-component**: Jessurun et al., *FPIC: A Novel Semantic Dataset for Optical PCB Assurance*, ACM JETC 2023; https://datasetninja.com/fpic-component (CC BY-NC-ND 4.0).
* **PCBSegClassNet**: Makwana et al., ESWA 2023 - FPIC mask colour palette taken from https://github.com/CandleLabAI/PCBSegClassNet (`src/data/create_mask.py`).
* **Ultralytics YOLO11 / YOLOv8** (AGPL-3.0), COCO-pretrained `yolo11n-seg.pt`, `yolov8n-seg.pt`: https://github.com/ultralytics/ultralytics.
* **timm** (Apache-2.0) ImageNet-pretrained MobileNetV3-Small-100 / EfficientNet-B0: https://github.com/huggingface/pytorch-image-models.
