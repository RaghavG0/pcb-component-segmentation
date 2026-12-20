# PCB Component Classification and Segmentation

I built this project to find and label electronic components on printed circuit boards (PCBs). It has two parts:

1. **Supervised learning on GraphPCB** ([`Assignment1/`](Assignment1/README.md)). I classify component crops into 25 classes and train an instance segmentation model on the board images.
2. **Zero-shot transfer to DSLR photos** ([`Assignment2/`](Assignment2/README.md)). I designed a compact Mask2Former-style network, trained it only on the labelled GraphPCB data, and ran it on whole-board DSLR photographs that have no component labels. It gives a semantic map (one class per pixel) and an instance set (one mask, class and confidence per component).

Both parts use the same 25-class taxonomy (R, C, U, Q, J, L, RA, D, RN, TP, IC, P, CR, M, BTN, FB, CRA, SW, T, F, V, LED, S, QA, JP) and the same data pipeline.

## Results at a glance

| Part | Task | Final model | Parameters | Headline result |
|---|---|---|---:|---|
| 1 | Component classification | MobileNetV3-Small-100 (ImageNet), 128 px input, strong augmentation | 1.54 M | test S_cls **0.473** (0.472 ± 0.004 over 3 seeds) |
| 1 | Instance segmentation | YOLO11n-seg (COCO), 1024 px tiles | 2.86 M | test S_seg **0.198** (AP50 0.241, mAP50:95 0.138) |
| 2 | Semantic segmentation (zero-shot) | compact Mask2Former (`m2f_pcb`) | 19.30 M | source-val C1 **0.738**; board-disjoint test C1 0.222 |
| 2 | Instance segmentation (zero-shot) | same network | 19.30 M | source-val C2 **0.821**; board-disjoint test C2 0.347; **84.5 %** of human-labelled DSLR ICs recovered |

S_cls = 0.2·P + 0.2·R + 0.6·F1 (macro). S_seg = 0.2·AP50 + 0.5·mAP50:95 + 0.3·mask F1. C1 = 0.75·F1_sem + 0.25·mIoU. C2 = 0.75·F1_inst + 0.25·AP50.

## What I did

**Part 1: supervised baselines**

* Wrote the data pipeline: GraphPCB download (HTTP range reads, no Kaggle key), label mapping from two different annotation formats (FPIC colour masks and WACV free-text boxes) to the 25 classes, seeded image-level splits, and tiling of 8k-pixel boards into 1024 × 1024 tiles so that 0402/0603 passives stay visible.
* Compared seven classifiers, from a 0.12 M-parameter depthwise-separable CNN trained from scratch to EfficientNet-B0, with focal loss, √-balanced sampling and an abstention threshold chosen on validation only.
* Fine-tuned YOLO11n-seg and YOLOv8n-seg at two input resolutions. Resolution mattered most: 640 px input lost a third of the mAP.

**Part 2: zero-shot DSLR segmentation**

* Re-implemented Mask2Former in plain PyTorch (ConvNeXt-Nano backbone, deformable-attention pixel decoder via `grid_sample`, masked-attention decoder with 300 queries), small enough to stay under a 23.57 M parameter ceiling.
* Added encoder top-k query selection, a boundary-weighted mask loss, area-preserving soft mask targets, repeat-factor sampling and domain-gap augmentation (including a synthetic off-board background), and measured each change in a controlled three-trial ablation.
* Refined box-only Graph-W labels into masks with SAM 2.1, kept only when the mask fits its box.
* Found that the inherited validation split shares physical boards with training, and built board-disjoint evaluation sets to measure generalisation to unseen boards honestly.
* Built a YOLO26-L + SAM 2.1 teacher purely as a diagnostic, checked it against the human IC boxes, and added Grad-CAM for both tasks to explain predictions and failure cases.
* Kept every threshold and model choice on source validation only; DSLR data was never used for training or tuning.

## Repository layout

```
.
├── Assignment1/   part 1: data preparation, classification, YOLO instance segmentation
│   ├── src/                 prepare_data.py, classification/, segmentation/
│   ├── scripts/             download, SLURM jobs, report tables
│   ├── checkpoints/         best_classification.ckpt, best_segment.ckpt
│   ├── results/             metrics JSON and plots
│   └── run_*.sh, inference_*.py   standalone inference
└── Assignment2/   part 2: compact Mask2Former, zero-shot DSLR inference
    ├── src/                 common/ (model, data, metrics), instance/, semantic/, teacher/, baseline/
    ├── scripts/             pipeline, evaluation, plots, benchmark
    ├── checkpoints/         best_semantic.ckpt, best_instance.ckpt
    ├── samples/             one DSLR board for a quick test
    ├── results/             semantic/instance outputs, plots, evaluation JSON
    └── run_*.sh, inference_*.py   standalone inference
```

Each folder has its own README with the full method, every results table, and reproduction steps.

## Quick start

```bash
# inference only (CPU is fine)
python -m venv venv && source venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install timm==1.0.30 numpy opencv-python-headless pillow matplotlib

cd Assignment2
bash run_semantic.sh --gradcam      # samples/ -> results/semantic/
bash run_instance.sh --gradcam      # samples/ -> results/instance/
```

Training was done on a SLURM cluster with an NVIDIA RTX PRO 6000 Blackwell (half a GPU via MPS) and 4 CPU cores; Python 3.11.13, PyTorch 2.7.1+cu128, timm 1.0.30, Ultralytics 8.4.176. See the part READMEs for the full pipelines.

## Data

* **GraphPCB** (Graph-W from the WACV 2019 PCB dataset, Graph-F from FPIC): https://github.com/BlueSkyLT/GraphPCB
* **PCB DSLR** (Pramerdorfer & Kampel, MVA 2015): https://zenodo.org/records/3886553

Datasets are not included in this repository; the download scripts and instructions are in the part READMEs.

## Author

Raghav Gulati ([@RaghavG0](https://github.com/RaghavG0))
