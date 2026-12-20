# Assignment II: Zero-Shot PCB DSLR Segmentation

CS F425 Deep Learning, Project Assignment-II (BITS Pilani Hyderabad, Sem I 2026-27).

Everything for Assignment II is inside `Assignment2/`. Assignment I is unchanged in `Assignment1/`.

I train one compact Mask2Former-style network (**19.30 M inference parameters**, below the YOLO26-M-seg ceiling of 23.57 M) **only on the labelled source data from Assignment I** (Graph-W + Graph-F). I freeze it and then run it on the PCB DSLR images (Pramerdorfer & Kampel, MVA 2015) without any target-domain training. The same checkpoint family gives:

1. **Q1 - semantic segmentation**: one of 25 component classes or background 0 for every pixel.
2. **Q2 - instance segmentation**: a set of components, each with a 25-class label, a confidence and its own binary mask.

> **Zero-shot statement.** No DSLR image, DSLR annotation (IC boxes or board masks) or DSLR teacher pseudo-label was used for weight training, hyper-parameter choice, threshold choice or checkpoint selection. All of those decisions use the Graph-W/Graph-F source validation split. DSLR images are only seen by the frozen model at inference time. The DSLR board masks and IC boxes are used only after everything was frozen, as the proxy checks the assignment allows (Section 6.5).

---

## 1. Repository layout

```
Assignment2/
├── README.md                 this file
├── config.yml                environment, paths, all hyper-parameters and the three trial definitions
├── requirements-lock.txt     pip freeze of the training environment
├── data_mapping.json         25 class IDs + colours, U/IC and SW/S rules, source->class mapping, pseudo-reference schema
├── inference_semantic.py     standalone Q1 inference (model, tiling, rendering, Grad-CAM; no import from src/)
├── inference_instance.py     standalone Q2 inference (same, plus instance IDs, JSON and mask-conditioned Grad-CAM)
├── run_semantic.sh           one-command launcher for inference_semantic.py
├── run_instance.sh           one-command launcher for inference_instance.py
├── checkpoints/              best_semantic.ckpt, best_instance.ckpt
├── samples/                  one DSLR board for a quick test run
├── src/
│   ├── common/               model.py (network), dataset.py, prepare_tiles.py, refine_graphw_sam.py,
│   │                         engine.py (tiled inference), evaluate.py, metrics.py, rle.py, subset.py, utils.py
│   ├── semantic/             eval_semantic.py (re-scores a run's best_semantic.pt on source validation, per class)
│   ├── instance/             train.py, criterion.py (matching + losses), score_pseudo.py
│   ├── teacher/              train_teacher.py (YOLO26-L-seg 25-class), pseudo_label.py (YOLO26-L + SAM 2.1)
│   └── baseline/             a1_baseline.py (Assignment I YOLO11n-seg ported to the same protocol)
├── scripts/
│   ├── job_main.slurm        SLURM job for BITS Sharanga (runs pipeline.sh)
│   ├── pipeline.sh           prepare -> smoke test -> 3 trials + teacher -> A-I baseline -> finalize
│   ├── stage_*.sh            the individual stages (with automatic retry/resume)
│   ├── job_teacher_ref.slurm re-runs only the teacher references + pseudo scoring + plots
│   ├── job_heldout.slurm     board-disjoint source evaluation of the final model + flip-TTA check (Section 6.3)
│   ├── select_final.py       picks the final trial on source validation C1 + C2
│   ├── export_checkpoint.py  run checkpoint -> self-contained best_*.ckpt (fp16 weights + threshold + metadata)
│   ├── benchmark.py          parameter audit, ms/tile and peak memory for every model
│   ├── make_plots.py         all figures in results/plots/
│   ├── make_qualitative.py   source vs. target qualitative figure
│   ├── make_gradcam_plot.py  Grad-CAM summary plot
│   ├── make_teacher_compare.py  teacher vs. student figure per board
│   ├── eval_source_heldout.py   board-disjoint source evaluation, size bins, boundary F1, FP types
│   ├── dslr_proxy_checks.py     board-mask and IC-box proxy checks on DSLR
│   ├── make_stats.py         results/{semantic,instance}/*_stats.json
│   └── make_submission.sh    builds CSF425_2026_13_Assignment-II.zip from the committed files
├── logs/                     training, teacher, baseline and finalize logs of the runs reported here
└── results/
    ├── semantic/             <board_id>_{rgb,overlay,black_masks,gradcam,confidence}.png, <board_id>_semantic.png (label map),
    │                         <board_id>_stats.json, semantic_stats.json, run_manifest.json
    ├── instance/             <board_id>_{rgb,overlay,black_masks,gradcam,gradcam_instances}.png, <board_id>_inst_ids.png,
    │                         <board_id>_instances.json, instance_stats.json, run_manifest.json
    ├── pseudo_reference/     pseudo-reference scores of every model, teacher summary, <board>_teacher_vs_student.png (diagnostic only)
    ├── source_heldout_eval.json  board-disjoint source results (Section 6.3)
    ├── dslr_proxy_checks.json    board-mask / IC-box proxy checks (Section 6.5)
    ├── benchmark.json        parameter audit, ms/tile, peak memory
    └── plots/                losses, P/R/F1-vs-threshold, per-class, ablation, qualitative and pseudo-reference figures
```

---

## 2. Environment

| Item | Version |
|---|---|
| Training hardware | BITS Sharanga HPC, `gpunode8`, NVIDIA RTX PRO 6000 Blackwell (96 GB) shared through MPS (`--gres=mps:50`), 4 CPU cores, 78 GB RAM |
| Python | 3.11.13 |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| timm | 1.0.30 (ConvNeXt-Nano backbone) |
| Ultralytics | 8.4.176 (YOLO26 teacher, SAM 2.1, A-I baseline) |
| Others | numpy, scipy, opencv-python-headless, pillow, matplotlib, pyyaml, pandas |

The exact package list of the training run is `requirements-lock.txt` (pip freeze written by the job).

The two standalone inference pairs were tested in a **fresh** environment on a different machine (Windows 11, CPU only, Python 3.13): a new venv with only the packages in the next paragraph, a folder containing only `inference_*.py`, `run_*.sh`, `checkpoints/` and `samples/`, and `bash run_semantic.sh --gradcam` / `bash run_instance.sh --gradcam`. Both ran to the end and wrote all outputs, with the same result as on the cluster (pcb1: 9.45 % foreground, 549 instances). On that 16 GB laptop one full 4928 x 3280 board took about 7 min (semantic + Grad-CAM) and 4.5 min (instance + Grad-CAM). Run the two launchers one after the other: two full-board CPU runs in parallel ran out of memory there.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && ~/.local/bin/uv python install 3.11.13
$(~/.local/bin/uv python find 3.11.13) -m venv ~/venv_csf425 && source ~/venv_csf425/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install timm==1.0.30 ultralytics==8.4.176 scipy opencv-python-headless numpy pillow matplotlib pyyaml pandas
```

Only inference needs: `torch`, `torchvision`, `timm`, `numpy`, `opencv-python-headless`, `pillow`, `matplotlib`. It runs on CPU if there is no GPU (`--cpu`). CPU-only install:

```bash
python -m venv venv_inf && source venv_inf/bin/activate          # Windows: venv_inf\Scripts\activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install timm==1.0.30 numpy opencv-python-headless pillow matplotlib
```

---

## 3. Data

### 3.1 Source domain (training): Graph-W + Graph-F from Assignment I

Same data, same 25-class mapping and same image-level splits as Assignment I (`../Assignment1/README.md`, Section 3).

| Dataset | Train | Val | Test (not used here) |
|---|---:|---:|---:|
| Graph-W | 31 | 6 | 10 |
| Graph-F | 98 | 17 | 47 |

Validation is a seeded (42) 15 % of the official training images. It is the **only** data used for checkpoint selection and thresholds.

**Board identity in the source split (honest disclosure).** These image-level splits come from Assignment I. When I re-checked them by physical board for Assignment II, 18 of the 23 validation images (Graph-W 4/6, Graph-F 14/17) belong to a board that also has an image in train (the other side `Top/Bottom`, or another crop `pcb_<N>{f,b}_cc_*` of the same board). The official GraphPCB test split also shares boards with train/val (Graph-W 7/10, Graph-F 17/47). Re-splitting would have meant retraining every model, so instead I built two **board-disjoint** source sets that were never used for any decision and re-scored all models on them (Section 6.3): *val-clean* (5 validation images whose board has no training image, 57 tiles) and *test-clean* (33 official test images whose board is in neither train nor validation, 330 tiles). The DSLR side has no such problem: the student never sees DSLR data, and the public subset uses one view per board.

```bash
cd ../Assignment1
python scripts/download_data.py --out data/raw         # GraphPCB, ~6 GB
python src/prepare_data.py --workers 4                 # writes data/processed/splits.json and data/processed/seg (YOLO tiles)
cd ../Assignment2
mkdir -p data && ln -s ../../Assignment1/data/raw data/raw
cp ../Assignment1/data/processed/splits.json data/a1_splits.json
ln -s ../../Assignment1/data/processed/seg data/a1_yolo  # only used by the teacher and the A-I baseline
```

**What changed in the source labels compared to Assignment I.** Graph-W only has boxes, so in Assignment I its instance masks were filled rectangles. For Assignment II, `src/common/refine_graphw_sam.py` prompts frozen SAM 2.1-B with every Graph-W **train/val** box and keeps the SAM mask only when it fills at least 35 % of the box and at most 20 % of it lies outside the box. Otherwise the box is kept. The assignment allows using the teacher on source-domain training data. SAM runs once, offline, and is **not** part of the student at inference time. SAM was accepted for 3,454 of 5,003 Graph-W boxes (69.0 %, `data/graphw_sam/report.json`); the rest stay boxes.

Tiles (`src/common/prepare_tiles.py`): Graph-F at 0.5 scale, Graph-W at 1.0, 1024 x 1024 tiles with 20 % overlap. Train tiles without any component are dropped. This gives 1,357 train tiles (49,782 instances) and 265 validation tiles (10,120 instances).

**No external images were added: r = 1.0, so A_i = 1.**

### 3.2 Target domain (zero-shot inference only): PCB DSLR

* Paper: C. Pramerdorfer, M. Kampel, *A Dataset for Computer-Vision-Based PCB Analysis*, MVA 2015, DOI 10.1109/MVA.2015.7153209.
* Data: Zenodo record 3886553, DOI 10.5281/zenodo.3886553. The Zenodo record metadata gives the license as CC BY 4.0 (the assignment text says non-commercial research use; I use it only for coursework and credit the authors). 748 images of 165 boards, 4928 x 3280, Nikon D4. `samples/pcb1_rec1.jpg` is one unmodified image from this dataset (board 1, view 1), included only as the sample input for the launchers.

```bash
mkdir -p pcb_dslr_download && cd pcb_dslr_download
for i in $(seq 1 8); do
  curl -L --fail --retry 5 -C - -o "cvl_pcb_dslr_${i}.zip" "https://zenodo.org/records/3886553/files/cvl_pcb_dslr_${i}.zip?download=1"
done
cat > checksums.md5 <<'EOF'
480cbb572441f2b6fb013db965d3d4a1  cvl_pcb_dslr_1.zip
8df69ce61a65b92aee058197453b594d  cvl_pcb_dslr_2.zip
b1288448f60e4e06d14ba5a14ccafb96  cvl_pcb_dslr_3.zip
fc02ff0ff932c6774dd0136b4330f4f8  cvl_pcb_dslr_4.zip
49f24f8b4d622cd601cb058cfe49e78c  cvl_pcb_dslr_5.zip
5c7c3a63d487069419d95040c998da71  cvl_pcb_dslr_6.zip
698245b24a835ca10da07b4665e90e84  cvl_pcb_dslr_7.zip
e02e2e5cf2b088d5d0bab4bfa9cd7fad  cvl_pcb_dslr_8.zip
EOF
md5sum -c checksums.md5                         # official MD5 values from the Zenodo record (checked against the Zenodo API)
for f in cvl_pcb_dslr_*.zip; do unzip -t "$f" > /dev/null || exit 1; done
for i in $(seq 1 8); do mkdir -p part_$i && unzip -q cvl_pcb_dslr_$i.zip -d part_$i; done
mkdir -p ../data/pcb_dslr && mv part_*/pcb* ../data/pcb_dslr/      # each archive holds pcb<N>/ folders at its top level
ls ../data/pcb_dslr | wc -l                                         # 165
```

Total download 6.18 GB (archives 541-975 MB each). Final layout (archive file names kept, only the `pcb<N>` folders moved):

```
data/pcb_dslr/pcb<N>/rec<M>.jpg          image
data/pcb_dslr/pcb<N>/rec<M>-mask.png     whole-board foreground mask (teacher QC step and the proxy check in Section 6.5 only)
data/pcb_dslr/pcb<N>/rec<M>-annot.txt    IC rotated boxes (cx, cy, w, h, angle) + text (proxy check in Section 6.5 only)
```

**Public diagnostic subset.** I render and diagnose on a fixed subset chosen by board identity before looking at any image: boards 1, 15, 29, ..., 155 (every 14th board, 12 boards), view `rec1` (`src/common/subset.py`). Splitting by board ID means no other view of the same physical board is mixed in. Nothing about the model is tuned on these images.

### 3.3 Class mapping (`data_mapping.json`)

* 25 component IDs 1-25 in the Assignment I order (R, C, U, Q, J, L, RA, D, RN, TP, IC, P, CR, M, BTN, FB, CRA, SW, T, F, V, LED, S, QA, JP) with the common palette. Background/void = 0 and is drawn pure black. 255 = ignore, used only in pseudo-reference maps; the student never outputs it.
* **U vs IC**: kept as two classes exactly as in Assignment I. Graph-W `ic` goes to U unless the designator prefix is `IC`; Graph-F uses the FPIC colour. No merging at training or inference.
* **SW vs S**: kept separate. Graph-W `switch` goes to SW for designator SW and to S for designator S.
* **Unknown handling**: a pixel whose best class probability is below the semantic threshold, and an instance below the instance threshold, become background 0. No new class is invented. All 25 output channels are always predicted, even for classes that do not appear on a board.

---

## 4. Model (shared by Q1 and Q2)

`src/common/model.py`, class `PCBMask2Former`, copied into both standalone inference files.

```
RGB tile 1024x1024
  -> ConvNeXt-Nano (timm, ImageNet-12k -> 1k)        strides 4, 8, 16, 32
  -> multi-scale pixel decoder: 3 x multi-scale deformable-attention encoder layers on strides 8/16/32
     + FPN-style lateral fusion to stride 4 -> per-pixel mask embeddings (192-d)
  -> masked-attention Transformer decoder: 6 layers, 300 queries, round-robin over strides 32/16/8,
     each layer's cross-attention restricted to the previous layer's predicted mask (mask > 0.5)
  -> per query: 26-way class logits (25 + no-object) and a mask = dot(query embedding, pixel embeddings)
```

This follows Mask2Former (Cheng et al., CVPR 2022): backbone -> multi-scale pixel decoder -> masked-attention decoder. I wrote it in plain PyTorch, with no Detectron2 and no CUDA extension. The deformable attention is implemented with `grid_sample` so the inference files only need standard packages.

### 4.1 What I re-engineered and why

| Change | Where in code | Why (source -> DSLR) |
|---|---|---|
| **Compact backbone and widths**: ConvNeXt-Nano, 192-d hidden, FFN 384, 3 encoder layers | `config.yml: model`, `model.py` | The standard Swin/R50 Mask2Former is 44 M+ parameters. I need to be under 23.57 M, and a smaller model also gets the E_i bonus. |
| **Encoder-based query selection** instead of learned query embeddings: an auxiliary class head scores every pixel-decoder token and the top-300 tokens become the initial queries (content and position) | `PCBMask2Former.init_queries`, `query_mode: select` | A DSLR board has 100-400 parts, mostly tiny passives. Learned queries start in the same place for every image. Image-dependent queries start on actual components, which mainly helps small, dense R/C. The auxiliary head gets its own matching loss (`criterion.py`, first entry of `outputs`). |
| **Boundary-weighted mask loss**: per-pixel BCE weight 1 + 4 on a 3x3 morphological gradient of each matched GT mask | `criterion.py: boundary_map`, `SetCriterion(boundary=4.0)` | Neighbouring passives touch. Without it, masks of adjacent R/C merge or get blobby edges, which costs IoU >= 0.5 matches. |
| **Class-imbalance strategy**: repeat-factor tile sampling (LVIS-style, t = 0.1) plus inverse-sqrt class weights (clipped to [0.25, 4]) in the classification loss | `dataset.py: repeat_factors`, `train.py: class_weights` | R + C are ~75 % of source instances, and many classes have fewer than 100 instances. |
| **Domain-gap augmentation**: scale jitter 0.6-1.8, 90° rotations/flips, strong HSV/contrast jitter, channel shuffle, grayscale, blur, noise, JPEG re-compression, and with p = 0.3 a synthetic "off-board" background band | `dataset.py` | DSLR photos have different white balance, scale and JPEG artefacts, and show the board on a dark table. Source tiles never contain off-board background, and that background must stay class 0. |
| **Source-only thresholds** for both tasks, chosen on the 0.00-1.00 grid (step 0.05) to maximise semantic macro-F1 / instance F1 on source validation | `evaluate.py`, `metrics.py` | The task forbids threshold tuning on DSLR. |

Losses (all decoder layers plus the query-selection head get deep supervision): Hungarian matching on 2·CE + 5·BCE + 5·Dice, no-object weight 0.1.

### 4.1.1 Matching, small-object and boundary handling (Q2)

| Part | What the code does (`src/instance/criterion.py`, `src/common/dataset.py`, `prepare_tiles.py`, `inference_instance.py`) |
|---|---|
| Set matching | Per image, `scipy.optimize.linear_sum_assignment` on cost = 2·(-p_class) + 5·BCE + 5·Dice between each of the 300 query masks and each GT mask, computed on 2x average-pooled masks to save memory. Unmatched queries are trained towards "no object" (weight 0.1). The same matching is applied to every decoder layer and to the top-k encoder proposals (query-selection head). |
| Soft, area-preserving targets | GT masks are brought to the stride-4 mask resolution with **area averaging** (`adaptive_avg_pool2d`), not nearest-neighbour. A 0402 resistor that covers less than one stride-4 cell still gives a fractional target instead of disappearing. |
| Boundary weighting | BCE weight 1 + 4·(3x3 morphological gradient of the soft GT), so pixels on the outline of each part count 5x. This targets the merges between touching passives. |
| Keeping small parts in the data | Source boards are tiled at full Graph-W resolution / half Graph-F resolution so that 0402/0603 parts stay >= 8-10 px; a tile instance needs only >= 6 px to be kept; up to 280 instances per crop are supervised; scale jitter 0.6-1.8 covers the DSLR part sizes at 0.75 inference scale. |
| Enough queries | 300 queries, initialised from the 300 highest-scoring encoder tokens, so dense boards are less likely to be query-limited. |
| Inference post-processing | Mask score = class prob × mean mask prob inside the mask (penalises vague masks); small masks truncated by an inner tile border are dropped (the overlapping tile sees them whole); same-class mask NMS (intersection over smaller mask > 0.5); non-overlapping painting by score, dropping masks that lose more than half their area. |

The effect of these choices is measured in Sections 6.2-6.3: recall by object size (small < 32², medium < 96², large), boundary F1 of matched masks, and false positives split into background / wrong class / localisation.

### 4.2 Controlled ablation (three trials, same data, same recipe, same seed 42)

| Trial | Query init | Boundary loss | Class balance |
|---|---|---|---|
| `m2f_vanilla` | learned (original Mask2Former) | no | no |
| `m2f_qsel` | encoder top-k selection | no | no |
| `m2f_pcb` | encoder top-k selection | yes | yes |

24k iterations at batch 8 are about 141 passes over the 1,357 training tiles (the loss plots are per iteration; one "epoch" is about 170 iterations). `vanilla -> qsel` isolates the query mechanism. `qsel -> pcb` isolates the boundary + imbalance changes. Each trial has at most 24k iterations (batch 8, 768 x 768 crops, AdamW, lr 2e-4, backbone x 0.1, cosine with 500 warm-up). The scheduler also has a wall-clock budget because the GPU is shared, and the number of iterations each trial reached is reported in the table. The final model is picked by `scripts/select_final.py` as the trial with the highest **source-validation** C1 + C2.

### 4.3 Inference on DSLR (frozen)

`inference_semantic.py` / `inference_instance.py`:

1. The image is resized by 0.75 (so DSLR parts have about the same pixel size as Graph-F at 0.5) and cut into 1024 x 1024 tiles with 25 % overlap. Both values are fixed in `config.yml` and stored in the checkpoint; they were not tuned on DSLR.
2. **Semantic**: per tile, p(c | x) = Σ_q softmax(class_q)[c] · sigmoid(mask_q)(x) (Mask2Former semantic inference). Overlapping tiles are averaged, then argmax. Pixels below the source threshold become 0.
3. **Instance**: query score = class probability × mean mask probability inside the mask. Small masks cut off by an inner tile border are dropped, because the neighbouring tile sees them whole. The remaining masks go through same-class mask NMS (intersection over the smaller mask > 0.5), then are painted highest score first without overlap; a mask that loses more than half its area is dropped. Instances below the source threshold are removed and the rest are pasted back at full resolution with unique integer IDs.

---

## 5. Baseline and teacher

### 5.1 Assignment I baseline (ported)

`src/baseline/a1_baseline.py` takes my best Assignment I segmentation model, YOLO11n-seg `best_segment.ckpt` (2.86 M parameters), and evaluates it with **exactly the same tiles, metrics and threshold selection** as the new model on source validation. It is then run on the same DSLR boards with the same 0.75 scale and tiling. It gives both a semantic map (instances painted by score) and instances.

### 5.2 Self-built teacher (diagnostic only, never used for training or selection)

The official grading reference is the Instructor's frozen YOLO26-L + SAM teacher. To be able to look at my errors at all, I built my own version of the described pipeline (`teacher_version = teacher-repro-1.0`) and ran it **only on the 12 public diagnostic boards**:

* **T1** YOLO26-L-seg (COCO weights) fine-tuned on the Assignment I 25-class source tiles for 3 h (`src/teacher/train_teacher.py`; source-val mask AP50 0.863, mAP50:95 0.602), tiled detection at 0.75 scale, class-wise box NMS 0.5. Boxes are clipped to the image.
* **T2** each kept box is a prompt for frozen SAM 2.1-B (1024 px windows). SAM gives the geometry; the class comes only from YOLO. A box that gets no SAM mask is written as ignore.
* **T3** QC: drop masks with less than 50 % of their area on the provided whole-board mask, same-class mask-NMS at IoU 0.6, paint without overlap by score. Detections with confidence in [0.25, 0.5) are written as **ignore 255** instead of being forced into a class.
* **T4** per board: `<board>_ref_inst.png`, `<board>_ref_ignore.png`, `<board>_ref.json` (class_id, instance_id, bbox, score, RLE mask).

These pseudo-labels are **not ground truth**, and they are **not** the Instructor's reference. Numbers against them are labelled "pseudo-reference (ps), self-built teacher, diagnostic". They were computed after training was finished and were not used for any decision.

---

## 6. Results


### 6.1 Parameter audit (inference parameters, everything needed at test time)

| Model | Total params | Trainable (during training) | Inference params | ≤ P_max? | E_i |
|---|---:|---:|---:|---|---:|
| YOLO26-M-seg (fused), P_max | 23,569,148 | - | - | - | - |
| YOLO26-L-seg (fused), teacher, offline only | 27,965,436 | - | not used | - | - |
| **This model, query selection (`m2f_qsel`, `m2f_pcb`)** | **19,296,964** | 19,296,964 | **19,296,964** | yes | 1.10 |
| This model, learned queries (`m2f_vanilla`) | 19,295,210 | 19,295,210 | 19,295,210 | yes | 1.10 |
| A-I YOLO11n-seg | 2,863,483 | 2,863,483 | 2,863,483 | yes | 1.10 |

My count covers the backbone, pixel decoder, transformer decoder and all heads, including the auxiliary query-selection head. Nothing else (no SAM, no ensemble, no teacher) runs at inference. `scripts/benchmark.py` counts the YOLO26-M-seg ceiling itself from the fused official checkpoint. √(P_max / P_i) = 1.105, so E_i is clipped to 1.10.

### 6.2 Source-domain validation (Graph-W + Graph-F val, human labels)

265 validation tiles, 10,120 instances. Thresholds are the source-validation optimum of each model. ms/tile and memory are for one 1024 x 1024 tile, batch 1, bf16, on the RTX PRO 6000 (`runs/benchmark.json`).

| Model | Iters (train h) | Val loss | Sem F1 (macro) | mIoU | **C1** | Inst F1 | AP50 | mAP50:95 | Matched Dice | **C2** | τ_sem | τ_inst | ms / tile | Peak mem (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-I YOLO11n-seg (2.86 M) | (A-I) | - | 0.727 | 0.589 | 0.692 | **0.852** | 0.767 | **0.582** | **0.907** | **0.831** | 0.45 | 0.35 | **6.3** | **180** |
| m2f_vanilla | 24k (4.99) | 1.748 | 0.727 | 0.590 | 0.693 | 0.740 | 0.684 | 0.478 | 0.864 | 0.726 | 0.60 | 0.20 | 22.7 | 890 |
| m2f_qsel | 24k (4.32) | 1.411 | 0.737 | 0.603 | 0.704 | 0.808 | 0.743 | 0.527 | 0.869 | 0.792 | 0.60 | 0.75 | 19.8 | 891 |
| **m2f_pcb (final)** | 24k (5.02) | 1.417 | **0.769** | **0.644** | **0.738** | 0.834 | **0.782** | 0.568 | 0.880 | 0.821 | 0.45 | 0.50 | 19.9 | 892 |

C1 = 0.75·F1_sem + 0.25·mIoU and C2 = 0.75·F1_inst + 0.25·AP50, as in the assignment, but computed against **human source labels**. The final model was picked on C1 + C2 (`select_final.py`). Its semantic checkpoint is from iteration 22k and its instance checkpoint from 24k, both chosen on source validation. Val loss is the full Hungarian set loss (CE + BCE + Dice) of the last decoder layer.

**What each change does (instance level, at each model's own τ):**

| Model | TP / FP / FN | Inst F1 R / C (small passives) | Inst F1, 8 rarest classes* | Inst F1 J / JP |
|---|---|---|---:|---|
| A-I YOLO11n-seg | 8302 / **1063** / 1818 | **0.871 / 0.904** | 0.814 | 0.472 / 0.207 |
| m2f_vanilla | 7221 / 2172 / 2899 | 0.747 / 0.772 | 0.751 | 0.539 / 0.240 |
| m2f_qsel | 7774 / 1344 / 2346 | 0.818 / 0.836 | 0.753 | 0.575 / 0.262 |
| m2f_pcb | **8170** / 1301 / 1950 | 0.856 / 0.864 | **0.848** | 0.570 / 0.265 |

\* classes with fewer than 60 validation instances: M, CRA, SW, T, F, V, LED, QA.

Per-class results of the final model on source validation (`results/plots/source_val_per_class_final.png`, `runs/m2f_pcb/semantic_source_val.json`):

| Class | Val instances | Sem F1 | Sem IoU | Inst F1 | Inst AP50 |
|---|---:|---:|---:|---:|---:|
| R | 3606 | 0.822 | 0.697 | 0.856 | 0.835 |
| C | 4002 | 0.806 | 0.675 | 0.864 | 0.828 |
| U | 292 | 0.774 | 0.632 | 0.773 | 0.763 |
| Q | 266 | 0.478 | 0.314 | 0.753 | 0.734 |
| J | 318 | 0.765 | 0.620 | 0.570 | 0.461 |
| L | 194 | 0.724 | 0.568 | 0.789 | 0.768 |
| RA | 183 | 0.893 | 0.806 | 0.933 | 0.905 |
| D | 213 | 0.616 | 0.445 | 0.697 | 0.645 |
| RN | 65 | 0.864 | 0.761 | 0.935 | 0.919 |
| TP | 84 | 0.527 | 0.358 | 0.827 | 0.925 |
| IC | 209 | 0.646 | 0.477 | 0.796 | 0.721 |
| P | 64 | 0.655 | 0.487 | 0.732 | 0.887 |
| CR | 75 | 0.861 | 0.756 | 0.909 | 0.924 |
| M | 4 | 0.940 | 0.886 | 1.000 | 1.000 |
| BTN | 92 | 0.921 | 0.853 | 0.893 | 0.854 |
| FB | 75 | 0.699 | 0.537 | 0.763 | 0.756 |
| CRA | 17 | 0.908 | 0.831 | 0.971 | 1.000 |
| SW | 57 | 0.908 | 0.832 | 0.776 | 0.755 |
| T | 16 | 0.797 | 0.663 | 0.774 | 0.747 |
| F | 12 | 0.709 | 0.549 | 0.636 | 0.627 |
| V | 35 | 0.863 | 0.758 | 0.921 | 0.982 |
| LED | 58 | 0.793 | 0.657 | 0.702 | 0.572 |
| QA | 18 | 0.952 | 0.909 | 1.000 | 1.000 |
| JP | 165 | 0.545 | 0.375 | 0.265 | 0.160 |

S has no validation instances, so it is not included in the macro averages.

### 6.3 Board-disjoint source evaluation (val-clean and test-clean, human labels, never used for decisions)

The validation split of Section 6.2 comes from Assignment I and shares physical boards with the training split (other sides or crops of the same board). To see how the models do on boards they have never seen, `scripts/eval_source_heldout.py` builds two board-disjoint subsets with human labels:

* **val-clean**: validation images whose board has no image in train (5 images, 57 tiles, 963 instances);
* **test-clean**: official GraphPCB test images whose board is in neither train nor val (33 images, 330 tiles, 4,441 instances).

The image lists are stored in `results/source_heldout_eval.json`. Every model uses its frozen source-validation thresholds. These subsets were evaluated after selection and were **not** used for any choice.

| Model | Set | F1_sem | mIoU | **C1** | Inst F1 | P / R | AP50 | mAP50:95 | Matched Dice | Boundary F1 (2 px) | **C2** |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| A-I YOLO11n-seg | val-clean | 0.469 | 0.375 | 0.445 | **0.752** | 0.819 / 0.695 | 0.470 | 0.311 | **0.896** | **0.793** | 0.681 |
| m2f_vanilla | val-clean | 0.468 | 0.381 | 0.446 | 0.642 | 0.664 / 0.621 | 0.378 | 0.253 | 0.846 | 0.667 | 0.576 |
| m2f_qsel | val-clean | 0.507 | 0.417 | 0.485 | 0.737 | 0.800 / 0.683 | **0.554** | **0.368** | 0.843 | 0.666 | 0.691 |
| **m2f_pcb (final)** | val-clean | **0.555** | **0.455** | **0.530** | 0.749 | 0.796 / 0.708 | 0.536 | 0.319 | 0.843 | 0.659 | **0.696** |
| A-I YOLO11n-seg | test-clean | 0.158 | 0.104 | 0.145 | 0.379 | 0.285 / 0.565 | 0.148 | 0.097 | **0.920** | **0.868** | 0.321 |
| m2f_vanilla | test-clean | 0.251 | 0.170 | 0.230 | 0.276 | 0.182 / 0.563 | 0.152 | 0.084 | 0.886 | 0.758 | 0.245 |
| m2f_qsel | test-clean | **0.252** | **0.172** | **0.232** | 0.394 | 0.310 / 0.540 | 0.167 | 0.095 | 0.890 | 0.796 | 0.337 |
| **m2f_pcb (final)** | test-clean | 0.240 | 0.165 | 0.222 | **0.407** | **0.318 / 0.567** | **0.168** | **0.100** | 0.902 | 0.811 | **0.347** |

Instance recall by object size (small < 32², medium < 96², large) and false-positive types on test-clean:

| Model | Recall small / medium / large | FP on background | FP wrong class |
|---|---|---:|---:|
| A-I YOLO11n-seg | 0.740 / 0.499 / 0.281 | 5,708 | 574 |
| m2f_vanilla | 0.663 / 0.572 / 0.324 | 10,287 | 722 |
| m2f_qsel | 0.704 / 0.494 / 0.249 | 4,901 | 339 |
| m2f_pcb (final) | 0.737 / 0.505 / 0.289 | 4,839 | 489 |

What this shows:

* **The Section 6.2 numbers are optimistic.** From the shared-board validation set to unseen boards, C1 of the final model drops 0.738 -> 0.530 (val-clean) -> 0.222 (test-clean), and C2 drops 0.821 -> 0.696 -> 0.347. The models partly memorise board-specific layouts. This is the same kind of gap as the source -> DSLR gap in Section 6.4, so it is the main weakness of all four models, not of one design.
* **The order of the models mostly holds.** On test-clean the final model has the best instance F1, AP50, mAP and C2, and the fewest background false positives. Query selection is again the main step (C2 0.245 -> 0.337), and boundary loss + class balance add a little (0.337 -> 0.347). On the semantic side the three Mask2Former trials are within 0.01 C1 of each other and `m2f_qsel` is slightly ahead (0.232 vs 0.222). All three are clearly ahead of the A-I model (0.145).
* **False positives are mostly background.** On unseen boards about 90 % of the final model's false positives are components predicted on unlabelled board area. Precision is 0.32 while recall stays at 0.57. Some of these are probably real but unannotated parts, so precision is likely underestimated.
* **Large objects are the hardest** (recall 0.29 vs 0.74 for small parts). A large connector or chip that crosses tile borders, with board-specific appearance, is easy to miss or split.
* **The thresholds do not transfer perfectly.** On test-clean the C2-optimal instance threshold would be 0.80 instead of the frozen 0.50 (C2 0.378 vs 0.347). I report this but did not change the threshold: choosing it on test data would be test-set tuning.
* **The A-I model's masks are still the sharpest** (matched Dice 0.920, boundary F1 0.868). Its full-resolution prototype masks are an advantage on boundaries, as in Section 6.2.

**Flip test-time augmentation (tried, not adopted).** Before running it I fixed a rule: use horizontal-flip TTA (semantic probabilities averaged, instance sets merged by same-class mask NMS) in the final inference only if it raises test-clean C1 + C2 by at least 0.01. It gave C1 0.224 and C2 0.340 (sum 0.564 vs 0.569 without TTA). It doubles inference time and does not help, so the inference files do not use it. The result is stored under `tta_ablation` in `results/source_heldout_eval.json`.

The final model's rows come from a GPU re-run (`scripts/job_heldout.slurm`, bf16), because the first CPU run was interrupted. The other rows are from the CPU run. On val-clean the two runs of the final model differ by at most 0.004 in C1 / C2.

### 6.4 DSLR public subset vs. self-built teacher (pseudo-reference, diagnostic only)

12 boards (pcb1, 15, ..., 155, `rec1`), 2,885 teacher instances, each model at its **source-validation** thresholds (`results/pseudo_reference/*.json`, `results/plots/*pseudo_ref*.png`).

| Model | F1^ps_sem | mIoU^ps | C1^ps | Inst F1^ps | P^ps / R^ps | AP^ps_50 | mAP^ps_50:95 | Matched Dice^ps | C2^ps |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| A-I YOLO11n-seg | 0.129 | 0.081 | 0.117 | 0.262 | 0.416 / 0.191 | 0.084 | 0.044 | **0.870** | 0.218 |
| m2f_vanilla | 0.138 | 0.088 | 0.126 | 0.240 | 0.197 / 0.306 | 0.069 | 0.034 | 0.816 | 0.197 |
| m2f_qsel | 0.167 | 0.106 | 0.152 | **0.294** | 0.338 / 0.260 | **0.103** | **0.052** | 0.809 | **0.246** |
| **m2f_pcb (final)** | **0.170** | **0.107** | **0.154** | 0.278 | 0.272 / 0.284 | 0.091 | 0.045 | 0.819 | 0.231 |

These measure **agreement with my own YOLO26-L + SAM pseudo-labels on 12 boards**, including the teacher's mistakes. They are not accuracy on human-verified DSLR masks, and they are not the Instructor's blinded score. `m2f_qsel` agrees slightly better than the final model on the instance side, but I did **not** switch: choosing the final model on these numbers would be target-domain model selection, which the zero-shot track forbids. The final model is still the one picked on source validation.

### 6.5 DSLR proxy checks with the official human annotations (allowed auxiliary checks)

The DSLR dataset has no component masks, but it has two human annotations that the assignment allows as "evaluation/proxy checks": the whole-board mask and the IC boxes. I used them only after every model, threshold and selection was frozen (`scripts/dslr_proxy_checks.py`, `results/dslr_proxy_checks.json`). 12 public boards, 161 IC boxes, each model at its source-validation threshold.

| Model | Component pixels off the board | Instances with centroid off the board | IC boxes found, semantic (>= 50 % of box predicted U/IC) | IC boxes found, instance (U/IC mask IoU >= 0.5 with box) |
|---|---:|---:|---:|---:|
| A-I YOLO11n-seg | 77.9 % | 34 / 1612 | 73.3 % | 73.3 % |
| m2f_vanilla | 14.5 % | 19 / 5583 | 80.8 % | 73.3 % |
| m2f_qsel | 9.1 % | 2 / 2803 | 66.5 % | 57.1 % |
| **m2f_pcb (final)** | **7.5 %** | **1 / 3844** | **84.5 %** | **83.2 %** |
| self-built teacher (reliability check) | 0.2 % | 0 / 2885 | 67.7 % | 67.7 % |

* **Off-board false positives.** The ported A-I model paints large masks on the table and background: 78 % of its predicted component area is outside the board. My final model cuts this to 7.5 %, and almost all of that is the few large J regions on the ruler/table edge discussed in Section 7.1. All three Mask2Former trials are far below the A-I model (7.5-14.5 %). They share the synthetic off-board background augmentation, which is a likely reason, but I did not run an ablation without it, so this is not proven. The model never sees a board mask.
* **ICs against human labels.** The final model recovers 84 % of the human-annotated ICs as U/IC, and 83 % as a single instance with IoU >= 0.5 against the box. This is the only human-labelled DSLR evidence available. The final model (chosen on source validation only) is also the best of the four here. The order of the other two differs from source validation (qsel is weakest on ICs), so source validation is only a partial guide to DSLR behaviour for single classes.
* **Teacher reliability check.** My own YOLO26-L + SAM teacher finds only 68 % of the human IC boxes (it is conservative: low-confidence detections become ignore 255, and it uses the board mask, so it is almost never off-board). So the pseudo-reference in Section 6.4 misses about a third of the large chips, and part of the student's "false positives" there are real ICs. This is why I treat F1^ps as a relative diagnostic only.

### 6.6 Figures

* `results/plots/source_losses.png`: training loss (total, CE, BCE, Dice) and validation loss per trial.
* `results/plots/source_val_metrics_vs_iter.png`: C1/C2 on source validation during training.
* `results/plots/semantic_PRF_threshold_source_val.png`, `instance_PRF_threshold_source_val.png`: P/R/F1 vs threshold 0-1 on source labels, with the chosen τ.
* `results/plots/source_val_per_class_final.png`, `source_val_per_class_a1_baseline.png`: class-wise counts, P, R, F1, AP.
* `results/plots/ablation_summary.png`: C1, C2, parameters and ms/tile per trial.
* `results/plots/source_target_qualitative.png`: the same frozen model on two source-validation tiles (with human labels) and two DSLR boards.
* `results/plots/gradcam_summary.png`: distribution of CAM mass inside the explained instance masks (Q2) and per-class CAM concentration (Q1).
* `results/pseudo_reference/<board>_teacher_vs_student.png`: per board, RGB, self-built teacher mask (grey = ignore), student semantic map and student instances. No Instructor teacher masks were released, so this is the comparison with my own teacher.
* `results/plots/*_pseudo_ref.png`, `pseudo_reference_diagnostic.png`: the same curves on the public subset against the self-built teacher (diagnostic).
* `results/semantic/`, `results/instance/`: per board `_rgb`, `_overlay` (transparent), `_black_masks` (pure black canvas + legend), `_gradcam`; instance JSON with per-class counts and mean/min/max confidence.

---

## 7. Grad-CAM

Both inference files contain Grad-CAM (Selvaraju et al., ICCV 2017): gradients are averaged over space to give channel weights α_k, and CAM = ReLU(Σ_k α_k A_k). This is a **gradient map of a segmentation score on a spatial feature map**. It is not the attention matrix of the transformer decoder.

| | Q1 semantic | Q2 instance |
|---|---|---|
| Hooked layer | `backbone.stages_2` (ConvNeXt stage 3, stride 16) | `pixel_decoder.out` (stride-4 fused pixel features, input of the mask head) |
| Target | class c (default R, C, U, J) | one predicted instance (query q, class c) |
| Score | mean of p(c \| x) over the pixels predicted as c in that tile | class_logit[q, c] + mean of mask_logit[q] over the instance's own mask (pre-softmax / pre-sigmoid, as in Seg-Grad-CAM) |
| Output | `<board>_gradcam.png` (board-level, tiles averaged) | `<board>_gradcam.png` (5 instances outlined) + `<board>_gradcam_instances.png` (crop + CAM per instance); the mass of the CAM inside the mask is stored in `_instances.json` |

**Why the instance score uses logits.** My first version used softmax probability × sigmoid mask probability. For confident, large instances the mask logits are above ~17, where float32 sigmoid is exactly 1.0. The gradient is then exactly 0 and the CAM is empty: on pcb1 the U, Q and L instances gave blank maps. With raw logits (Vinogradova et al., *Towards Interpretable Semantic Segmentation via Gradient-weighted Class Activation Mapping*, AAAI 2020) the target never saturates. The class-logit term reaches `pixel_decoder.out` only through the mask path: the queries read the stride-8/16/32 encoder features, not the stride-4 map. So at this layer the CAM explains **which pixels the mask of query q depends on**.

### 7.1 Observations and failure cases

Over the 60 explained instances (5 per board, 12 boards) the mean share of CAM mass inside the instance's own mask is **0.63**. 59 of 60 maps are non-empty; the one empty map (pcb99, instance 1, U) is zero after the ReLU, and I report it as it is.

1. **Correct instances: the evidence sits on the part itself.** Small passives light up on their body and the metal end caps (pcb85: C id 6, R id 8). The resistor network (pcb85, RN id 3) lights up on its row of pad pairs, which is what separates RN from four single resistors. This matches the boundary-weighted training target.
2. **Semantic CAM concentrates on the predicted class region.** Averaged over the 12 boards, the mean CAM inside the region predicted as the target class is 8.1x the board mean for R, 4.6x for C, 6.2x for U and 6.6x for J (`results/plots/gradcam_summary.png`). For R and C the maps follow the rows of passives, i.e. `backbone.stages_2` responds to the regular two-pad pattern of 0402/0603 parts.
3. **Failure 1: off-board false positives (class J).** On pcb1 and pcb85 the grey ruler/table edge at the left of the photo, outside the board, is predicted as connector J (`results/plots/source_target_qualitative.png`, `pcb1_rec1_gradcam.png`, J panel). Source tiles never show anything outside a PCB except my synthetic dark band, so my reading is that a long, light, regular structure looks most like a header or slot to the model. The J CAM inside these regions is weak and spread out compared with real connectors (PCI/DIMM slots, back-panel ports), so the prediction comes from low-level texture rather than a part-like pattern. The teacher drops these regions with the whole-board mask (Section 5.2, T3); the student has no such mask, so they count as false positives against the pseudo-reference.
4. **Failure 2: a metal RF shield read as a connector (pcb85).** The large shiny shield can (top right of the board) is predicted as one big J region. In the source data, large metallic rectangles are almost always USB/RJ45/SMA connectors (see the Graph-W row in the qualitative figure), and nothing like a shield can is labelled. The CAM inside this region is low and fairly flat, which again points to a texture/shape prior rather than a specific feature. My YOLO26-L + SAM teacher makes the same call (orange J region in `results/pseudo_reference/pcb85_rec1_teacher_vs_student.png`), so this is a shared source-domain bias rather than a student-only error, and it does not show up as disagreement with the pseudo-reference.
5. **Failure 3: a mounting hole called a test point (pcb85, id 2, TP, score 0.97).** The part is a plated screw hole (silkscreen `H7`). The CAM is a tight ring on the plating, which is exactly the round, shiny pad that TP has in the source data. No mounting-hole class exists in the 25-class taxonomy; the right output would have been background, but the model is very confident.
6. **Failure 4: JP is the weakest class even on source data** (inst F1 0.27). Jumpers look like small two-pin headers (J) or like 0-ohm resistors (R), and Graph-W annotates many of them as boxes, so the classifier has little consistent evidence for this class.

---

## 8. Discussion

**Ablation (source validation, same data, recipe, seed and 24k iterations).**
* *Query selection* is the biggest single gain for instances: C2 0.726 -> 0.792. Image-dependent queries start on real components, so R/C instance F1 rises from 0.75/0.77 to 0.82/0.84 and false positives drop from 2,172 to 1,344. Semantic quality barely moves (C1 0.693 -> 0.704), because the per-pixel class map is formed by all queries anyway. In my benchmark it was also slightly faster (19.8 vs 22.7 ms/tile) at the same size.
* *Boundary loss + class balance* help both tasks: C1 0.704 -> 0.738 (mIoU 0.603 -> 0.644), C2 0.792 -> 0.821. Missed instances drop (FN 2,346 -> 1,950), and the eight rarest classes gain the most (mean instance F1 0.753 -> 0.848). Matched Dice rises 0.869 -> 0.880, so boundaries do get tighter, but less than recall improves.
* *Cost*: all three are ~19.3 M parameters, ~20 ms per 1024 tile and ~0.9 GB peak memory at batch 1.

**Against the Assignment I model.** The new model is clearly better for semantic segmentation (C1 0.738 vs 0.692) and for rare classes, AP50 and J/JP. The 2.9 M YOLO11n-seg is still a little better on instance F1 (0.852 vs 0.834), has fewer false positives (1,063 vs 1,301), gives tighter masks (Dice 0.907 vs 0.880), and is 3x faster. Its 1024-px prototype masks with `retina_masks` are sharper than my stride-4 mask embeddings, and its one-stage head is good at the many small R/C. My model wins where a global, query-based view helps: large and rare parts and per-pixel class decisions.

**Source -> target gap.** On DSLR, agreement with the self-built teacher is low for every model (instance F1^ps 0.24-0.29), compared with 0.74-0.85 on source validation. The causes I can see in the outputs:
* **Scale and resolution.** Full motherboards with hundreds of 0402 parts. At 0.75 scale many passives are only a few pixels wide; the teacher at the same scale has the same problem, so both miss and disagree on the smallest parts.
* **Off-board content.** Tables, rulers and shadows never appear in source tiles. The teacher removes them with the provided whole-board mask; the student cannot use that mask (it is a DSLR annotation), so these become false positives (Section 7.1).
* **Taxonomy mismatch.** Mounting holes, shield cans, heatsinks, CPU sockets and DIMM/PCI slots are not in the 25 classes or are rare in source data, so both models force them into J, TP or U.
* **Unseen boards, not only a new camera.** The same models also lose most of their accuracy on board-disjoint source images with human labels (test-clean C2 0.35, Section 6.3). Part of the DSLR gap is therefore plain generalisation to new board designs, which a camera-specific fix would not solve.
* **The reference is itself a model.** Its own source mask AP50 is 0.863, and on DSLR it agrees with the student only where both happen to be right or make the same mistake. Low F1^ps does not mean the student is wrong in every disagreement.

On DSLR the final model is better than the A-I model on both pseudo-reference indices (C1^ps 0.154 vs 0.117, C2^ps 0.231 vs 0.218). The A-I model is more precise (P^ps 0.42) but finds far fewer components (R^ps 0.19).

**Limitations.** One seed per trial; Graph-W masks are SAM-refined boxes; no human DSLR component labels exist, so the DSLR numbers are only a relative diagnostic.

---

## 9. Reproduction

### 9.1 Full pipeline on BITS Sharanga

```bash
# code in ~/a2/code, data as in Section 3, pretrained weights in weights/:
#   yolo26l-seg.pt, yolo26m-seg.pt, sam2.1_b.pt (Ultralytics release assets)
cd ~/a2/code && sbatch scripts/job_main.slurm
```

`pipeline.sh` runs: SAM refinement + tiling, a 100-iteration smoke test, `m2f_pcb` and `m2f_vanilla` in parallel, `m2f_qsel` in parallel with the teacher, the A-I baseline, and finally `stage_finalize.sh`. Finalize does model selection, checkpoint export, benchmark, DSLR inference for the final model and all trials, pseudo-reference scoring and plots. A training stage that crashes is resumed from its last checkpoint up to two times. Partition `gpu_rtx_pro_6000_6_csis_hyd`, QoS `gpu_csis_course` (≤ 4 CPU, ≤ 50 % of one GPU).

### 9.2 Single steps

```bash
python src/common/refine_graphw_sam.py --sam weights/sam2.1_b.pt
python src/common/prepare_tiles.py --workers 4
python src/instance/train.py --trial m2f_pcb --hours 9.5       # or --iters N
python src/teacher/train_teacher.py --hours 3 && python src/teacher/pseudo_label.py
python src/baseline/a1_baseline.py
python scripts/export_checkpoint.py --run m2f_pcb --task semantic --out checkpoints/best_semantic.ckpt
python scripts/benchmark.py && python scripts/make_plots.py
for t in m2f_vanilla m2f_qsel m2f_pcb; do                      # pseudo-reference scoring (diagnostic), per model at its source threshold
  python src/instance/score_pseudo.py --name $t --pred-sem runs/$t/dslr_sem --pred-inst runs/$t/dslr_inst \n    --tau-sem <semantic tau> --tau-inst <instance tau> --out runs/pseudo/$t.json
done
python src/semantic/eval_semantic.py --run m2f_pcb              # per-class semantic metrics on source validation
python scripts/eval_source_heldout.py                           # board-disjoint source evaluation (Section 6.3)
python scripts/eval_source_heldout.py --models m2f_pcb --sets test_clean --tta   # flip-TTA check (not adopted)
python scripts/dslr_proxy_checks.py                             # board-mask / IC-box proxy checks (Section 6.5)
python scripts/make_qualitative.py && python scripts/make_gradcam_plot.py && python scripts/make_teacher_compare.py
python scripts/make_stats.py                                    # semantic_stats.json, instance_stats.json
bash scripts/make_submission.sh                                 # CSF425_2026_13_Assignment-II.zip next to the repo
```

`stage_finalize.sh` runs the scoring loop with the exact thresholds read from `runs/<trial>/best_*_eval.json`.

### 9.3 Standalone inference

```bash
bash run_semantic.sh                                        # samples/ (or data/pcb_dslr) -> results/semantic/
bash run_semantic.sh --gradcam --cam-class R,C
bash run_semantic.sh /path/to/pcb_dslr checkpoints/best_semantic.ckpt out_sem --boards pcb1_rec1 --gradcam
bash run_instance.sh --gradcam                              # -> results/instance/
bash run_instance.sh /path/to/pcb_dslr checkpoints/best_instance.ckpt out_inst --boards pcb1_rec1,pcb15_rec1 --gradcam
```

The launchers take `[input] [checkpoint] [output dir]` followed by any extra flags. `--cpu` forces CPU. Each run writes `run_manifest.json` with the board IDs, image sizes, checkpoint MD5, threshold, command line, package versions and timestamps.

Seed 42 everywhere (`config.yml`).

---

## 10. Caveats

* The DSLR component scores in this README (Section 6.4) are **pseudo-reference agreement** with a self-built teacher on 12 public boards. There are no human-verified DSLR component masks, so I make no human-GT accuracy claim for DSLR components. The only human DSLR labels used are the board masks and IC boxes, in the proxy checks of Section 6.5, which measure off-board predictions and IC recall, not full 25-class accuracy.
* The teacher can be wrong (for example on text, pads and unusual parts); a high F1^ps then partly means copying those mistakes.
* Graph-W masks are SAM-refined boxes, not hand-drawn masks. Rejected SAM masks fall back to the box.
* Single seed per trial because of the GPU budget.
* Run history: the main job (`logs/main.449103.log`) trained everything on the GPU. Its teacher pseudo-labelling step crashed after 7 boards because a box that got no SAM mask was not handled. After the fix (box clipping + ignore for missing masks) the teacher references for all 12 boards were rebuilt with the same frozen teacher weights on CPU (`logs/teacher_pseudo_cpu.log`). After the Grad-CAM target fix (Section 7), the deliverable instance outputs in `results/instance/` were regenerated with the same `best_instance.ckpt` in fp32 on CPU (`logs/instance_regen.log`). The pseudo-reference scores use the GPU (bf16) DSLR predictions from the main job. fp32 and bf16 give almost the same instances (pcb1: 549 vs 548).

---

## 11. Citations and third-party material

1. C. Pramerdorfer, M. Kampel. *A Dataset for Computer-Vision-Based PCB Analysis*. MVA 2015, 378-381. DOI 10.1109/MVA.2015.7153209.
2. PCB DSLR dataset, Zenodo v1 (2020), DOI 10.5281/zenodo.3886553, https://zenodo.org/records/3886553 (CC BY 4.0 per the record metadata). API: https://github.com/cpra/mva15 (zlib license).
3. B. Cheng et al. *Masked-Attention Mask Transformer for Universal Image Segmentation*. CVPR 2022. https://github.com/facebookresearch/Mask2Former. Architecture re-implemented in PyTorch; no code copied verbatim.
4. X. Zhu et al. *Deformable DETR*. ICLR 2021 (multi-scale deformable attention in the pixel decoder).
5. F. Li et al. *Mask DINO*. CVPR 2023 (idea of initialising queries from top-k encoder tokens).
6. Z. Liu et al. *A ConvNet for the 2020s* (ConvNeXt). CVPR 2022. Weights `convnext_nano.in12k_ft_in1k` from timm (Apache-2.0), https://github.com/huggingface/pytorch-image-models.
7. A. Gupta et al. *LVIS*. CVPR 2019 (repeat-factor sampling).
8. R. Selvaraju et al. *Grad-CAM*. ICCV 2017. K. Vinogradova et al. *Towards Interpretable Semantic Segmentation via Gradient-weighted Class Activation Mapping*. AAAI 2020 (Seg-Grad-CAM).
9. Ultralytics YOLO26 (AGPL-3.0), `yolo26l-seg.pt`, `yolo26m-seg.pt`, https://docs.ultralytics.com/tasks/segment/.
10. A. Kirillov et al. *Segment Anything*. ICCV 2023; N. Ravi et al. *SAM 2*. 2024. `sam2.1_b.pt` through Ultralytics.
11. Source data from Assignment I: GraphPCB (Graph-W, Graph-F), WACV 2019 PCB dataset (Kuo et al.), FPIC (Jessurun et al., ACM JETC 2023), FPIC palette from PCBSegClassNet (Makwana et al., ESWA 2023). See `../Assignment1/README.md`.
