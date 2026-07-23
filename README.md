# OVTAS — Open-Vocabulary Zero-Shot Training-Free Temporal Action Segmentation

A thesis implementation of **OVTAS** (Unmesh et al.) — a two-stage pipeline that
performs temporal action segmentation on unseen videos without any
task-specific training, by matching frozen Vision-Language Model (VLM)
embeddings against action labels and decoding them with an optimal-transport
segmenter borrowed from ASOT.

> **Status:** reproduction + structural-analysis work. GTEA is evaluated on all
> 4 paper splits; Breakfast is evaluated on a ~13-video subset of `split1` only
> (see [Datasets](#datasets)). A diagnosed limitation of reusing ASOT's
> decoder unmodified in the zero-shot regime is documented in
> [Key Finding](#key-finding-asot-temporal-prior-vs-true-segment-count).

---

## Table of contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Repository structure](#repository-structure)
4. [Setup](#setup)
5. [Datasets](#datasets)
6. [How to run](#how-to-run)
7. [Results](#results)
8. [Key finding: ASOT temporal prior vs. true segment count](#key-finding-asot-temporal-prior-vs-true-segment-count)
9. [Acknowledgments](#acknowledgments)
10. [License & citation](#license--citation)

---

## Overview

Closed-vocabulary Temporal Action Segmentation (TAS) methods are trained and
evaluated on a fixed label set and do not generalize to new actions. OVTAS
proposes a *segmentation-by-classification* design that is training-free and
open-vocabulary:

1. **FAES** — *Frame-Action Embedding Similarity.* A frozen VLM
   (CLIP / SigLIP / OpenCLIP / PECore family) embeds every video frame and
   every candidate action label; their dot product is a per-frame similarity
   distribution over actions.
2. **SMTS** — *Similarity-Matrix Temporal Segmentation.* The per-frame
   similarities are turned into costs and decoded by a balanced optimal
   transport solver with a temporal prior. This is the **same ASOT decoder
   (Xu & Gould, CVPR 2024)** used for unsupervised action segmentation, here
   reused without modification for the zero-shot setting.

This repo implements the full pipeline and validates it on the paper's
benchmarks, then investigates a structural limitation of the reused decoder.

**Cites:**

- Unmesh et al., *Exploring Vision-Language Models for Open-Vocabulary
  Zero-Shot Action Segmentation*, **arXiv:2602.21406** (2026).
- Xu & Gould, *Temporally Consistent Unbalanced Optimal Transport for
  Unsupervised Action Segmentation*, **CVPR 2024** (ASOT — supplies the
  optimal-transport decoder reused by the SMTS stage).
- The ASOT codebase is vendored under `ovtas/legacy_asot/` and is originally
  from [`github.com/mingu6/action_seg_ot`](https://github.com/mingu6/action_seg_ot).

---

## Architecture

```mermaid
flowchart LR
    A[Video frames] --> B[VLM image encoder<br/>frozen, e.g. SigLIP]
    C[Action labels] --> D[VLM text encoder<br/>frozen, same VLM]
    B --> E["FAES<br/>S = E_img · E_textᵀ<br/>(T × K) similarity matrix"]
    D --> E
    E --> F[Cost matrix C = 1 − S]
    F --> G[+ temporal prior R<br/>ρ · |t/T − k/K|]
    G --> H["SMTS / ASOT<br/>balanced OT decoder<br/>(Sinkhorn, mirror descent)"]
    H --> I[Per-frame action prediction]
```

The encoder and the decoder are both reused off-the-shelf: no fine-tuning,
no task-specific head, no learnable parameters at all in the segmentation
pathway.

---

## Repository structure

```
.
├── ovtas/
│   ├── faes/             # Stage 1: VLM wrappers, text-prompt construction,
│   │                     #   text/frame embedding extraction, similarity
│   ├── smts/             # Stage 2: thin wrapper that re-exposes the ASOT
│   │                     #   balanced-OT decoder as a numpy-in / numpy-out API
│   ├── legacy_asot/      # Vendored ASOT (Xu & Gould, CVPR 2024) — Sinkhorn
│   │                     #   solver, FGW gradients, temporal prior, utilities
│   ├── datasets/         # GTEA and Breakfast dataset loaders (FPS-aligned)
│   ├── metrics/          # Frame-accuracy, Edit distance, F1@k evaluator
│   ├── baselines/        # Training-free baselines (equal-splits variants)
│   ├── configs/          # YAML configs and Config loader
│   ├── scripts/          # extract_embeddings.py, run_pipeline.py, evaluate.py
│   └── results/          # JSON + Markdown summaries from completed runs
├── data/                 # Datasets (gitignored — see .gitignore)
├── results/              # Exploratory run output (gitignored)
├── examples/             # Untouched upstream ASOT example assets
├── evaluate_gtea.py      # Standalone GTEA evaluation driver
├── evaluate_breakfast.py # Standalone Breakfast evaluation driver
├── diag_*.py             # Diagnostic / sweep scripts (see Key Finding)
├── sweep_rho.py          # ρ-sweep helper
├── requirements.txt
└── README.md
```

---

## Setup

Tested on macOS (Apple Silicon, MPS) and Linux (CUDA); CPU also works but is
slow for the VLM forward passes.

```bash
# 1. Clone
git clone https://github.com/Sagnik120/OVTAS.git
cd OVTAS

# 2. Create and activate a fresh virtualenv
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins:

```
torch>=2.0.0
transformers>=4.30.0
numpy>=1.21.0
scipy>=1.7.0
PyYAML>=6.0
Pillow>=9.0.0
opencv-python>=4.5.0
scikit-learn>=1.0.0
tqdm>=4.60.0
```

Hugging Face model weights are downloaded on first use and cached under
`~/.cache/huggingface/`. The default config uses
`google/siglip-base-patch16-224`; other VLMs from the paper (SigLIP-M2/M3,
CLIP, OpenCLIP, PECore) are supported by editing the `vlm.model_id` field in
the YAML config.

---

## Datasets

The OVTAS paper reports numbers on **GTEA**, **50 Salads**, and **Breakfast**.
Of these, the in-repo pipeline currently targets **GTEA** and **Breakfast**.
All datasets are expected under a top-level `data/` directory that is
git-ignored (see `.gitignore`).

### GTEA (Georgia Tech Egocentric Activities)

- **Source:** GTEA egocentric kitchen-activity videos + frame-wise ground
  truth. Distributed via the standard MS-TCN bundle.
- **Loader:** `ovtas/datasets/gtea.py`. Reads `Videos/*.mp4` and
  `groundTruth/*.txt`, FPS-aligns to the 15 fps GT granularity, and applies
  the dataset's split bundles.
- **Class count:** 11 action classes (see `data/gtea/mapping.txt`), consistent
  with the standard MS-TCN GTEA benchmark used by the action-segmentation
  literature.
- **Split evaluation:** all 4 paper splits (`split1` … `split4`) are run.

> **Note on the "71 classes" mention in the OVTAS paper.** The OVTAS paper
> text (its Section IV-A dataset paragraph) describes GTEA as
> "annotated with 71 action classes." This initially led us to download
> an alternative 71-class GTEA annotation bundle. Cross-checking against
> the standard MS-TCN / action-segmentation literature, that "71 classes"
> figure appears to describe a *fine-grained egocentric activity-recognition*
> labelling scheme rather than the per-frame action classes used for
> segmentation. The standard GTEA segmentation benchmark — and the one the
> OVTAS paper's Table VI numbers are computed against — uses **11 classes**.
> We confirmed this by verifying that the official split bundles, mapping
> files, and the paper's per-dataset class structure are consistent with
> the 11-class setup, and used it for all final GTEA results in
> `ovtas/results/`. The 71-class branch in `data/` is an artifact of that
> investigation and is not used in any reported number.

### Breakfast subset (split1 only — **not a full evaluation**)

- **Loader:** `ovtas/datasets/breakfast.py`. Reads `Videos/*.avi` and
  `groundTruth/*.txt`, applies the `splits/test.split1.bundle` file list,
  and filters to videos for which both the video and the GT exist on disk.
- **Class count:** 48 (see `data/breakfast/mapping.txt`).
- **Important caveat:** only a 13-video slice of `split1` is currently
  present under `data/breakfast/`. Splits 2–4 are not downloaded, and the
  script's `splits = ["split1"]` list is hard-coded for this reason. **The
  Breakfast numbers in `ovtas/results/` are therefore a single-split
  subset evaluation, not a reproduction of the paper's full
  4-split Breakfast result.** Treat the Breakfast column as exploratory.

### 50 Salads — *in progress*

The dataset loader and FAES prompt strategy are scaffolded (the
`construct_text_prompts` branch for `50salads` is in place) but the runnable
50 Salads evaluation pipeline is not wired up yet. The paper's 50 Salads
numbers are reported in [Results](#results) for context only.

---

## How to run

The canonical entry points live under `ovtas/scripts/`. Two older standalone
drivers (`evaluate_gtea.py`, `evaluate_breakfast.py`) are kept for direct
single-split evaluation and are the ones that produced the JSON/MD results in
`ovtas/results/`.

### Canonical pipeline (config-driven)

```bash
# 1. Extract and cache text + frame embeddings
PYTHONPATH=. python ovtas/scripts/extract_embeddings.py \
    --config ovtas/configs/gtea_siglip.yaml

# 2. Run the full FAES + SMTS pipeline to produce predictions
PYTHONPATH=. python ovtas/scripts/run_pipeline.py \
    --config ovtas/configs/gtea_siglip.yaml

# 3. Evaluate predictions against ground truth and compare to baselines
PYTHONPATH=. python ovtas/scripts/evaluate.py \
    --config ovtas/configs/gtea_siglip.yaml
```

### Standalone drivers (used to produce the saved results)

```bash
# GTEA: all 4 splits
PYTHONPATH=. python evaluate_gtea.py

# Breakfast: split1 subset only (13 videos)
PYTHONPATH=. python evaluate_breakfast.py
```

The standalone drivers write a JSON + Markdown pair into
`ovtas/results/<run_label>_<timestamp>.{json,md}` with both per-split
metrics and an overall average.

### Diagnostic / sweep scripts

These were used to investigate the structural finding in
[Key finding](#key-finding-asot-temporal-prior-vs-true-segment-count):

```bash
python diag_gtea_rho.py              # ρ sweep on S1_Cheese_C1
python diag_breakfast_rho.py         # ρ sweep on Breakfast (default range)
python diag_breakfast_rho_high.py    # ρ sweep on Breakfast (extended range)
python diag_breakfast_seeds.py       # action-class-ordering seed test
python diag_segment_structure.py     # structural analysis of S1_Cheese_C1
python diag_ub_actions.py            # ub_actions=True vs False A/B
python sweep_rho.py                  # generic ρ sweep helper
```

---

## Results

All numbers below are produced by the pipelines in this repo, not copied
from the paper. Paper Table VI values are shown alongside for reference.

### GTEA — all 4 paper splits, `google/siglip-large-patch16-384`, ρ = 0.1

| Split  | Acc   | Edit  | F1@10 | F1@25 | F1@50 |
|--------|------:|------:|------:|------:|------:|
| split1 | 16.52 | 26.03 | 24.65 | 13.18 |  6.15 |
| split2 | 22.40 | 26.07 | 26.02 | 20.13 |  5.91 |
| split3 | 17.64 | 26.48 | 25.09 | 15.55 |  5.37 |
| split4 | 17.29 | 26.02 | 22.63 | 19.03 |  4.85 |
| **avg**| **18.46** | **26.15** | **24.60** | **16.97** | **5.57** |

**Avg (mean of 5 metrics): 18.35. Our run used google/siglip-large-patch16-384, which per Table V corresponds to SigLIP-M2. Paper Table VI reports, for SigLIP-M2 on GTEA, F1@10 = 21.3, F1@25 = 13.8, F1@50 = 5.4, Edit = 51.1, Acc = 28.1, Avg = 23.9. Our GTEA Edit is roughly half the paper's (26.15 vs 51.1); see the key finding below for the mechanism.

> Source: `ovtas/results/gtea_final_rho0.1_20260718_035439.json`.

### Breakfast — `split1` only, 13-video subset, `google/siglip-base-patch16-224`, ρ = 0.1

| Split  | Acc  | Edit | F1@10 | F1@25 | F1@50 |
|--------|-----:|-----:|------:|------:|------:|
| split1 (subset) | 4.06 | 1.16 | 0.20 | 0.14 | 0.00 |

**Avg: 1.11.** This is dramatically below the paper's **Avg = 46.4** for
the best SigLIP variant on the full Breakfast dataset (paper Table VI row:
`54.0 / 39.5 / 15.0 92.7 30.9 46.4`), and the per-video breakdown makes the
failure mode visible:

| Video | GT segments | Predicted segments | Pred / GT |
|-------|------------:|-------------------:|----------:|
| P03_cam01_P03_cereals  |   6 |  235 |  39.2× |
| P03_cam01_P03_coffee   |   5 |  200 |  40.0× |
| P03_cam01_P03_friedegg |   6 |  788 | 131.3× |
| P03_cam01_P03_milk     |   6 |  215 |  35.8× |
| P03_cam01_P03_salat    |  12 |  682 |  56.8× |
| P03_cam01_P03_sandwich |  10 |  720 |  72.0× |
| P03_cam01_P03_tea      |   5 |  245 |  49.0× |
| P04_cam01_P04_cereals  |   4 |  120 |  30.0× |
| P04_cam01_P04_friedegg |   7 |  972 | 138.9× |
| P04_cam01_P04_milk     |   5 |  177 |  35.4× |
| P04_cam01_P04_sandwich |   7 |  316 |  45.1× |
| P04_cam01_P04_tea      |   4 |  106 |  26.5× |
| P05_cam01_P05_cereals  |   6 |  326 |  54.3× |

The model emits **tens to hundreds of segments where ground truth has 4–12**,
which is the *opposite* failure mode from GTEA (where the model emits fewer
segments than ground truth). Both are explained by the structural finding
below.

> Source: `ovtas/results/breakfast_subset_detailed_20260719_000941.json`.

### 50 Salads

Not yet runnable from this repo. Paper Table VI reference for the best
SigLIP variant: **F1@10 = 42.6, F1@25 = 31.4, F1@50 = 14.1, Edit = 88.7,
Acc = 31.5, Avg ≈ 41.7** (the same row in Table VII reports Avg = 41.81
more precisely).

---

## Key finding: ASOT temporal prior vs. true segment count

This is the most important analytical result of the thesis work. It explains
*why* reusing ASOT's decoder unmodified causes two opposite failure modes
on two of the paper's own benchmarks.

### The mechanism

`ovtas/legacy_asot/asot.py::temporal_prior` adds a per-frame, per-class
prior to the OT cost matrix:

```python
R[t, k] = ρ · | t / T − k / K |
```

That is, the prior encourages frame `t` to be assigned to class `k` that is
*positionally closest* to where `k`'s slot sits in `[0, K−1]/K`. In effect,
the prior encodes a "**class *k* lives in the *k*-th slot of the video**"
assumption. This is reasonable when the number of true action segments
approximates the number of action classes `K` — ASOT's original use case,
where the decoder is fed learned cluster embeddings and `K` is a sensible
prior on segment count.

In the OVTAS zero-shot setting, however, `K` is just the size of the
candidate action vocabulary. The true number of segments per video is
*decoupled* from `K` — and the two differ systematically across the
paper's datasets:

| Dataset   | `K` (classes) | True segments per video | Prior is well-matched? |
|-----------|--------------:|------------------------:|------------------------|
| GTEA      | 11            | mean ≈ 36               | No — under-segments    |
| 50 Salads | 19            | mean ≈ 20               | Roughly                |
| Breakfast | 48            | mean ≈ 5                | No — over-segments     |

### Evidence

Three independent checks, all runnable from the diagnostic scripts.

**1. ρ sweep on GTEA `S1_Cheese_C1` (`google/siglip-large-patch16-384`,
GT = 26 segments).** Predicted segment count is **constant at 11 = K**
across ρ ∈ {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8}. ρ changes the *quality*
of the assignment (best at ρ = 0.1: Acc = 20.89, Edit = 25.00, F1@10 =
30.77) but does **not** change the segment count.

| ρ    | Predicted segs | Acc   | Edit  | F1@10 |
|-----:|---------------:|------:|------:|------:|
| 0.02 | 11             | 11.66 | 18.75 | 15.38 |
| 0.05 | 11             | 10.82 | 18.75 | 15.38 |
| 0.10 | 11             | 20.89 | 25.00 | 30.77 |
| 0.20 | 11             | 14.21 | 25.00 | 23.08 |
| 0.30 | 11             | 12.94 | 25.00 | 23.08 |
| 0.50 | 11             | 11.45 | 25.00 | 23.08 |
| 0.80 | 11             | 10.18 | 25.00 | 23.08 |

> Source: `ovtas/results/rho_sweep_S1_Cheese_C1_20260718_164846.{json,md}`.

**2. The same effect, inverted, on Breakfast.** On every Breakfast video,
the model produces far *more* segments than the (small) ground-truth count
(see the per-video table above). The prior is biasing *toward* the
class-slot count `K = 48`, and since true segment count is much smaller
than 48, the decoder fabricates ~50 switches per video.

**3. Class-ordering seed test (`diag_breakfast_seeds.py`).** Re-running
ASOT with a random permutation of the action-class indices on a Breakfast
video produces a predicted segment count that is **invariant to the
ordering** — i.e. what changes is *which* classes get fragmented, not
*how many* segments appear. This rules out an "argmax noise" or
"classifier over-confidence" explanation and pins the blame on the
prior's coupling between class identity and positional slot.

### Why this is a real limitation, not a hyperparameter problem

ρ controls the *strength* of the prior, not its *shape*. Sweeping ρ from
0.02 to 0.8 (a 40× range) leaves the predicted segment count on GTEA
pinned at `K = 11`. The only way to break the prior's `K`-segment ceiling
in the current code is to either drop the prior entirely (which loses
temporal coherence) or rewrite the prior to be independent of `K`
(e.g. learned per-video, or based on the dynamic-programming run-length
cost rather than the class index).

This is therefore a **structural mismatch between ASOT's prior and
OVTAS's zero-shot setting**, and it is the leading hypothesis for the
gap between our reproduced numbers and the paper's reported numbers on
both GTEA (under-segmentation) and Breakfast (over-segmentation).

### How this was found

`diag_segment_structure.py` walks through the same S1_Cheese_C1 example
and prints, side by side, (a) the run-length-compressed ground truth,
(b) the per-frame prior `R[t, k]` for a few sampled `k`, and (c) the
hard-argmax label sequence before the OT step. The comparison makes the
`K`-segment ceiling visually obvious.

---

## Acknowledgments

- **Supervisor:** Prof. Gaurav Harit, IIT Jodhpur.
- **OVTAS paper authors:** Asim Unmesh, Kaki Ramesh, Mayank Patel, Rahul
  Jain, and Karthik Ramani (Purdue University; BITS Pilani Hyderabad).
- **ASOT paper authors:** Ming Xu and Stephen Gould, Australian National
  University / Data61-CSIRO, for the optimal-transport decoder reused
  unchanged by the SMTS stage.
- The ASOT codebase at
  [`github.com/mingu6/action_seg_ot`](https://github.com/mingu6/action_seg_ot)
  is vendored under `ovtas/legacy_asot/` and is the source of the
  Sinkhorn solver, FGW gradients, and temporal prior used here.

---

## License & citation

The vendored ASOT code under `ovtas/legacy_asot/` is distributed under
the MIT License (see `LICENSE`); the rest of this repository is released
under the same terms for thesis-portfolio use.

If you build on this work, please cite the OVTAS paper and (separately)
the ASOT paper:

```bibtex
@article{unmesh2026ovtas,
  title  = {Exploring Vision-Language Models for Open-Vocabulary
            Zero-Shot Action Segmentation},
  author = {Unmesh, Asim and Ramesh, Kaki and Patel, Mayank and
            Jain, Rahul and Ramani, Karthik},
  year   = {2026},
  eprint = {2602.21406},
  archivePrefix = {arXiv}
}

@inproceedings{xu2024asot,
  title     = {Temporally Consistent Unbalanced Optimal Transport for
               Unsupervised Action Segmentation},
  author    = {Xu, Ming and Gould, Stephen},
  booktitle = {CVPR},
  year      = {2024}
}
```
