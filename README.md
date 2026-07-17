# Open-Vocabulary Zero-Shot Training-Free Temporal Action Segmentation (OVTAS)

This repository contains the implementation of the OVTAS pipeline, which leverages Vision-Language Models (VLMs) and Optimal Transport to perform training-free, zero-shot action segmentation. It builds upon the Action Segmentation Optimal Transport (ASOT) codebase by replacing learned cluster embeddings with frozen VLM features and decoding them through an Optimal Transport layer.

## Pipeline Overview
The pipeline consists of two stages:
1. **Frame-Action Embedding Similarity (FAES)**: Matches video frames to candidate action labels using zero-shot VLM embeddings to produce a similarity matrix.
2. **Similarity-Matrix Temporal Segmentation (SMTS)**: Converts the similarity matrix into costs and applies balanced optimal transport (with a temporal prior) to yield temporally consistent segments.

## Setup
Install the dependencies using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

## Datasets
### GTEA
The GTEA (Georgia Tech Egocentric Activities) dataset contains egocentric video segments of subjects performing various daily activities.
1. Download the raw videos and annotations from the official source or via established benchmarks (like the MS-TCN GTEA splits).
2. Ensure you have the `groundTruth` text files containing the frame-wise annotations.
3. The dataset should be structured under a `data/gtea/` folder. The dataloader expects to align frame extraction FPS and stride to the original ground-truth annotation granularity.

## Running the Pipeline

### 1. Extract Embeddings
First, extract and cache the text and frame embeddings using the Vision-Language Model:
```bash
PYTHONPATH=. python ovtas/scripts/extract_embeddings.py --config ovtas/configs/gtea_siglip.yaml
```

### 2. Run Segmentation
Run the full FAES + SMTS pipeline to generate the segmentation predictions:
```bash
PYTHONPATH=. python ovtas/scripts/run_pipeline.py --config ovtas/configs/gtea_siglip.yaml
```

### 3. Evaluate and Compare Baselines
Evaluate the generated predictions and compare them against the training-free baselines:
```bash
PYTHONPATH=. python ovtas/scripts/evaluate.py --config ovtas/configs/gtea_siglip.yaml
```
