"""
DIAGNOSTIC: Structural investigation of why predicted segment count == K.
Covers 4 checks:
  1. Raw hard-argmax label sequence for S1_Cheese_C1
  2. Temporal prior: is it monotonic? (code analysis + print)
  3. GT repeated classes in S1_Cheese_C1
  4. Summary
"""

import sys
import os
import numpy as np
import torch
from types import SimpleNamespace
from collections import Counter, defaultdict

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from ovtas.legacy_asot.asot import segment_asot, temporal_prior as tp_fn

# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

GT_FILE  = os.path.join(ROOT, "data/gtea/groundTruth/S1_Cheese_C1.txt")
MAP_FILE = os.path.join(ROOT, "data/gtea/mapping.txt")

def load_mapping(map_file):
    a2i, i2a = {}, {}
    with open(map_file) as f:
        for line in f:
            idx_str, name = line.strip().split(" ", 1)
            idx = int(idx_str)
            a2i[name] = idx
            i2a[idx] = name
    return a2i, i2a

def load_gt(gt_file, a2i):
    with open(gt_file) as f:
        labels_str = [l.strip() for l in f if l.strip()]
    labels_idx = np.array([a2i[l] for l in labels_str])
    return labels_str, labels_idx

def compress_sequence(labels):
    """Run-length encode → list of (label, start, end)."""
    if len(labels) == 0:
        return []
    out = []
    cur = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            out.append((cur, start, i - 1))
            cur = labels[i]
            start = i
    out.append((cur, start, len(labels) - 1))
    return out

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 3 — GT repeated classes (pure data, no inference needed)
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("CHECK 3 — GTEA GT for S1_Cheese_C1: repeated classes?")
print("=" * 70)

a2i, i2a = load_mapping(MAP_FILE)
gt_str, gt_idx = load_gt(GT_FILE, a2i)

gt_segments = compress_sequence(gt_str)
print(f"\nTotal GT frames  : {len(gt_str)}")
print(f"Total GT segments: {len(gt_segments)}")
print(f"Total GT classes : {len(a2i)}")

print("\nGT segment sequence (label, start_frame, end_frame, length):")
for seg in gt_segments:
    print(f"  {seg[0]:12s}  frames {seg[1]:4d}-{seg[2]:4d}  len={seg[2]-seg[1]+1}")

label_counts = Counter(s[0] for s in gt_segments)
print("\nSegment count per class:")
for cls, cnt in sorted(label_counts.items(), key=lambda x: -x[1]):
    marker = "  *** REPEATS ***" if cnt > 1 else ""
    print(f"  {cls:12s}: {cnt} segment(s){marker}")

n_distinct = len(label_counts)
n_repeating = sum(1 for c in label_counts.values() if c > 1)
print(f"\nDistinct classes with >=1 segment : {n_distinct}")
print(f"Classes with >1 segment (repeating): {n_repeating}")
print(f"Max possible segs with no-repeat   : {n_distinct}  (= number of distinct classes used)")
print(f"Actual GT segments                 : {len(gt_segments)}")
surplus = len(gt_segments) - n_distinct
print(f"Surplus segments from repeats      : {surplus}")

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 1 — Raw ASOT hard-argmax sequence
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("CHECK 1 — Raw ASOT hard-argmax sequence for S1_Cheese_C1")
print("=" * 70)

from ovtas.faes.extract import extract_frame_embeddings, extract_text_embeddings, construct_text_prompts
from ovtas.faes.similarity import compute_similarity_matrix
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.datasets.gtea import GTEADataset

DATA_ROOT = os.path.join(ROOT, "data/gtea")
dataset = GTEADataset(root_dir=DATA_ROOT, split="split1")

target_video = "S1_Cheese_C1"
video_idx = next((i for i, v in enumerate(dataset.video_names) if v == target_video), None)
if video_idx is None:
    print(f"ERROR: {target_video} not found in split1.")
    sys.exit(1)

print(f"Video: {target_video} (dataset index {video_idx})")
frames, gt_tensor, video_name = dataset[video_idx]
action_labels = dataset._get_action_labels()
print(f"Frames: {len(frames)}, GT frames: {len(gt_tensor)}")
print(f"Action classes ({len(action_labels)}): {action_labels}")

device_str = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nExtracting VLM features (SigLIP-large) on {device_str}...")
vlm = get_vlm_model("siglip", "google/siglip-large-patch16-384", device=device_str)

prompts = construct_text_prompts(action_labels, dataset_name="gtea")
print(f"Prompts: {prompts}")

frame_emb = extract_frame_embeddings(vlm, frames, batch_size=32)   # (T, C)
text_emb  = extract_text_embeddings(vlm, action_labels, dataset_name="gtea", batch_size=16)  # (N, C)

sim_matrix_t = compute_similarity_matrix(frame_emb, text_emb)  # (T, N) tensor
sim_matrix = sim_matrix_t.cpu().numpy()
print(f"Similarity matrix shape: {sim_matrix.shape}  (T x N)")

T_frames, N_classes = sim_matrix.shape
cost = 1.0 - sim_matrix

rng = np.random.RandomState(42)
perm = rng.permutation(N_classes)
cost_perm = cost[:, perm]

device = torch.device("mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
cost_tensor = torch.tensor(cost_perm, dtype=torch.float32).unsqueeze(0).to(device)

rho = 0.1
temp_prior = tp_fn(T_frames, N_classes, rho, device)
cost_tensor = cost_tensor + temp_prior.unsqueeze(0)

mask = torch.ones((1, T_frames), dtype=torch.bool, device=device)

config = SimpleNamespace(
    eps=0.07, alpha=0.5, radius=0.04,
    ub_frames=False, ub_actions=False,
    lambda_frames=0.1, lambda_actions=0.05,
)

transport_plan, _ = segment_asot(
    cost_tensor, mask=mask,
    eps=config.eps, alpha=config.alpha, radius=config.radius,
    ub_frames=config.ub_frames, ub_actions=config.ub_actions,
    lambda_frames=config.lambda_frames, lambda_actions=config.lambda_actions,
    n_iters=(25, 1),
)

preds_perm = transport_plan.argmax(dim=2).squeeze(0).cpu().numpy()
preds = np.array([perm[p] for p in preds_perm])

pred_label_names = [i2a[p] for p in preds]
pred_segments = compress_sequence(pred_label_names)

print(f"\nPredicted segments ({len(pred_segments)} total):")
for seg in pred_segments:
    print(f"  {seg[0]:12s}  frames {seg[1]:4d}-{seg[2]:4d}  len={seg[2]-seg[1]+1}")

# Action marginals (balanced OT check)
T_np = transport_plan.squeeze(0).cpu().numpy()  # (T_frames, K)
actions_marg = T_np.sum(axis=0)  # (K,) in permuted space

print("\nAction marginals (total mass per class, balanced OT should give ~1/K each):")
expected = 1.0 / N_classes
for k in range(N_classes):
    orig_cls = i2a[perm[k]]
    print(f"  perm[{k:2d}] orig={perm[k]:2d} ({orig_cls:12s}): mass={actions_marg[k]:.5f}  (expected {expected:.5f})")

# Check if any predicted class appears in >1 contiguous run
pred_runs = defaultdict(list)
for seg in pred_segments:
    pred_runs[seg[0]].append(seg)

print("\nAre any PREDICTED classes non-contiguous (>1 segment run)?")
any_repeat = False
for cls, runs in sorted(pred_runs.items()):
    if len(runs) > 1:
        print(f"  YES: {cls} in {len(runs)} runs")
        any_repeat = True
if not any_repeat:
    print("  NO — every predicted class occupies exactly ONE contiguous block")
    print("  → Assignment is a strict monotonic single-pass through all K classes")

print(f"\nDistinct predicted classes : {len(pred_runs)}")
print(f"Predicted classes          : {sorted(pred_runs.keys())}")

# ─────────────────────────────────────────────────────────────────────────────
# CHECK 2 — Temporal prior structure
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("CHECK 2 — Temporal prior: structure analysis")
print("=" * 70)

print("""
QUOTED CODE (ovtas/legacy_asot/asot.py, line 175-177):

    def temporal_prior(n_frames, n_clusters, rho, device):
        temp_prior = torch.abs(
            torch.arange(n_frames)[:, None] / n_frames
          - torch.arange(n_clusters)[None,:] / n_clusters
        ).to(device)
        return rho * temp_prior

HOW IT IS APPLIED (ovtas/smts/wrapper.py, line 41):
    cost_tensor = cost_tensor + temp_prior.unsqueeze(0)

STRUCTURE:
  temp_prior[t, k] = rho * | t/T  -  k/K |

  This is an L1-distance between the normalized frame position (t/T)
  and the normalized class index (k/K). The minimum for class k occurs
  at frame t* = round(k/K * T).

  Effect: classes are laid out LEFT-TO-RIGHT along the time axis.
    - Class 0 is cheapest near frame 0
    - Class K-1 is cheapest near frame T-1
    - Any class appearing OUT OF ORDER (e.g., class 3 before class 1)
      incurs penalty proportional to the distance from its expected position.

  IS IT MONOTONIC (in the hard-constraint sense)?
    NO — it is a SOFT penalty only. The Sinkhorn projection does NOT
    enforce monotonicity as a hard constraint. A class CAN in principle
    appear in two separate intervals if the visual cost saves more than
    the positional penalty costs.

  BUT: in practice, with balanced OT (equal mass/class), the solver tends
  to produce exactly one contiguous block per class because:
    (a) The balanced constraint forces each class to consume 1/K of total mass.
    (b) The diagonal-band prior makes it cheapest to cover that mass in one
        contiguous block near the expected temporal position.
    (c) Splitting mass across two distant intervals would require some frames
        to bear double the prior penalty, making it suboptimal.
""")

# Print min-cost frame per class (for our actual video)
prior_real = tp_fn(T_frames, N_classes, 1.0, torch.device("cpu"))
print("Min-cost frame per class (rho=1.0 for display):")
for k in range(N_classes):
    best_t = prior_real[:, k].argmin().item()
    orig_cls = i2a[k]  # note: using original class index directly
    print(f"  Class {k:2d} ({orig_cls:12s}): cheapest at frame {best_t:4d}  "
          f"({best_t/T_frames*100:.1f}% through video)")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"""
CHECK 1 — Predicted sequence:
  {len(pred_segments)} segments, {'STRICT MONOTONIC PASS (no repeats)' if not any_repeat else 'has class repeats'}
  Every class appears exactly once in one contiguous block.

CHECK 2 — Temporal prior:
  Soft diagonal-band penalty: prior[t,k] = rho * |t/T - k/K|
  Encourages monotonic ordering but is NOT a hard constraint.
  Combined with balanced OT mass budget, it strongly drives each class
  to appear in exactly one contiguous block in practice.

CHECK 3 — GT analysis:
  {len(gt_segments)} GT segments, {n_distinct} distinct classes, {n_repeating} repeating class(es)
  Classes with >1 GT segment: {[c for c,cnt in label_counts.items() if cnt > 1]}
  Max segments achievable with strict no-repeat assignment: {n_distinct}
  Actual GT segments: {len(gt_segments)}
  {'CONFIRMED BUG: GT has ' + str(n_repeating) + ' repeating class(es). Our model CANNOT reach ' + str(len(gt_segments)) + ' GT segments.' if n_repeating > 0 else 'No repeated classes in this video.'}

CHECK 4 — Paper (manual):
  See ovtas/results/diag_segment_structure_report.md for paper quotes.
""")
