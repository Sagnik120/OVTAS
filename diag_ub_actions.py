"""
Diagnostic: ub_actions=False vs ub_actions=True on S1_Cheese_C1.
Re-extracts features once, runs ASOT twice, reports segment count + repeat behavior.
DO NOT modify main pipeline config.
"""
import sys, os, numpy as np, torch
from types import SimpleNamespace
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from ovtas.legacy_asot.asot import segment_asot, temporal_prior as tp_fn
from ovtas.faes.extract import extract_frame_embeddings, extract_text_embeddings, construct_text_prompts
from ovtas.faes.similarity import compute_similarity_matrix
from ovtas.faes.vlm_models import get_vlm_model
from ovtas.datasets.gtea import GTEADataset

# ── shared params ─────────────────────────────────────────────────────────────
EPS    = 0.07
ALPHA  = 0.50
RADIUS = 0.04
RHO    = 0.1
LF     = 0.11   # lambda_frames
LA     = 0.01   # lambda_actions

MAP_FILE = os.path.join(ROOT, "data/gtea/mapping.txt")
a2i, i2a = {}, {}
with open(MAP_FILE) as f:
    for line in f:
        idx_str, name = line.strip().split(" ", 1)
        i2a[int(idx_str)] = name

def compress(labels):
    if not labels: return []
    out, cur, s = [], labels[0], 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            out.append((cur, s, i-1)); cur = labels[i]; s = i
    out.append((cur, s, len(labels)-1))
    return out

def analyze(transport_plan, perm, i2a, label=""):
    preds_perm = transport_plan.argmax(dim=2).squeeze(0).cpu().numpy()
    preds      = np.array([perm[p] for p in preds_perm])
    names      = [i2a[p] for p in preds]
    segs       = compress(names)

    runs = defaultdict(list)
    for seg in segs: runs[seg[0]].append(seg)
    repeating = {cls: r for cls, r in runs.items() if len(r) > 1}

    print(f"\n{'='*60}")
    print(f"CONFIG: {label}")
    print(f"{'='*60}")
    print(f"  Predicted segments : {len(segs)}")
    print(f"  Distinct classes   : {len(runs)}")
    print(f"  Classes with repeats (>1 block): {len(repeating)}")
    if repeating:
        for cls, r in sorted(repeating.items(), key=lambda x: -len(x[1])):
            print(f"    '{cls}': {len(r)} blocks — "
                  + ", ".join(f"[{s},{e}]" for _,s,e in r))
    else:
        print("    None — strict monotonic single-pass")

    print(f"\n  Full segment sequence:")
    for name, s, e in segs:
        print(f"    {name:12s}  [{s:4d}-{e:4d}]  len={e-s+1}")

    # action marginals
    T_np = transport_plan.squeeze(0).cpu().numpy()
    marg = T_np.sum(axis=0)
    print(f"\n  Action marginals (min/max): {marg.min():.4f} / {marg.max():.4f}  "
          f"(balanced=equal → {T_np.shape[0]/T_np.shape[1]:.1f} each)")

# ── load video & extract features (once) ─────────────────────────────────────
DATA_ROOT = os.path.join(ROOT, "data/gtea")
dataset   = GTEADataset(root_dir=DATA_ROOT, split="split1")
idx       = next(i for i, v in enumerate(dataset.video_names) if v == "S1_Cheese_C1")
frames, gt_tensor, _ = dataset[idx]
action_labels = dataset._get_action_labels()

device_str = ("mps" if torch.backends.mps.is_available() else
              "cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device_str}")
print(f"Extracting features for S1_Cheese_C1 ({len(frames)} frames)...")

vlm      = get_vlm_model("siglip", "google/siglip-large-patch16-384", device=device_str)
prompts  = construct_text_prompts(action_labels, dataset_name="gtea")
frame_emb = extract_frame_embeddings(vlm, frames, batch_size=32)
text_emb  = extract_text_embeddings(vlm, action_labels, dataset_name="gtea", batch_size=16)
sim_matrix = compute_similarity_matrix(frame_emb, text_emb).cpu().numpy()

T_frames, N_classes = sim_matrix.shape
cost = 1.0 - sim_matrix

# fixed permutation (same seed as main pipeline)
rng  = np.random.RandomState(42)
perm = rng.permutation(N_classes)
cost_perm = cost[:, perm]

device       = torch.device(device_str)
cost_tensor  = torch.tensor(cost_perm, dtype=torch.float32).unsqueeze(0).to(device)
temp_prior   = tp_fn(T_frames, N_classes, RHO, device)
cost_tensor  = cost_tensor + temp_prior.unsqueeze(0)
mask         = torch.ones((1, T_frames), dtype=torch.bool, device=device)

print(f"\nFeature extraction done. Similarity matrix: {sim_matrix.shape}")
print(f"Fixed params: eps={EPS}, alpha={ALPHA}, radius={RADIUS}, rho={RHO}, "
      f"lambda_frames={LF}, lambda_actions={LA}, ub_frames=False\n")

# ── Run 1: ub_actions=False (current / OVTAS paper config) ───────────────────
tp_false, _ = segment_asot(
    cost_tensor.clone(), mask=mask,
    eps=EPS, alpha=ALPHA, radius=RADIUS,
    ub_frames=False, ub_actions=False,
    lambda_frames=LF, lambda_actions=LA,
    n_iters=(25, 1),
)
analyze(tp_false, perm, i2a, label="ub_actions=False  [OVTAS paper / current]")

# ── Run 2: ub_actions=True (ASOT default) ────────────────────────────────────
tp_true, _ = segment_asot(
    cost_tensor.clone(), mask=mask,
    eps=EPS, alpha=ALPHA, radius=RADIUS,
    ub_frames=False, ub_actions=True,
    lambda_frames=LF, lambda_actions=LA,
    n_iters=(25, 1),
)
analyze(tp_true, perm, i2a, label="ub_actions=True   [ASOT default / unbalanced actions]")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
