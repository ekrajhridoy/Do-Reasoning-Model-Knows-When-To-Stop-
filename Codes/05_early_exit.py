"""Pick layer and threshold on English validation only, then simulate early exit on each language."""
import csv
from pathlib import Path
import numpy as np
from common import read_jsonl

probs = np.load("results/probs.npz")
with open("results/layers.csv") as f:
    layer = int(max(csv.DictReader(f), key=lambda r: float(r["val_auc"]))["layer"])


def load(name):
    d = np.load(f"features/{name}.npz")
    meta = {m["id"]: m for m in read_jsonl(f"features/{name}.meta.jsonl")}
    return d["y"], d["pid"], d["tokens"], meta


def simulate(y, pid, tokens, meta, ids, choose):
    """choose(chunk_indices) returns the chunk to exit at, or None to run the full trace."""
    acc, used, premature = [], [], []
    for q in ids:
        i = choose(np.flatnonzero(pid == q))
        m = meta[int(q)]
        correct = m["full_correct"] if i is None else y[i]
        acc.append(correct)
        used.append(m["full_tokens"] if i is None else tokens[i])
        premature.append(i is not None and not correct and m["full_correct"])
    full = sum(meta[int(q)]["full_tokens"] for q in ids)
    return np.mean(acc), 1 - sum(used) / full, np.mean(premature)


def threshold(p, lam):
    return lambda idx: next((i for i in idx if p[i] >= lam), None)


# Calibrate on English validation problems
y, pid, tokens, meta = load("train_en")
val_i = probs["val_i"]
p_val = np.zeros(len(y))
p_val[val_i] = probs["val"][layer]
val_ids = np.unique(pid[val_i])
full_acc = np.mean([meta[int(q)]["full_correct"] for q in val_ids])
best_lam, best_save = 1.01, 0.0
for lam in np.arange(0.50, 0.995, 0.01):
    acc, save, _ = simulate(y, pid, tokens, meta, val_ids, threshold(p_val, lam))
    if acc >= full_acc - 0.01 and save > best_save:
        best_lam, best_save = lam, save
print(f"layer {layer}, threshold {best_lam:.2f} (both chosen on English validation)")
if best_lam > 1:
    print("No threshold stayed within 1 point of full accuracy; probe exit is disabled.")

for path in sorted(Path("features").glob("test_*.npz")):
    lang = path.stem[5:]
    if f"zs_{lang}" not in probs:
        continue
    y, pid, tokens, meta = load(path.stem)
    ids = np.unique(pid)
    methods = {"full CoT": lambda idx: None,
               "English probe": threshold(probs[f"zs_{lang}"][layer], best_lam),
               "oracle stop": lambda idx: next((i for i in idx if y[i]), None),
               **{f"static m={m}": (lambda idx, m=m: idx[m - 1] if len(idx) >= m else None) for m in (1, 2, 3)}}
    print(f"\n[{lang}] {len(ids)} problems")
    print(f"{'method':<15}{'accuracy':>10}{'tokens saved':>14}{'premature exit':>16}")
    for name, choose in methods.items():
        acc, save, premature = simulate(y, pid, tokens, meta, ids, choose)
        print(f"{name:<15}{acc:>10.1%}{save:>14.1%}{premature:>16.1%}")
