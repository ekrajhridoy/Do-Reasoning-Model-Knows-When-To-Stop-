"""Train a linear probe per layer on English, test zero-shot, and compare with in-language CV."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1]}


def load(name):
    d = np.load(f"features/{name}.npz")
    return {k: d[k] for k in d.files}


def fit(X, y, groups):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    search = GridSearchCV(pipe, CS, scoring="roc_auc", cv=GroupKFold(3))
    return search.fit(X, y, groups=groups).best_estimator_


def predict(model, X):
    return model.predict_proba(X)[:, 1]


def in_language_cv(X, y, groups):
    """Out-of-fold predictions of a probe trained on the target language itself."""
    out = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        out[te] = predict(fit(X[tr], y[tr], groups[tr]), X[te])
    return out


def ece(y, p, bins=10):
    which = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean()
               for b in range(bins) if (which == b).any())


train = load("train_en")
tests = {f.stem[5:]: load(f.stem) for f in sorted(Path("features").glob("test_*.npz"))}
for lang, d in list(tests.items()):
    if min(d["y"].sum(), (1 - d["y"]).sum()) < 20:
        print(f"WARNING: {lang} has fewer than 20 chunks in one class, skipped. Use a stronger model or more problems.")
        del tests[lang]
fit_i, val_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train["y"], groups=train["pid"]))
n_layers = train["X"].shape[1]
for name, d in [("train", train), *tests.items()]:
    print(f"{name}: {len(d['y'])} chunks, {len(set(d['pid']))} problems, {d['y'].mean():.1%} positive")

probs = {"val": np.zeros((n_layers, len(val_i)))}
for lang, d in tests.items():
    probs[f"zs_{lang}"] = np.zeros((n_layers, len(d["y"])))
    probs[f"cv_{lang}"] = np.zeros((n_layers, len(d["y"])))

table = []
for layer in range(n_layers):
    Xtr = train["X"][:, layer].astype(np.float32)
    model = fit(Xtr[fit_i], train["y"][fit_i], train["pid"][fit_i])
    probs["val"][layer] = predict(model, Xtr[val_i])
    row = {"layer": layer, "val_auc": roc_auc_score(train["y"][val_i], probs["val"][layer])}
    for lang, d in tests.items():
        X = d["X"][:, layer].astype(np.float32)
        zs = probs[f"zs_{lang}"][layer] = predict(model, X)
        cv = probs[f"cv_{lang}"][layer] = in_language_cv(X, d["y"], d["pid"])
        row |= {f"{lang}_transfer_auc": roc_auc_score(d["y"], zs), f"{lang}_inlang_auc": roc_auc_score(d["y"], cv),
                f"{lang}_ece": ece(d["y"], zs), f"{lang}_brier": brier_score_loss(d["y"], zs)}
    table.append(row)
    print(" ".join(f"{k}={v:.3f}" if k != "layer" else f"layer={v}" for k, v in row.items()
                   if k == "layer" or k.endswith("auc")), flush=True)

Path("results").mkdir(exist_ok=True)
with open("results/layers.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=table[0].keys())
    w.writeheader()
    w.writerows(table)
np.savez("results/probs.npz", val_i=val_i, **probs)

# Control: how far does position in the trace alone get?
length = lambda d: np.log1p(d["tokens"])[:, None]
base = LogisticRegression().fit(length(train)[fit_i], train["y"][fit_i])
for lang, d in tests.items():
    print(f"length-only baseline, {lang}: AUC {roc_auc_score(d['y'], predict(base, length(d))):.3f}")

# H1: is the transfer gap (in-language minus zero-shot) smaller in middle layers than late ones?
_, middle, late = np.array_split(np.arange(1, n_layers), 3)  # layer 0 is the embedding
rng = np.random.default_rng(0)
for lang, d in tests.items():
    groups = [np.flatnonzero(d["pid"] == q) for q in np.unique(d["pid"])]
    boot = []
    for _ in range(500):  # resample whole problems
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(set(d["y"][idx])) < 2:
            continue
        gap = lambda layers: np.mean([roc_auc_score(d["y"][idx], probs[f"cv_{lang}"][l][idx])
                                      - roc_auc_score(d["y"][idx], probs[f"zs_{lang}"][l][idx]) for l in layers])
        g_mid, g_late = gap(middle), gap(late)
        boot.append((g_mid, g_late, g_late - g_mid))
    boot = np.array(boot)
    for name, col in zip(["middle-layer gap", "late-layer gap", "late minus middle"], boot.T):
        lo, hi = np.percentile(col, [2.5, 97.5])
        print(f"{lang} {name}: {col.mean():+.3f}  [95% CI {lo:+.3f}, {hi:+.3f}]")

x = [r["layer"] for r in table]
for lang in tests:
    line, = plt.plot(x, [r[f"{lang}_transfer_auc"] for r in table], label=f"{lang}: English probe")
    plt.plot(x, [r[f"{lang}_inlang_auc"] for r in table], "--", color=line.get_color(), label=f"{lang}: own probe")
plt.xlabel("layer")
plt.ylabel("AUROC")
plt.legend()
plt.savefig("results/layers.png", dpi=160)
