"""Dissertation results for the CLIP stage, with the deployed procedure: the learned accept rule's
weights and threshold are trained once (on a 70-class list, 3% held-out target) and kept fixed.

Per seed, the model is trained on that seed's 70-class list, which never contains the seed's 10
held-out classes, and applied unchanged to the nested 10/40/70-class lists. Exemplars come from
one half of the images and test crops from the other (see coco_bench.py).

Outputs (output/thesis_<time>/):
  main.csv / main.tex      outcomes per list size (100 exemplars/class), mean +- std over seeds
  exemplars.csv / .tex     same with 10 / 30 / 100 exemplars per class (model trained per size)
  tradeoff.csv             learned rule with swept threshold vs fixed thresholds (per_class sweep)
  results.pdf / .png       outcome bars + trade-off curves

Usage: python thesis_results.py [--config config/coco_bench.yaml]
"""
import argparse
import datetime
import json
import os

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import clip_model
import coco_bench as cb
from exemplars import loo_scores
from replay import HERE, write_csv

N_EX = [10, 30, 100]
MAIN_N_EX = 100
TRAIN_LIST = 70
KEYS = ("known_correct", "known_wrong", "known_unknown", "novel_unknown")


def setting(cfg, P, crops, emb, model, classes, test, pool, vocab_rows, seed, n_ex):
    """Per list size: test features/labels and the learned rule's training set."""
    rng = np.random.RandomState(seed)  # same draws as coco_bench.run
    order = list(rng.permutation(classes))
    novel, rest = order[:cfg["n_novel"]], order[cfg["n_novel"]:]
    samples = {c: [pool[c][i] for i in rng.permutation(len(pool[c]))] for c in classes}
    cond = {"name": f"ex{n_ex}_vocab1", "n_ex": n_ex, "noise": 0.0, "clean": "text_vocab", "rank": 1}
    d = np.zeros(len(crops), np.float32)  # no distractor bank
    out = {}
    for n_known in cfg["n_known"]:
        known = rest[:n_known]
        sel = [i for i in test if crops[i]["cls"] in known or crops[i]["cls"] in novel]
        T = model.encode_text([cfg["template"].format(c) for c in known])
        banks, ids = cb.make_banks(known, cond, samples, {c: [] for c in known}, emb, T, cfg, vocab_rows)
        loo = [loo_scores(emb[r], cfg["k"]) for r in ids]
        feats = cb.crop_features(emb[sel], T, banks, cfg["k"], d[sel], loo)
        train = cb.learned_training(known, samples, n_ex, banks, ids, emb, T, cfg["k"], d, loo, P)
        out[n_known] = dict(feats=feats, y=[crops[i]["cls"] for i in sel], known=known, train=train,
                            Xt=np.array([cb.learned_inputs(f, P) for f in feats]))
    return out


def fit(train, rate):
    X, y, held = train
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    return clf, float(np.quantile(clf.predict_proba(X[held])[:, 1], 1 - rate))


def score(s, clf, thr):
    for f, pr in zip(s["feats"], clf.predict_proba(s["Xt"])[:, 1]):
        f["prob"] = float(pr)
    return cb.rates(cb.evaluate(s["feats"], s["y"], s["known"], "learned", {"thr": thr}))


def summarize(rows, by):
    out = []
    for key in dict.fromkeys(tuple(r[b] for b in by) for r in rows):
        sel = [r for r in rows if tuple(r[b] for b in by) == key]
        agg = dict(zip(by, key))
        for k in KEYS + ("mllm_saved",):
            v = 100 * np.array([r[k] for r in sel])
            agg[k], agg[k + "_std"] = float(v.mean()), float(v.std())
        out.append(agg)
    return out


def tex_table(agg, first, first_name):
    cols = [("known_correct", "Correct class"), ("known_wrong", "Wrong class"),
            ("known_unknown", "Left unknown"), ("novel_unknown", "Held-out left unknown")]
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             f"{first_name} & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for a in agg:
        cells = [f"{a[k]:.1f} $\\pm$ {a[k + '_std']:.1f}" for k, _ in cols]
        lines.append(f"{first(a)} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def plot(out_dir, main, curves, op, n_known):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    # (a) known-class outcomes as stacked bars, held-out left unknown as a marker
    x = np.arange(len(main))
    bottom = np.zeros(len(main))
    for key, label, color in cb.OUTCOMES:
        v = np.array([a[key] for a in main])
        ax.bar(x, v, 0.55, bottom=bottom, color=color, label=label, edgecolor="white", linewidth=1)
        bottom += v
    for i, a in enumerate(main):
        ax.text(i, a["known_correct"] / 2, f"{a['known_correct']:.0f}%", ha="center", va="center",
                color="white", fontsize=8)
    ax.errorbar(x, [a["novel_unknown"] for a in main], yerr=[a["novel_unknown_std"] for a in main],
                fmt="D", color="black", ms=5, capsize=3, label="held-out left unknown")
    ax.set_xticks(x, [str(a["n_known"]) for a in main])
    ax.set_xlabel("classes in the list")
    ax.set_ylabel("% of test objects")
    ax.set_ylim(0, 105)
    ax.set_title("(a) Outcomes", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    # (b) trade-off curves
    colors = {10: "#1f77b4", 40: "#ff7f0e", 70: "#7b3294"}
    for k in n_known:
        c = curves[k]
        bx.plot(c["learned"][:, 0], c["learned"][:, 1], color=colors[k], lw=2, label=f"{k} classes")
        bx.plot(c["fixed"][:, 0], c["fixed"][:, 1], color=colors[k], lw=1.2, ls="--")
        bx.plot(*op[k], "o", color=colors[k], ms=7, mec="white", mew=1.5, zorder=5)
    bx.plot([], [], color="gray", lw=2, label="learned rule")
    bx.plot([], [], color="gray", lw=1.2, ls="--", label="fixed thresholds")
    bx.plot([], [], "o", color="gray", ms=6, label=r"fixed $\theta$ (3%)")
    bx.set_xlabel("held-out objects left unknown (%)")
    bx.set_ylabel("known objects, correct class (%)")
    bx.set_xlim(80, 100.5)
    bx.set_ylim(0, 100)
    bx.grid(alpha=0.25)
    bx.set_title("(b) Trade-off", loc="left", fontsize=9)
    bx.legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"results.{ext}"), dpi=300, bbox_inches="tight")


def curve(points):
    """Pareto front of (held-out left unknown, known correct) points, in %."""
    pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    out, best = [], -1
    for p in pts:
        if p[1] > best:
            out.append(p)
            best = p[1]
    return np.array(out) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config/coco_bench.yaml"))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    P = dict(cfg["rules"]["learned"]["params"])
    tag = f"side{cfg['min_side']}_pool{cfg['n_pool']}_test{cfg['n_test']}_seed{cfg['split_seed']}"
    crops = json.load(open(os.path.join(HERE, f"output/coco/crops_{tag}.json")))
    emb = np.load(os.path.join(HERE, f"output/coco/emb_{tag}_pad1.npz"))["emb"]
    model = clip_model.MobileCLIP(fp16=True)
    classes = sorted({r["cls"] for r in crops})
    test = [i for i, r in enumerate(crops) if r["role"] == "test"]
    pool = {c: [i for i, r in enumerate(crops) if r["role"] == "pool" and r["cls"] == c] for c in classes}
    vc = cfg["cleaning"]["vocab"]
    vocab = [l.strip() for l in open(os.path.join(HERE, vc["file"])) if l.strip() and not l.startswith("#")]
    V = model.encode_text([cfg["template"].format(v) for v in vocab])
    vocab_rows = {c: cb.vocab_for(c, vocab, V, model, vc["synonym_cos"]) for c in classes}
    pc = cfg["rules"]["per_class"]
    fixed_points = cb.sweep_points(pc, dict(cfg["sweep"]["per_class"], delta=[0.025, 0.05, 0.075, 0.1, 0.15]))
    thr_grid = np.arange(0.0, 1.0, 0.002)

    rows, sweep = [], []
    for seed in range(cfg["seeds"]):
        for n_ex in N_EX:
            S = setting(cfg, P, crops, emb, model, classes, test, pool, vocab_rows, seed, n_ex)
            clf, thr = fit(S[TRAIN_LIST]["train"], P["held_out_rate"])
            for k in cfg["n_known"]:
                r = score(S[k], clf, thr)  # also writes f["prob"] for the sweep below
                r["mllm_saved"] = r["known_correct"] + r["known_wrong"]  # known objects not sent to the MLLM
                rows.append(dict(seed=seed, n_ex=n_ex, n_known=k, thr=thr, **r))
                if n_ex != MAIN_N_EX:
                    continue
                s = S[k]
                for t in thr_grid:
                    sweep.append(dict(seed=seed, n_known=k, rule="learned", param=float(t),
                                      **cb.rates(cb.evaluate(s["feats"], s["y"], s["known"], "learned", {"thr": t}))))
                for i, p in enumerate(fixed_points):
                    sweep.append(dict(seed=seed, n_known=k, rule="fixed", param=i,
                                      **cb.rates(cb.evaluate(s["feats"], s["y"], s["known"], pc["method"], p))))
            print(f"seed {seed} n_ex {n_ex}: thr {thr:.3f}", flush=True)

    out_dir = os.path.join(HERE, "output", "thesis_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir)
    write_csv(os.path.join(out_dir, "rows.csv"), rows)
    main_agg = summarize([r for r in rows if r["n_ex"] == MAIN_N_EX], ["n_known"])
    ex_agg = summarize(rows, ["n_ex", "n_known"])
    write_csv(os.path.join(out_dir, "main.csv"), main_agg)
    write_csv(os.path.join(out_dir, "exemplars.csv"), ex_agg)
    open(os.path.join(out_dir, "main.tex"), "w").write(tex_table(main_agg, lambda a: str(a["n_known"]), "Classes"))
    open(os.path.join(out_dir, "exemplars.tex"), "w").write(
        tex_table(ex_agg, lambda a: f"{a['n_ex']} & {a['n_known']}", "Exemplars & Classes").replace(
            r"{l", r"{ll", 1))

    # trade-off: average each swept parameter over seeds, then take the Pareto front
    curves, tradeoff = {}, []
    for k in cfg["n_known"]:
        curves[k] = {}
        for rule in ("learned", "fixed"):
            pts = []
            for param in dict.fromkeys(r["param"] for r in sweep if r["rule"] == rule):
                sel = [r for r in sweep if r["rule"] == rule and r["n_known"] == k and r["param"] == param]
                nu, kc = np.mean([r["novel_unknown"] for r in sel]), np.mean([r["known_correct"] for r in sel])
                pts.append((nu, kc))
                tradeoff.append(dict(n_known=k, rule=rule, param=param, novel_unknown=nu, known_correct=kc))
            curves[k][rule] = curve(pts)
    write_csv(os.path.join(out_dir, "tradeoff.csv"), tradeoff)
    op = {a["n_known"]: (a["novel_unknown"], a["known_correct"]) for a in main_agg}
    plot(out_dir, main_agg, curves, op, cfg["n_known"])

    # fixed thresholds at the same held-out rate as the learned rule, for the text
    for k in cfg["n_known"]:
        c = curves[k]["fixed"]
        ok = c[c[:, 0] >= op[k][0] - 1e-9]
        print(f"{k} classes: learned {op[k][1]:.1f}% correct at {op[k][0]:.1f}% held-out; fixed thresholds "
              f"at >= that held-out rate: {ok[:, 1].max() if len(ok) else float('nan'):.1f}%")
    print(open(os.path.join(out_dir, "main.tex")).read())
    print(open(os.path.join(out_dir, "exemplars.tex")).read())
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
