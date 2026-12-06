"""COCO benchmark for the exemplar CLIP stage: how it behaves as the class list grows.

Crops are COCO ground-truth boxes (train2017, non-crowd, short side >= min_side px). Images are
split in two halves: exemplar crops come from one, test crops from the other, so an exemplar is
never the test object or from the same photo.

For every seed: 10 random classes are held out as "novel" (they should be left unknown), and the
known list grows as nested random subsets of the other 70 classes (e.g. 10 -> 40 -> 70). Each
known class gets n_ex exemplars and a text embedding of its raw name. Test crops are decided by
each configured rule (exemplars.decide): "global" is image_agree with one image threshold tau,
"per_class" is image_agree_pc with a threshold per class from its own exemplars. Their fixed
parameters come from the robot replay; sweeps give the trade-off curves. Rules with "d_delta"
also use a distractor bank of generic object crops (see distractor_candidates). "learned" (the
chosen approach) replaces the hard checks with a logistic rule trained per list from the
exemplars only (learned_training / fit_learned).

Each condition sets the bank: n_ex exemplars per class, a fraction "noise" of them replaced by
crops of the class's confuser (the most similar-looking other class; simulates systematic LLM
mislabels such as a bench repeatedly called "bucket"), and optional cleaning ("mad" or
"text_rank", see clean_bank / text_rank_filter). Conditions share the seed, class lists and
exemplar samples, so their differences are paired.

Metrics (per crop, mean +- std over seeds):
  known crops: correct class / wrong class / left unknown
  held-out crops: correctly left unknown / wrongly given a known class

Usage: python coco_bench.py [--config config/coco_bench.yaml]
"""
import argparse
import datetime
from collections import defaultdict
import json
import os
import shutil

import cv2
import numpy as np
import yaml

import clip_model
from clip_model import REPO as REPO_ROOT
from clip_names import find_merge
from exemplars import class_tau, decide, features, loo_scores
from replay import HERE, norm, write_csv


# ----------------------------------------------------------------------------- data
def load_coco(cfg):
    with open(os.path.join(REPO_ROOT, cfg["annotations"])) as f:
        return json.load(f)


def exemplar_half(coco, seed):
    """Image ids of the half that supplies exemplars (and distractors); the rest supplies tests."""
    ids = sorted(im["id"] for im in coco["images"])
    return set(np.random.RandomState(seed).permutation(ids)[: len(ids) // 2].tolist())


def build_crops(cfg, coco):
    """Per class: n_test test crops and n_pool exemplar candidates from disjoint image halves."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    ex_half = exemplar_half(coco, cfg["split_seed"])
    rng = np.random.RandomState(cfg["split_seed"])
    rng.permutation(len(files))  # keep the sampling stream identical to the cached crop sets
    by_cls = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        if a["iscrowd"] or min(w, h) < cfg["min_side"]:
            continue
        role = "pool" if a["image_id"] in ex_half else "test"
        by_cls.setdefault((names[a["category_id"]], role), []).append(
            dict(image=os.path.join(cfg["images"], files[a["image_id"]]), cls=names[a["category_id"]], role=role,
                 x1=int(x), y1=int(y), x2=int(x + w), y2=int(y + h)))
    crops = []
    for cls in sorted(set(names.values())):
        for role, n in (("pool", cfg["n_pool"]), ("test", cfg["n_test"])):
            cand = by_cls.get((cls, role), [])
            crops += [cand[i] for i in sorted(rng.permutation(len(cand))[:n])]
    crops.sort(key=lambda r: r["image"])  # read each image once
    for i, r in enumerate(crops):
        r["crop_id"] = i
    return crops


def embed(crops, model, pad, cache, margin=0.0, mirror=False, chunk=256):
    """Letterboxed MobileCLIP embeddings of all crops, cached on disk. margin: context added
    around each box, as a fraction of its width/height per side (clipped at the image edge).
    mirror: embed the left-right flipped crops instead."""
    if os.path.exists(cache):
        return np.load(cache)["emb"]
    out, last, img = [], None, None
    for i in range(0, len(crops), chunk):
        batch = []
        for r in crops[i:i + chunk]:
            if r["image"] != last:
                img = cv2.cvtColor(cv2.imread(os.path.join(REPO_ROOT, r["image"])), cv2.COLOR_BGR2RGB)
                last = r["image"]
            c = clip_model.crop_box(img, r, margin)
            batch.append(np.ascontiguousarray(c[:, ::-1] if mirror else c))
        out.append(model.encode_crops(batch, pad=pad))
        print(f"  embedded {min(i + chunk, len(crops))}/{len(crops)}", flush=True)
    emb = np.concatenate(out)
    np.savez(cache, emb=emb)
    return emb


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def distractor_candidates(cfg, coco, model):
    """Generic object crops for the distractor bank.

    Source: Gemini boxes (YOLO format, free-form names) on the same train2017 images, exemplar
    half only. A box is kept if it is large enough and does not overlap a COCO ground-truth box;
    a name if it has >= min_per_name boxes and is not a COCO class by name or text cosine. The
    image-based check against COCO classes follows in distractor_bank.
    """
    dc = cfg["distractors"]
    names80 = [c["name"] for c in coco["categories"]]
    ims = {im["id"]: im for im in coco["images"]}
    gt = defaultdict(list)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt[a["image_id"]].append((x, y, x + w, y + h))
    by_name = defaultdict(list)
    for iid in sorted(exemplar_half(coco, cfg["split_seed"])):
        im = ims[iid]
        path = os.path.join(REPO_ROOT, dc["labels"], im["file_name"][:-4] + ".txt")
        if not os.path.exists(path):
            continue
        W, H = im["width"], im["height"]
        for line in open(path):
            parts = line.rsplit(None, 4)  # names can contain spaces
            if len(parts) < 5:
                continue
            cx, cy, w, h = (float(v) for v in parts[1:])
            w, h = w * W, h * H
            if min(w, h) < cfg["min_side"]:
                continue
            box = (max(0, int(cx * W - w / 2)), max(0, int(cy * H - h / 2)),
                   min(W, int(cx * W + w / 2)), min(H, int(cy * H + h / 2)))
            if any(iou(box, g) >= dc["max_iou_coco"] for g in gt[iid]):
                continue
            by_name[norm(parts[0])].append(dict(image=os.path.join(cfg["images"], im["file_name"]),
                                                name=norm(parts[0]), x1=box[0], y1=box[1], x2=box[2], y2=box[3]))
    cand = sorted(n for n, v in by_name.items() if len(v) >= dc["min_per_name"])
    cos = model.encode_text(cand) @ model.encode_text(names80).T
    keep = [n for n, c in zip(cand, cos) if find_merge(n, names80) is None and c.max() < dc["text_cos"]]
    rng = np.random.RandomState(cfg["split_seed"] + 1)
    crops = [by_name[n][i] for n in keep for i in sorted(rng.permutation(len(by_name[n]))[:dc["per_name"]])]
    return sorted(crops, key=lambda r: r["image"])


def distractor_bank(dcrops, demb, crops, emb, max_cos):
    """Drop distractor names whose mean crop embedding is within max_cos of any COCO class's mean
    exemplar embedding (e.g. "woman" ~ person, "monitor" ~ tv). Returns (bank, kept names)."""
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    classes = sorted({r["cls"] for r in crops})
    cls_mean = unit(np.stack([emb[[i for i, r in enumerate(crops) if r["role"] == "pool" and r["cls"] == c]].mean(0)
                              for c in classes]))
    names = np.array([r["name"] for r in dcrops])
    kept = [n for n in sorted(set(names)) if (unit(demb[names == n].mean(0)) @ cls_mean.T).max() < max_cos]
    return demb[np.isin(names, kept)], kept


# ----------------------------------------------------------------------------- scoring
METRICS = ["known_correct", "known_wrong", "known_unknown", "novel_unknown", "novel_accepted"]


def image_scores(X, banks, k):
    """(n_crops, n_classes) image scores: mean of the top-k cosines to each class bank."""
    out = np.empty((len(X), len(banks)), np.float32)
    for j, b in enumerate(banks):
        kk = min(k, len(b))
        out[:, j] = np.partition(X @ b.T, -kk, axis=1)[:, -kk:].mean(1)
    return out


def clean_bank(bank, k, c, min_size):
    """Drop exemplars that do not look like the rest of their bank (likely mislabels): those
    whose leave-one-out score is more than c robust standard deviations (1.4826 * MAD) below
    the bank's median. Banks smaller than min_size are left as they are. Returns a keep mask."""
    if len(bank) < min_size:
        return np.ones(len(bank), bool)
    loo = loo_scores(bank, k)
    med = np.median(loo)
    return loo >= med - c * 1.4826 * np.median(np.abs(loo - med))


def crop_features(X, T, banks, k, d, loo):
    """exemplars.features for every test crop (scores against the known list). d: each crop's
    image score against the distractor bank; loo: each bank's leave-one-out scores."""
    return [features(t, a, loo, di) for t, a, di in zip(X @ T.T, image_scores(X, banks, k), d)]


def failed_checks(f, p):
    """Checks of image_agree_pc(_d) that reject this crop (empty if it is accepted)."""
    fail = []
    if f["a1"] <= class_tau(f["loo_top"], p):
        fail.append("tau")
    if f["a_margin"] <= p["delta"]:
        fail.append("margin")
    if "d_delta" in p and f["a1"] - f["d"] <= p["d_delta"]:
        fail.append("distractor")
    if not f["agree"]:
        fail.append("agree")
    return fail


def rejections(feats, y, known, p):
    """Why crops are left unknown, as fractions of known crops (split by whether the image top-1
    is the right class) and of held-out crops. "<check>" = the check fails, "only_<check>" = it is
    the only failing check, so dropping it alone would accept the crop."""
    idx = {c: i for i, c in enumerate(known)}
    n = defaultdict(float)
    for f, cls in zip(feats, y):
        grp = "novel" if cls not in idx else "known_top1ok" if f["img_top"] == idx[cls] else "known_top1bad"
        tot = "novel" if grp == "novel" else "known"
        n["cnt_" + tot] += 1
        n[grp] += 1
        fail = failed_checks(f, p)
        if fail:
            n[grp + "_rejected"] += 1
        for c in fail:
            n[f"{grp}_{c}"] += 1
        if len(fail) == 1:
            n[f"{grp}_only_{fail[0]}"] += 1
    out = {}
    for key in [k for k in n if not k.startswith("cnt_")]:
        out[key] = n[key] / max(n["cnt_novel" if key.startswith("novel") else "cnt_known"], 1)
    return out


def evaluate(feats, y, known, method, params):
    """Decide every test crop; returns counts of each outcome. y: class name per crop."""
    idx = {c: i for i, c in enumerate(known)}
    n = dict.fromkeys(["cnt_known", "cnt_novel"] + ["cnt_" + m for m in METRICS], 0)
    method = "fused" if method == "learned" else method  # "fused" = accept if f["prob"] > thr
    for f, cls in zip(feats, y):
        accept, j = decide(f, method, params)
        if cls in idx:
            n["cnt_known"] += 1
            n["cnt_known_" + ("unknown" if not accept else "correct" if j == idx[cls] else "wrong")] += 1
        else:
            n["cnt_novel"] += 1
            n["cnt_novel_" + ("accepted" if accept else "unknown")] += 1
    return n


def rates(n):
    """Counts -> fractions of known-class crops and of held-out crops."""
    k, v = max(n["cnt_known"], 1), max(n["cnt_novel"], 1)
    return {m: n["cnt_" + m] / (k if m.startswith("known") else v) for m in METRICS}


def sweep_points(rule, spec):
    """Parameter points for a rule's trade-off curve: every combination of the listed values
    (lists, or numpy arange specs under key "<name>_range"), on top of the rule's defaults."""
    grid = [dict(rule["params"])]
    for key, vals in spec.items():
        if key.endswith("_range"):
            key, vals = key[:-6], [round(float(v), 4) for v in np.arange(*vals)]
        grid = [dict(g, **{key: v}) for g in grid for v in vals]
    return grid


# ----------------------------------------------------------------------------- run
def text_rank_filter(bank, j, T, rank, V=None):
    """Keep exemplars whose own class name (row j of T) is among their top-`rank` text matches
    over the known names, plus the rows of V (a generic vocabulary, synonyms of the class
    already removed) if given: an exemplar the text says is something else is dropped.
    Returns a keep mask."""
    if not len(bank):
        return np.ones(0, bool)
    S = bank @ T.T
    own = S[:, j:j + 1]
    better = (S > own).sum(1)
    if V is not None and len(V):
        better += (bank @ V.T > own).sum(1)
    return better < rank


def vocab_for(name, vocab, V, model, thr):
    """Rows of the generic vocabulary that are not the class itself (by name rules or text cosine)."""
    cos = V @ model.encode_text([name])[0]
    keep = [i for i, (v, c) in enumerate(zip(vocab, cos)) if c < thr and find_merge(v, [name]) is None]
    return V[keep]


def make_banks(known, cond, samples, mislabels, emb, T, cfg, vocab_rows=None, emb_flip=None):
    """Exemplar bank per known class for one condition (see module docstring). Returns
    (banks, ids): ids[j] are the crop indices of bank j's kept exemplars. With emb_flip, each
    bank also holds the mirrored copy of every kept exemplar (rows len(ids[j]) onwards)."""
    rank = cond.get("rank", cfg["cleaning"]["rank"])
    banks, ids = [], []
    for j, c in enumerate(known):
        idx = samples[c][:cond["n_ex"]]
        n_bad = int(round(cond["noise"] * len(idx)))
        rows = np.array(list(mislabels[c][:n_bad]) + list(idx[n_bad:]))
        keep = np.ones(len(rows), bool)
        if cond["clean"] == "mad":
            keep = clean_bank(emb[rows], cfg["k"], cfg["cleaning"]["c"], cfg["cleaning"]["min_size"])
        elif cond["clean"] == "text_rank":
            keep = text_rank_filter(emb[rows], j, T, rank)
        elif cond["clean"] == "text_vocab":
            keep = text_rank_filter(emb[rows], j, T, rank, vocab_rows[c])
        rows = rows[keep] if keep.any() else np.array(idx[:1])  # never leave a class without exemplars
        banks.append(np.concatenate([emb[rows], emb_flip[rows]]) if emb_flip is not None else emb[rows])
        ids.append(rows)
    return banks, ids


# ----------------------------------------------------------------------------- learned rule
def learned_inputs(f, p):
    """Inputs of the learned accept rule for one crop: the quantities the hand rule thresholds
    (score above the class's tau, gap to the runner-up, lead over the distractor bank, text
    agreement), plus the text support for the image top-1 and the raw score. p["distractors"]:
    false drops the distractor input."""
    x = [f["a1"] - class_tau(f["loo_top"], p), f["a_margin"], f["agree"], f["t_margin"] / 100, f["a1"]]
    return x + [f["a1"] - f["d"]] if p.get("distractors", True) else x


def learned_training(known, samples, n_ex, banks, ids, emb, T, k, d_score, loo, p):
    """Training examples for the learned rule from exemplars only, as the robot would have them.
    Every sampled exemplar of a known class (before cleaning) gives two examples:
      known-side: scored against the list with itself (and its mirror) left out of its own bank;
                  label 1 if the image top-1 is its class, else 0;
      held-out-side: scored with its class removed from the list; label 0.
    Returns (inputs, labels, held_out_side)."""
    Xs, ys, hs = [], [], []
    n = len(known)
    for j, c in enumerate(known):
        q = np.array(samples[c][:n_ex])
        Q = emb[q]
        t, A = Q @ T.T, image_scores(Q, banks, k)
        own = Q @ banks[j].T
        rows = np.resize(ids[j], len(banks[j]))  # crop index of every bank row (mirrors repeat it)
        own[q[:, None] == rows[None, :]] = np.nan
        top = -np.sort(-np.nan_to_num(own, nan=-np.inf), axis=1)[:, :k]
        top[~np.isfinite(top)] = np.nan
        n_ok = (~np.isnan(top)).sum(1)  # a bank of only this exemplar has no score left
        A[:, j] = np.where(n_ok > 0, np.nan_to_num(top).sum(1) / np.maximum(n_ok, 1), -1.0)
        rest = np.arange(n) != j
        loo_rest = [l for m, l in enumerate(loo) if m != j]
        for i in range(len(q)):
            f = features(t[i], A[i], loo, d_score[q[i]])
            Xs.append(learned_inputs(f, p)), ys.append(int(f["img_top"] == j)), hs.append(False)
            f = features(t[i][rest], A[i][rest], loo_rest, d_score[q[i]])
            Xs.append(learned_inputs(f, p)), ys.append(0), hs.append(True)
    return np.array(Xs), np.array(ys), np.array(hs)


def fit_learned(feats, train, p):
    """Fit the logistic accept rule, write its probability into every test crop's features
    (f["prob"]), and return the threshold that accepts p["held_out_rate"] of the training
    held-out-side examples (the fixed operating point)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, held = train
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=p.get("C", 1.0), max_iter=2000)).fit(X, y)
    prob = clf.predict_proba(np.array([learned_inputs(f, p) for f in feats]))[:, 1]
    for f, pr in zip(feats, prob):
        f["prob"] = float(pr)
    return float(np.quantile(clf.predict_proba(X[held])[:, 1], 1 - p["held_out_rate"]))


def run(cfg, crops, emb, model, d_score, emb_flip=None):
    classes = sorted({r["cls"] for r in crops})
    test = [i for i, r in enumerate(crops) if r["role"] == "test"]
    pool = {c: [i for i, r in enumerate(crops) if r["role"] == "pool" and r["cls"] == c] for c in classes}
    points = {name: sweep_points(rule, cfg["sweep"][name]) for name, rule in cfg["rules"].items()}
    n_ex_max = max(c["n_ex"] for c in cfg["conditions"])
    mean = np.stack([emb[pool[c]].mean(0) for c in classes])
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    S = mean @ mean.T
    np.fill_diagonal(S, -np.inf)
    confuser = {c: classes[S[i].argmax()] for i, c in enumerate(classes)}  # most similar other class
    vocab_rows = None
    if any(c["clean"] == "text_vocab" for c in cfg["conditions"]):
        vc = cfg["cleaning"]["vocab"]
        vocab = [l.strip() for l in open(os.path.join(HERE, vc["file"])) if l.strip() and not l.startswith("#")]
        V = model.encode_text([cfg["template"].format(v) for v in vocab])
        vocab_rows = {c: vocab_for(c, vocab, V, model, vc["synonym_cos"]) for c in classes}
    rows, sweep, why = [], [], []
    why_rule = cfg["rules"][cfg["rejections"]] if cfg.get("rejections") else None
    for seed in range(cfg["seeds"]):
        rng = np.random.RandomState(seed)
        order = list(rng.permutation(classes))
        novel, rest = order[:cfg["n_novel"]], order[cfg["n_novel"]:]
        # per class: one exemplar order shared by all conditions, and the confuser-class crops
        # that replace exemplars under label noise
        samples = {c: [pool[c][i] for i in rng.permutation(len(pool[c]))] for c in classes}
        mislabels = {c: [pool[confuser[c]][i] for i in rng.permutation(len(pool[confuser[c]]))[:n_ex_max]]
                     for c in classes}
        for n_known in cfg["n_known"]:
            known = rest[:n_known]  # nested: the 10-class list is part of the 40-class list
            sel = [i for i in test if crops[i]["cls"] in known or crops[i]["cls"] in novel]
            X, y, d = emb[sel], [crops[i]["cls"] for i in sel], d_score[sel]
            T = model.encode_text([cfg["template"].format(c) for c in known])
            for cond in cfg["conditions"]:
                banks, ids = make_banks(known, cond, samples, mislabels, emb, T, cfg, vocab_rows, emb_flip)
                loo = [loo_scores(emb[r], cfg["k"]) for r in ids]  # mirrors left out: a crop's mirror is not a peer
                feats = crop_features(X, T, banks, cfg["k"], d, loo)
                base = dict(cond=cond["name"], seed=seed, n_known=n_known,
                            bank_size=float(np.mean([len(b) for b in banks])))
                if why_rule:
                    why.append(dict(base, **rejections(feats, y, known, why_rule["params"])))
                for name, rule in cfg["rules"].items():
                    params = rule["params"]
                    if rule["method"] == "learned":
                        train = learned_training(known, samples, cond["n_ex"], banks, ids, emb, T, cfg["k"],
                                                 d_score, loo, params)
                        params = dict(params, thr=fit_learned(feats, train, params))
                    n = evaluate(feats, y, known, rule["method"], params)
                    rows.append(dict(base, rule=name, **n, **rates(n)))
                    if cond.get("sweep"):
                        for p in points[name]:
                            sweep.append(dict(base, rule=name, params=json.dumps(p),
                                              **rates(evaluate(feats, y, known, rule["method"], p))))
        print(f"  seed {seed} done", flush=True)
    return rows, sweep, why


def write_rejections(path, why):
    """Mean over seeds of the rejection breakdown per condition and list size."""
    keys = sorted({k for r in why for k in r} - {"cond", "seed", "n_known", "bank_size"})
    out = []
    for combo in sorted({(r["cond"], r["n_known"]) for r in why}):
        sel = [r for r in why if (r["cond"], r["n_known"]) == combo]
        out.append(dict(cond=combo[0], n_known=combo[1], **{k: float(np.mean([r.get(k, 0.0) for r in sel])) for k in keys}))
    write_csv(path, out)


def aggregate(rows, keys):
    """Mean and std over seeds for every combination of keys."""
    out = []
    for combo in sorted({tuple(r[k] for k in keys) for r in rows}):
        sel = [r for r in rows if tuple(r[k] for k in keys) == combo]
        d = dict(zip(keys, combo))
        for m in METRICS + ["bank_size"]:
            v = np.array([r[m] for r in sel])
            d[m], d[m + "_std"] = float(v.mean()), float(v.std())
        out.append(d)
    return out


def pareto(rows):
    """Sweep points not beaten on both held-out left unknown and known correct."""
    out, best = [], -1
    for r in sorted(rows, key=lambda r: (-r["novel_unknown"], -r["known_correct"])):
        if r["known_correct"] > best:
            out.append(r)
            best = r["known_correct"]
    return out


def matched(agg_sweep, cond, rule, n_known, min_novel_unknown):
    """Best known-correct point of a rule's sweep that leaves >= min_novel_unknown of held-out crops unknown."""
    ok = [r for r in agg_sweep if r["cond"] == cond and r["rule"] == rule and r["n_known"] == n_known
          and r["novel_unknown"] >= min_novel_unknown]
    return max(ok, key=lambda r: r["known_correct"]) if ok else None


# ----------------------------------------------------------------------------- plots
OUTCOMES = (("known_correct", "correct class", "#2e7d32"), ("known_wrong", "wrong class", "#c62828"),
            ("known_unknown", "left unknown", "#bdbdbd"))


def plot(out_dir, agg, agg_sweep, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks, rules, pc = cfg["n_known"], list(cfg["rules"]), cfg["plots"]
    get = {(r["cond"], r["rule"], r["n_known"]): r for r in agg}
    conds = {c["name"]: c for c in cfg["conditions"]}

    def stacked(ax, groups, title):
        """Stacked known-crop outcomes (left) for (label, row-getter) groups at each list size."""
        w = 0.8 / len(groups)
        xs = np.arange(len(ks))
        for gi, (lab, row) in enumerate(groups):
            x = xs + (gi - (len(groups) - 1) / 2) * w
            bottom = np.zeros(len(ks))
            for m, mlab, col in OUTCOMES:
                v = np.array([100 * row(k)[m] for k in ks])
                ax.bar(x, v, w * 0.9, bottom=bottom, color=col, edgecolor="white", label=mlab if gi == 0 else None)
                bottom += v
            for xi, k in zip(x, ks):
                ax.text(xi, 101, lab, ha="center", va="bottom", fontsize=6, rotation=90)
        ax.set(xticks=xs, xticklabels=ks, ylim=(0, 125), xlabel="known classes", ylabel="known-class test crops (%)",
               title=title)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

    def heldout(ax, groups, title):
        w = 0.8 / len(groups)
        xs = np.arange(len(ks))
        for gi, (lab, row) in enumerate(groups):
            x = xs + (gi - (len(groups) - 1) / 2) * w
            ax.bar(x, [100 * row(k)["novel_unknown"] for k in ks], w * 0.9,
                   yerr=[100 * row(k)["novel_unknown_std"] for k in ks], capsize=2, label=lab)
        ax.set(xticks=xs, xticklabels=ks, ylim=(0, 105), xlabel="known classes",
               ylabel="held-out test crops left unknown (%)", title=title)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

    # 1. All rules at the main condition
    main = pc["main_cond"]
    groups = [(r, lambda k, r=r: get[main, r, k]) for r in rules]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    stacked(ax[0], groups, f"Known objects ({main})")
    heldout(ax[1], groups, f"Held-out objects ({cfg['n_novel']} classes)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "coco_vs_classes.png"), dpi=150)
    plt.close(fig)

    # 2. Correct class vs exemplars per class (clean labels, no cleaning), one panel per list size
    plain = sorted((c for c in cfg["conditions"] if not c["noise"] and not c["clean"]), key=lambda c: c["n_ex"])
    exs = [c["n_ex"] for c in plain]
    fig, axes = plt.subplots(1, len(ks), figsize=(4.6 * len(ks), 4.2), sharey=True)
    for ax, k in zip(axes, ks):
        for rule in rules:
            r = [get[c["name"], rule, k] for c in plain]
            ax.errorbar(exs, [100 * a["known_correct"] for a in r], [100 * a["known_correct_std"] for a in r],
                        marker="o", capsize=3, label=rule)
        ax.set(xscale="log", xticks=exs, xticklabels=exs, xlabel="exemplars per class", title=f"{k} known classes")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("known crops given the correct class (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "coco_vs_exemplars.png"), dpi=150)
    plt.close(fig)

    # 3. Label noise and cleaning for the main rule
    rule = pc["main_rule"]
    groups = [(c, lambda k, c=c: get[c, rule, k]) for c in pc["noise_conds"]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    stacked(ax[0], groups, f"Known objects ({rule})")
    heldout(ax[1], groups, "Held-out objects")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "coco_noise_cleaning.png"), dpi=150)
    plt.close(fig)

    # 4. Trade-off curves (Pareto front of each sweep), dots at the fixed parameters
    fig, axes = plt.subplots(1, len(ks), figsize=(4.8 * len(ks), 4.4), sharey=True)
    for ax, k in zip(axes, ks):
        for cond, rule in pc["tradeoff"]:
            pr = pareto([r for r in agg_sweep if r["cond"] == cond and r["rule"] == rule and r["n_known"] == k])
            l, = ax.plot([100 * r["novel_unknown"] for r in pr], [100 * r["known_correct"] for r in pr], "-",
                         label=f"{rule}, {cond}")
            d = get[cond, rule, k]
            ax.plot(100 * d["novel_unknown"], 100 * d["known_correct"], "o", color=l.get_color())
        ax.set(xlim=(80, 100.5), xlabel="held-out crops left unknown (%)", title=f"{k} known classes")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("known crops given the correct class (%)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Trade-off over each rule's thresholds (dots = fixed parameters)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "coco_tradeoff.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config", "coco_bench.yaml"))
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    out_dir = os.path.join(HERE, "output", "runs", f"{cfg['name']}_{datetime.datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(a.config, os.path.join(out_dir, "config.yaml"))

    data_dir = os.path.join(HERE, "output", "coco")
    os.makedirs(data_dir, exist_ok=True)
    tag = f"side{cfg['min_side']}_pool{cfg['n_pool']}_test{cfg['n_test']}_seed{cfg['split_seed']}"
    crops_path = os.path.join(data_dir, f"crops_{tag}.json")
    dc = cfg["distractors"]
    # the candidates depend only on the image split, not on the per-class crop counts
    dtag = (f"side{cfg['min_side']}_seed{cfg['split_seed']}_min{dc['min_per_name']}_per{dc['per_name']}"
            f"_iou{dc['max_iou_coco']}_cos{dc['text_cos']}")
    dcrops_path = os.path.join(data_dir, f"distractors_{dtag}.json")
    model = clip_model.MobileCLIP(fp16=True)
    coco = None
    if not os.path.exists(crops_path) or not os.path.exists(dcrops_path):
        coco = load_coco(cfg)
    if not os.path.exists(crops_path):
        json.dump(build_crops(cfg, coco), open(crops_path, "w"))
    if not os.path.exists(dcrops_path):
        json.dump(distractor_candidates(cfg, coco, model), open(dcrops_path, "w"))
    crops, dcrops = json.load(open(crops_path)), json.load(open(dcrops_path))
    margin = float(cfg.get("margin", 0.0))
    etag = f"pad{int(cfg['pad'])}" + (f"_margin{margin}" if margin else "")
    emb = embed(crops, model, cfg["pad"], os.path.join(data_dir, f"emb_{tag}_{etag}.npz"), margin)
    demb = embed(dcrops, model, cfg["pad"], os.path.join(data_dir, f"emb_distractors_{dtag}_{etag}.npz"), margin)
    bank, dnames = distractor_bank(dcrops, demb, crops, emb, dc["max_centroid_cos"])
    print(f"{len(crops)} crops ({sum(r['role'] == 'test' for r in crops)} test); distractor bank: {len(bank)} crops, "
          f"{len(dnames)} names")
    with open(os.path.join(out_dir, "distractor_names.txt"), "w") as f:
        f.write("\n".join(dnames))
    names = np.array([r["name"] for r in dcrops])
    np.savez(os.path.join(data_dir, f"distractor_bank_{etag}.npz" if margin else "distractor_bank.npz"), emb=bank, names=names[np.isin(names, dnames)])
    d_score = image_scores(emb, bank[None], cfg["k"])[:, 0]  # every crop's score against the bank

    emb_flip = None
    if cfg.get("mirror_bank"):  # banks also hold each exemplar's left-right mirror
        emb_flip = embed(crops, model, cfg["pad"], os.path.join(data_dir, f"emb_{tag}_{etag}_mirror.npz"), margin, True)
    rows, sweep, why = run(cfg, crops, emb, model, d_score, emb_flip)
    if why:
        write_rejections(os.path.join(out_dir, "rejections.csv"), why)
    agg = aggregate(rows, ["cond", "rule", "n_known"])
    agg_sweep = aggregate(sweep, ["cond", "rule", "n_known", "params"])
    write_csv(os.path.join(out_dir, "runs.csv"), rows)
    write_csv(os.path.join(out_dir, "results.csv"), agg)
    write_csv(os.path.join(out_dir, "sweep.csv"), agg_sweep)
    plot(out_dir, agg, agg_sweep, cfg)
    for r in agg:
        print(f"{r['cond']:18s} {r['rule']:11s} known={r['n_known']:3d} bank={r['bank_size']:5.1f} | "
              f"known: correct {100 * r['known_correct']:5.1f}% "
              f"wrong {100 * r['known_wrong']:4.1f}% unknown {100 * r['known_unknown']:5.1f}% | "
              f"held-out left unknown {100 * r['novel_unknown']:5.1f}% (+-{100 * r['novel_unknown_std']:.1f})")
    swept = [c["name"] for c in cfg["conditions"] if c.get("sweep")]
    for target in cfg["report"]["min_novel_unknown"]:
        for cond in swept:
            for k in cfg["n_known"]:
                line = []
                for rule in cfg["rules"]:
                    b = matched(agg_sweep, cond, rule, k, target)
                    line.append(f"{rule} {100 * b['known_correct']:.1f}% (wrong {100 * b['known_wrong']:.1f}%)"
                                if b else f"{rule} -")
                print(f"held-out unknown >= {100 * target:.0f}%, {cond}, {k} known: " + " | ".join(line))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
