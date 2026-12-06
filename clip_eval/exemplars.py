"""Image exemplars for the CLIP stage (proposal Sec. 3.1-3.6, methods 1, 4 and 5).

Each class-list entry keeps a text embedding and a bank of image embeddings of crops the LLM
labeled with that name. A crop is scored against both, and a rule decides accept vs forward:

  text         the robot's rule: ratio of the top-2 text scores > thr (paper Eq. 2)
  image        best image score > tau and margin to the next entry > delta
  image_agree  as image, and the text top-1 must be the same entry
  *_pc         per-class tau: each entry's threshold is a quantile q of its own exemplars'
               leave-one-out scores, clipped to [lo, hi] (see class_tau)
  distractors  optional for the image rules (params "d_delta"): a fixed bank of generic object
               crops; the best entry must also beat the bank's score by d_delta, so an object
               that looks more like "something else" than like any known class is forwarded.
               Methods ending in _d use it. In the replay a distractor name stops counting
               once a list entry matches it (Memory._mask_distractors).
  fused        logistic regression on image + text features -> P(top entry is right) > thr,
               trained on the other session (2-fold by session, so no frame leakage)

Online replay: frames in logged order, empty memory at the start. Every forwarded crop is
answered by the "LLM" after its frame and becomes an exemplar of the returned name (merged
with clip_names.find_merge, as on the robot). The LLM is either
  clean   the verified label, or
  noisy   the name Gemini actually logged, right or wrong ("unknown" adds nothing).
Correctness is always scored against the verified label.

Static LOCO: memory holds every class but C (clean labels); C's crops should be forwarded.
This gives the novel-accept rate of every threshold point.

Usage: python exemplars.py [--config config/exemplars.yaml]
"""
import argparse
import datetime
import json
import os
import shutil

import numpy as np
import yaml

import clip_model
from clip_names import find_merge
from replay import (HERE, build_entries, deep_update, load_manifest, load_synonyms, merge_target, norm,
                    oracle_name, write_csv)
from rules import ratio_stat

EMB_DIM = 512
NO_IMG = -1.0    # image score of an entry with no exemplars (real crop cosines are > 0.3)
PHI_CLIP = 5.0   # ratio_stat returns inf when the runner-up score is <= 0
FEATS = ["a1", "a_margin", "has_img", "phi", "t_margin", "agree"]  # fused-model inputs
DETAIL = ("final_list", "bank_sizes", "per_class_resolved")        # kept in summary, not in the CSV


# ----------------------------------------------------------------------------- memory
class Memory:
    """The robot's class list plus one exemplar bank per entry.

    ``canon`` (verified class of each entry) is only used for scoring, never for decisions.
    """

    def __init__(self, model, cfg):
        self.model = model
        self.template = cfg["text"]["template"]
        self.merge = cfg["merge"]
        ex = cfg["exemplars"]
        self.n_max, self.k, self.novelty = ex["n_max"], ex["k"], ex.get("novelty")
        self.names, self.canon, self.banks, self.loo = [], [], [], []
        self.T = np.zeros((0, EMB_DIM), np.float32)
        self.D = None
        if cfg.get("distractors"):
            dc = cfg["distractors"]
            bank = np.load(os.path.join(HERE, dc["bank"]))
            self.D, rows = bank["emb"], bank["names"]
            self.d_names = sorted(set(rows))
            self.d_row = np.array([self.d_names.index(n) for n in rows])  # name index of each bank row
            mean = np.stack([self.D[self.d_row == i].mean(0) for i in range(len(self.d_names))])
            self.d_mean = mean / np.linalg.norm(mean, axis=1, keepdims=True)
            self.d_text = model.encode_text(self.d_names)
            self.d_text_cos, self.d_mean_cos = dc["mask_text_cos"], dc["mask_mean_cos"]
            self.d_active = np.ones(len(self.d_names), bool)

    def add_name(self, name, canonical):
        """Entry index for an LLM name: an existing entry (same name or merged) or a new one."""
        if name in self.names:
            return self.names.index(name)
        j = merge_target(self.model, name, self.names, self.merge)
        if j is not None:
            return j
        self.names.append(name)
        self.canon.append(canonical)
        self.banks.append(np.zeros((0, EMB_DIM), np.float32))
        self.loo.append(np.zeros(0, np.float32))
        self.T = self.model.encode_text([self.template.format(n) for n in self.names])
        if self.D is not None:  # distractor names that are this class by name
            cos = self.d_text @ self.model.encode_text([name])[0]
            self._mask_distractors([find_merge(d, [name]) is not None or c >= self.d_text_cos
                                    for d, c in zip(self.d_names, cos)])
        return len(self.names) - 1

    def add_exemplar(self, j, x):
        b = self.banks[j]
        if self.novelty is not None and len(b) and (b @ x).max() >= self.novelty:
            return  # near-duplicate of an exemplar already in the bank
        b = np.vstack([b, x[None]])
        if len(b) > self.n_max:  # evict the exemplar most similar to another one (keeps diversity)
            S = b @ b.T
            np.fill_diagonal(S, -1)
            b = np.delete(b, S.max(1).argmax(), axis=0)
        self.banks[j] = b
        self.loo[j] = loo_scores(b, self.k)
        if self.D is not None:  # distractor names whose crops look like this class
            m = b.mean(0)
            self._mask_distractors(self.d_mean @ (m / np.linalg.norm(m)) >= self.d_mean_cos)

    def _mask_distractors(self, hit):
        self.d_active &= ~np.asarray(hit, bool)

    def distractor_score(self, x):
        """Image score of x against the still-active distractor crops (None without a bank)."""
        if self.D is None:
            return None
        c = self.D[self.d_active[self.d_row]] @ x
        k = min(self.k, len(c))
        return float(np.partition(c, -k)[-k:].mean()) if k else NO_IMG

    def scores(self, x):
        """Text cosines t and image scores a (mean of the top-k exemplar cosines) per entry."""
        a = np.full(len(self.names), NO_IMG, np.float32)
        for j, b in enumerate(self.banks):
            if len(b):
                k = min(self.k, len(b))
                a[j] = np.partition(b @ x, -k)[-k:].mean()
        return self.T @ x, a


def loo_scores(bank, k):
    """Leave-one-out image score of each exemplar against the rest of its bank, computed like a
    test crop's score (mean of the top-k cosines). Empty for banks with < 2 exemplars."""
    if len(bank) < 2:
        return np.zeros(0, np.float32)
    S = bank @ bank.T
    np.fill_diagonal(S, -np.inf)
    k = min(k, len(bank) - 1)
    return np.partition(S, -k, axis=1)[:, -k:].mean(1)


def class_tau(loo, p):
    """Per-class image threshold: quantile q of the class's leave-one-out scores, clipped to
    [lo, hi]. A class whose own exemplars look alike gets a high bar, a varied class a lower
    one. Falls back to the global p["tau"] while the bank has < 2 exemplars."""
    if loo is None or not len(loo):
        return p["tau"]
    return float(np.clip(np.quantile(loo, p["q"]), p["lo"], p["hi"]))


# ----------------------------------------------------------------------------- decision
def features(t, a, loo=None, d=None):
    """Everything the rules need for one crop. ``pred`` is the entry the crop would get:
    the image top-1 once any entry has exemplars, else the text top-1. ``loo`` (per-entry
    leave-one-out scores) is only needed for the per-class rules, ``d`` (image score against
    the distractor bank) only for rules with "d_delta"."""
    text_top, phi = ratio_stat(t)
    f = dict(n=len(t), text_top=int(text_top), phi=float(min(phi, PHI_CLIP)), n_img=int((a > NO_IMG).sum()),
             img_top=-1, a1=0.0, a_margin=0.0)
    if f["n_img"]:
        order = np.argsort(-a)
        a2 = a[order[1]] if f["n_img"] > 1 else 0.0
        f.update(img_top=int(order[0]), a1=float(a[order[0]]), a_margin=float(a[order[0]] - a2))
    f["pred"] = f["img_top"] if f["n_img"] else f["text_top"]
    rest = np.delete(t, f["pred"])
    f["t_margin"] = float(100 * (t[f["pred"]] - rest.max())) if len(rest) else 0.0  # text support for pred
    f["agree"] = int(f["img_top"] == f["text_top"])
    f["loo_top"] = loo[f["img_top"]] if loo is not None and f["n_img"] else None
    f["d"] = d
    return f


def fvec(f):
    return [f["a1"], f["a_margin"], float(f["n_img"] > 0), f["phi"], f["t_margin"], f["agree"]]


def fused_prob(lrs, session, f):
    """P(pred is right) from the model trained on the other session."""
    return float(lrs[session].predict_proba([fvec(f)])[0, 1]) if f["n"] >= 2 else 0.0


def decide(f, method, p):
    """(accept, entry) for one crop. Like the robot, nothing is accepted with < 2 entries."""
    if f["n"] < 2:
        return False, f["pred"]
    if method == "text":
        return f["phi"] > p["thr"], f["text_top"]
    if method == "fused":
        return f["prob"] > p["thr"], f["pred"]
    if f["n_img"] < 2:  # image rules need a runner-up bank
        return False, f["pred"]
    tau = class_tau(f["loo_top"], p) if "_pc" in method else p["tau"]
    ok = f["a1"] > tau and f["a_margin"] > p["delta"]
    if "d_delta" in p:  # must also beat the distractor bank
        ok = ok and f["a1"] - f["d"] > p["d_delta"]
    if method.startswith("image_agree"):
        ok = ok and f["agree"] == 1
    return ok, f["img_top"]


def param_grid(method, g):
    """Sweep points: numpy arange specs for thr/delta, lists for tau and the per-class q/lo."""
    if method in ("text", "fused"):
        return [dict(thr=round(float(t), 4)) for t in np.arange(*g[method])]
    if "_pc" in method:
        pc = g["per_class"]
        pts = [dict(q=float(q), lo=float(lo), hi=float(pc["hi"]), tau=float(pc["fallback_tau"]), delta=float(d))
               for q in pc["q"] for lo in pc["lo"] for d in pc["delta"]]
    else:
        pts = [dict(tau=float(tau), delta=round(float(d), 4)) for tau in g["tau"] for d in np.arange(*g["delta"])]
    if method.endswith("_d"):
        pts = [dict(p, d_delta=float(dd)) for p in pts for dd in g["d_delta"]]
    return pts


# ----------------------------------------------------------------------------- online replay
class Labels:
    """The simulated LLM and the name -> verified-class mapping used for scoring."""

    def __init__(self, syn, canon_names, mode):
        self.syn, self.canon_names, self.mode = syn, canon_names, mode
        self.inv = {v: k for k, v in canon_names.items()}

    def answer(self, r):
        """Name the LLM returns for a forwarded crop, or None (nothing is added to memory)."""
        if self.mode == "clean":
            return None if r["dropped"] else oracle_name(r, self.syn, "aliases", self.canon_names)
        n = norm(r["raw_name"])
        return None if n in ("", "unknown") else n

    def canonical(self, name):
        return None if name is None else self.inv.get(name, self.syn.get(name, name))


def frames_of(stream):
    """Group a frame-ordered crop stream into [(session, frame), [crops]]."""
    frames = []
    for r in stream:
        key = (r["session"], r["frame"])
        if not frames or frames[-1][0] != key:
            frames.append((key, []))
        frames[-1][1].append(r)
    return frames


def outcome(r, accepted_class, mem):
    if r["dropped"]:
        return "accepted_junk"
    if r["verified"] not in mem.canon:
        return "accepted_novel"  # class not in memory yet
    return "accepted_correct" if accepted_class == r["verified"] else "accepted_wrong_class"


def online(frames, emb_of, model, cfg, labels, method=None, params=None, lrs=None, collect=False):
    """Replay all frames with one rule and parameter point; returns the stats dict.

    collect=True forwards every crop and returns the fused model's training records instead.
    """
    mem = Memory(model, cfg)
    st = dict.fromkeys(["crops", "junk", "forwarded", "llm_wrong", "frames_with_query", "accepted_correct",
                        "accepted_wrong_class", "accepted_novel", "accepted_junk"], 0)
    st["frames"] = len(frames)
    per_cls, records = {}, []
    grow = cfg["exemplars"]["grow_from_accepts"]
    for _, crops in frames:
        pending = []  # (name or None, entry or None, embedding), applied after the frame
        n_fwd = st["forwarded"]
        for r in crops:
            x = emb_of[r["crop_id"]]
            st["crops"] += 1
            st["junk"] += r["dropped"]
            accept = False
            if mem.names:
                f = features(*mem.scores(x), mem.loo, mem.distractor_score(x))
                if collect:
                    if f["n"] >= 2:
                        y = not r["dropped"] and mem.canon[f["pred"]] == r["verified"]
                        records.append(dict(session=r["session"], x=fvec(f), y=int(y)))
                else:
                    if method == "fused":
                        f["prob"] = fused_prob(lrs, r["session"], f)
                    accept, j = decide(f, method, params)
            cls = per_cls.setdefault(r["verified"], [0, 0])  # [crops, accepted]
            cls[0] += 1
            if accept:
                cls[1] += 1
                st[outcome(r, mem.canon[j], mem)] += 1
                if grow:
                    pending.append((None, j, x))
            else:
                st["forwarded"] += 1
                name = labels.answer(r)
                st["llm_wrong"] += labels.canonical(name) != (None if r["dropped"] else r["verified"])
                if name is not None:
                    pending.append((name, None, x))
        st["frames_with_query"] += st["forwarded"] > n_fwd
        for name, j, x in pending:
            if j is None:
                j = mem.add_name(name, labels.canonical(name))
            mem.add_exemplar(j, x)
    if collect:
        return records

    acc = st["crops"] - st["forwarded"]
    errs = acc - st["accepted_correct"]
    st.update(
        resolved_without_llm=acc / st["crops"],
        error_among_accepted=errs / acc if acc else 0.0,
        frame_query_rate=st["frames_with_query"] / st["frames"],
        # every crop ends with a label from CLIP or the LLM: fraction of crops labeled wrong
        end_to_end_error=(errs + st["llm_wrong"]) / st["crops"],
        llm_error_on_forwarded=st["llm_wrong"] / st["forwarded"] if st["forwarded"] else 0.0,
        final_list=list(mem.names),
        bank_sizes=[len(b) for b in mem.banks],
        per_class_resolved={c: v[1] / v[0] for c, v in per_cls.items()},
    )
    st["macro_resolved_objects"] = float(np.mean(
        [v for c, v in st["per_class_resolved"].items() if c not in cfg["junk_labels"]]))
    return st


def fit_fused(records, cfg):
    """One logistic regression per session, trained on the other session's records."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lrs, info = {}, {}
    for s in sorted({r["session"] for r in records}):
        tr = [r for r in records if r["session"] != s]
        X, y = np.array([r["x"] for r in tr]), np.array([r["y"] for r in tr])
        lrs[s] = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["fused"]["C"], max_iter=1000)).fit(X, y)
        lr = lrs[s][-1]
        info[s] = dict(n_train=len(tr), pos_rate=float(y.mean()), intercept=float(lr.intercept_[0]),
                       coef=dict(zip(FEATS, map(float, lr.coef_[0]))))
    return lrs, info


# ----------------------------------------------------------------------------- static LOCO
def loco_features(objects, emb_of, model, cfg, canon_names, pool, lrs):
    """Features of each object crop against a memory holding every class except its own."""
    out = []
    for c in pool:
        mem = Memory(model, cfg)
        others = [r for r in objects if r["verified"] != c]
        # shuffled so that bank eviction does not depend on the logged frame order
        for i in np.random.RandomState(0).permutation(len(others)):
            r = others[i]
            mem.add_exemplar(mem.add_name(canon_names[r["verified"]], r["verified"]), emb_of[r["crop_id"]])
        for r in objects:
            if r["verified"] == c:
                x = emb_of[r["crop_id"]]
                f = features(*mem.scores(x), mem.loo, mem.distractor_score(x))
                f.update(cls=c, prob=fused_prob(lrs, r["session"], f) if lrs else 0.0)
                out.append(f)
    return out


def loco_rate(feats, method, p):
    """Novel-accept rate over crops and averaged over classes."""
    acc = np.array([decide(f, method, p)[0] for f in feats])
    cls = np.array([f["cls"] for f in feats])
    return float(acc.mean()), float(np.mean([acc[cls == c].mean() for c in np.unique(cls)]))


# ----------------------------------------------------------------------------- run
def run_variant(cfg, rows, syn, model):
    e = cfg["embedding"]
    use = [r for r in rows if cfg["include_osod_known"] or not r["osod_known"]]
    ids, emb = clip_model.image_embeddings(use, model=model, margin=e["margin"], pad=e["pad"], flip=e["flip"],
                                           fp16=e["fp16"])
    emb_of = dict(zip(map(int, ids), emb))
    objects = [r for r in use if not r["dropped"]]
    junk = [r for r in use if r["dropped"] and r["verified"] in cfg["junk_labels"]]
    pool = sorted({r["verified"] for r in objects})
    canon_names = {c: n for n, c in build_entries(pool, objects, syn, "canonical")}
    labels = Labels(syn, canon_names, cfg["label_mode"])
    order = cfg["session_order"]
    frames = frames_of(sorted(objects + junk, key=lambda r: (order.index(r["session"]), r["frame"], r["box_idx"])))

    lrs = lr_info = None
    if "fused" in cfg["methods"]:
        lrs, lr_info = fit_fused(online(frames, emb_of, model, cfg, labels, collect=True), cfg)
    loco = loco_features(objects, emb_of, model, cfg, canon_names, pool, lrs)

    sweep = []
    for method in cfg["methods"]:
        for p in param_grid(method, cfg["grid"]):
            nov, nov_macro = loco_rate(loco, method, p)
            sweep.append(dict(variant=cfg["name"], label_mode=cfg["label_mode"], method=method, params=json.dumps(p),
                              loco_novel_accept=nov, loco_novel_accept_macro=nov_macro,
                              **online(frames, emb_of, model, cfg, labels, method, p, lrs)))
    return sweep, lr_info


def best_at(sweep, method, max_err, max_novel):
    """Point with the most crops resolved within the error and LOCO novel-accept caps."""
    ok = [r for r in sweep if r["method"] == method and r["error_among_accepted"] <= max_err
          and r["loco_novel_accept"] <= max_novel]
    return max(ok, key=lambda r: (r["resolved_without_llm"], -r["error_among_accepted"])) if ok else None


def pareto(rows, err_key):
    """Points not beaten on both err_key (lower) and resolved_without_llm (higher)."""
    out, best = [], -1
    for r in sorted(rows, key=lambda r: (r[err_key], -r["resolved_without_llm"])):
        if r["resolved_without_llm"] > best:
            out.append(r)
            best = r["resolved_without_llm"]
    return out


def plot(out_dir, sweep, variants):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = [("exemplar_curves.png", "error_among_accepted", "errors among accepted crops (%)", (0, 15)),
            ("exemplar_end_to_end.png", "end_to_end_error", "crops with a wrong final label, CLIP or LLM (%)", None)]
    for fname, err_key, xlabel, xlim in figs:
        fig, axes = plt.subplots(1, len(variants), figsize=(6.2 * len(variants), 4.8), squeeze=False)
        for ax, v in zip(axes[0], variants):
            for m in v["methods"]:
                pr = pareto([r for r in sweep if r["variant"] == v["name"] and r["method"] == m], err_key)
                ax.plot([100 * r[err_key] for r in pr], [100 * r["resolved_without_llm"] for r in pr],
                        "-o", ms=2.5, label=m)
            ax.set(xlim=xlim, ylim=(0, 100), xlabel=xlabel, ylabel="crops resolved without the LLM (%)",
                   title=f"{v['name']} (LLM labels: {v['label_mode']})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config", "exemplars.yaml"))
    a = ap.parse_args()
    with open(a.config) as f:
        full = yaml.safe_load(f)
    base = full["defaults"]
    out_dir = os.path.join(HERE, "output", "runs", f"{full['name']}_{datetime.datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(a.config, os.path.join(out_dir, "config.yaml"))
    rows = load_manifest(os.path.join(HERE, base["manifest"]))
    syn = load_synonyms(os.path.join(HERE, base["synonyms"]))
    model = clip_model.MobileCLIP(fp16=base["embedding"]["fp16"])

    variants = [deep_update(base, v) for v in full["variants"]]
    rep = full["report"]
    allsweep, summary = [], []
    for v in variants:
        sweep, lr_info = run_variant(v, rows, syn, model)
        allsweep += sweep
        for m in v["methods"]:
            for max_err in rep["max_err"]:
                b = best_at(sweep, m, max_err, rep["max_novel"])
                summary.append(dict(variant=v["name"], method=m, max_err=max_err, best=b))
                tag = f"[{v['name']}] {m:12s} err<={max_err:.2f}:"
                if b is None:
                    print(tag, "no operating point")
                    continue
                print(tag, f"resolved={b['resolved_without_llm']:.3f} macro={b['macro_resolved_objects']:.3f} "
                      f"err={b['error_among_accepted']:.3f} (wrong {b['accepted_wrong_class']}, "
                      f"novel {b['accepted_novel']}, junk {b['accepted_junk']}) loco_novel={b['loco_novel_accept']:.3f} "
                      f"e2e={b['end_to_end_error']:.3f} llm_err_fwd={b['llm_error_on_forwarded']:.3f} {b['params']}")
        if lr_info:
            summary.append(dict(variant=v["name"], fused_models=lr_info))
    write_csv(os.path.join(out_dir, "sweep.csv"), [{k: v for k, v in r.items() if k not in DETAIL} for r in allsweep])
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    plot(out_dir, allsweep, variants)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
