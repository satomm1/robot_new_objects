"""Offline replay of the CLIP stage on logged robot crops.

Two protocols, both driven by one YAML config (see config/baseline.yaml):

static  Fixed class list built from every class in the verified set.
        - known: each object crop scored against the full list (should be accepted, correctly)
        - novel: leave-one-class-out; the crop's own class is removed (should be forwarded)
        - junk:  background / sliver crops (should be forwarded)
online  Frames replayed in logged order. The list starts empty (or seeded), a forwarded
        object crop is "answered by the LLM" (oracle = verified label, spelled as the LLM
        spelled it in alias mode) and its name is added after the frame, up to `cap` names.

Each variant is swept over thresholds; the configured threshold is the operating point.
Outputs go to output/runs/<config name>_<timestamp>/.

Usage:
    python clip_eval/replay.py --config clip_eval/config/baseline.yaml
"""
import argparse
import copy
import csv
import datetime
import json
import os
import shutil

import numpy as np
import yaml

import clip_model
from rules import RULES
from clip_names import find_merge  # same file as the robot's src/clip_names

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- data
def load_manifest(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("crop_id", "frame", "box_idx", "x1", "y1", "x2", "y2", "osod_known", "dropped"):
            r[k] = int(r[k])
    return rows


def load_synonyms(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    syn = {}
    for canon, aliases in cfg["canonical"].items():
        syn[canon] = canon
        for a in aliases or []:
            syn[a] = canon
    return syn


def norm(s):
    return s.strip().lower().replace("_", " ")


def merge_target(model, name, names, merge_cfg):
    """Index of the list entry that ``name`` should be merged into, or None (add it as new).

    merge_cfg: {enabled, cos}. ``cos`` turns on the text-cosine fallback of find_merge (bare
    names, as the robot tokenizes them); null uses the name rules only.
    """
    if not merge_cfg.get("enabled") or not names:
        return None
    thr = merge_cfg.get("cos")
    if thr is None:
        return find_merge(name, names)
    cos = (model.encode_text([name]) @ model.encode_text(names).T)[0]
    return find_merge(name, names, cos, thr)


def deep_update(base, upd):
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# ----------------------------------------------------------------------------- class list
def build_entries(pool, rows, syn, mode):
    """List entries (name, class) for the static test.

    canonical: one entry per class.
    aliases:   every distinct logged name whose canonical form is in the pool
               (e.g. both 'cone' and 'traffic cone'), as the robot would accumulate them.
    """
    if mode == "canonical":
        # One entry per class, spelled the way the LLM most often spelled it on crops of
        # that class (perfect synonym merging); classes it never named correctly keep
        # the canonical key.
        votes = {}
        for r in rows:
            n = norm(r["raw_name"])
            if syn.get(n, n) == r["verified"]:
                votes.setdefault(r["verified"], {}).setdefault(n, 0)
                votes[r["verified"]][n] += 1
        return [(max(votes[c], key=votes[c].get) if c in votes else c, c) for c in pool]
    seen = {}
    for r in rows:
        n = norm(r["raw_name"])
        c = syn.get(n, n)
        if c in pool and n not in seen:
            seen[n] = c
    for c in pool:  # classes the LLM never named correctly in the logs
        if c not in seen.values():
            seen[c] = c
    return sorted(seen.items(), key=lambda x: (pool.index(x[1]), x[0]))


def oracle_name(r, syn, mode, canon_names=None):
    """Name the 'LLM' returns for a forwarded crop."""
    n = norm(r["raw_name"])
    display = canon_names.get(r["verified"], r["verified"]) if canon_names else r["verified"]
    if mode == "canonical":
        return display
    return n if syn.get(n, n) == r["verified"] else display


# ----------------------------------------------------------------------------- static protocol
def static_stats(X, T, groups, labels, ncls, rule, distinct):
    """Per-crop (top_group, stat) for known (full list) and novel (own class removed)."""
    fn = RULES[rule]
    cos = X @ T.T
    known_top, known_stat, novel_top, novel_stat = [], [], [], []
    for i in range(len(X)):
        t, s = fn(cos[i], groups, distinct)
        known_top.append(groups[t]); known_stat.append(s)
        if labels[i] >= 0:
            keep = groups != labels[i]
            if keep.sum() >= 2:
                t2, s2 = fn(cos[i][keep], groups[keep], distinct)
                novel_top.append(groups[keep][t2]); novel_stat.append(s2)
            else:
                novel_top.append(-2); novel_stat.append(-np.inf)
        else:
            novel_top.append(-2); novel_stat.append(-np.inf)
    return (np.array(known_top), np.array(known_stat), np.array(novel_top), np.array(novel_stat), cos)


def static_metrics(thr, labels, is_junk, ktop, kstat, nstat, ncls):
    obj = ~is_junk
    acc = kstat > thr
    correct = ktop == labels
    m = {}
    n_obj = obj.sum()
    m["known_accept"] = float(acc[obj].mean())
    na = (acc & obj).sum()
    m["known_wrong_among_accepted"] = float((acc & obj & ~correct).sum() / na) if na else 0.0
    m["known_correct_accept"] = float((acc & obj & correct).sum() / n_obj)
    m["novel_accept"] = float((nstat[obj] > thr).mean())
    m["junk_accept"] = float(acc[is_junk].mean()) if is_junk.any() else float("nan")
    # macro over classes
    ka, kw, nv = [], [], []
    for c in range(ncls):
        sel = obj & (labels == c)
        if not sel.any():
            continue
        ka.append(acc[sel].mean())
        a = (acc & sel).sum()
        kw.append(((acc & sel & ~correct).sum() / a) if a else 0.0)
        nv.append((nstat[sel] > thr).mean())
    m["macro_known_accept"] = float(np.mean(ka))
    m["macro_known_wrong_among_accepted"] = float(np.mean(kw))
    m["macro_novel_accept"] = float(np.mean(nv))
    return m


# ----------------------------------------------------------------------------- online protocol
def online_replay(stream, emb_of, model, syn, cfg, thresholds, canon_names=None):
    """Replay frames in order; returns metrics per threshold."""
    ocfg = cfg["online"]
    tmpl = cfg["text"]["template"]
    mode = cfg["text"]["list_mode"]
    fn = RULES[cfg["rule"]["name"]]
    distinct = cfg["rule"].get("distinct_groups", False)
    results = []
    frames = []
    for r in stream:
        key = (r["session"], r["frame"])
        if not frames or frames[-1][0] != key:
            frames.append((key, []))
        frames[-1][1].append(r)
    for thr in thresholds:
        names = [norm(n) for n in ocfg.get("seed", [])]
        merge = ocfg.get("merge") or {}
        merges = []
        canon = [syn.get(n, n) for n in names]
        name_to_class = {v: k for k, v in (canon_names or {}).items()}
        st = dict(crops=0, objects=0, junk=0, forwarded=0, frames_with_query=0, frames=len(frames),
                  accepted_correct=0, accepted_wrong_class=0, accepted_novel=0, accepted_junk=0)
        for _, crops in frames:
            pending, fq = [], False
            T = model.encode_text([tmpl.format(n) for n in names]) if names else None
            groups = np.array(canon)
            for r in crops:
                st["crops"] += 1
                junk = r["dropped"] == 1
                st["junk" if junk else "objects"] += 1
                accept = False
                if len(names) >= cfg["min_entries"]:
                    t, s = fn(emb_of[r["crop_id"]] @ T.T, groups, distinct)
                    accept = s > thr
                if accept:
                    pred = canon[t]
                    if junk:
                        st["accepted_junk"] += 1
                    elif r["verified"] not in canon:
                        st["accepted_novel"] += 1
                    elif pred == r["verified"]:
                        st["accepted_correct"] += 1
                    else:
                        st["accepted_wrong_class"] += 1
                else:
                    st["forwarded"] += 1
                    fq = True
                    if not junk:
                        pending.append(oracle_name(r, syn, mode, canon_names))
            st["frames_with_query"] += int(fq)
            for n in pending:  # LLM answer arrives after the frame
                if n in names:
                    continue
                j = merge_target(model, n, names, merge)
                if j is not None:
                    merges.append((n, names[j]))
                    continue
                if len(names) < ocfg.get("cap", 10 ** 9):
                    names.append(n)
                    canon.append(name_to_class.get(n, syn.get(n, n)))
        acc = st["accepted_correct"] + st["accepted_wrong_class"] + st["accepted_novel"] + st["accepted_junk"]
        st["threshold"] = float(thr)
        st["resolved_without_llm"] = acc / st["crops"]
        st["frame_query_rate"] = st["frames_with_query"] / st["frames"]
        st["error_among_accepted"] = (acc - st["accepted_correct"]) / acc if acc else 0.0
        st["final_list"] = names
        st["merges"] = sorted(set(merges))
        results.append(st)
    return results


# ----------------------------------------------------------------------------- scaling test
def scaling_test(X, labels, is_junk, pool_entries, groups, model, cfg, extra_names, thr):
    scfg = cfg["scaling"]
    tmpl = cfg["text"]["template"]
    fn = RULES[cfg["rule"]["name"]]
    distinct = cfg["rule"].get("distinct_groups", False)
    T0 = model.encode_text([tmpl.format(n) for n, _ in pool_entries])
    # drop extra names that are synonyms of a pool class (text cosine or shared word)
    Te = model.encode_text([tmpl.format(n) for n in extra_names])
    pool_words = {w for n, _ in pool_entries for w in n.split()}
    sim = (Te @ T0.T).max(1)
    keep = [i for i, n in enumerate(extra_names)
            if sim[i] < scfg.get("synonym_cos", 0.85) and not (set(n.split()) & pool_words)]
    extra = [extra_names[i] for i in keep]
    Te = Te[keep]
    rng = np.random.default_rng(scfg.get("seed", 0))
    obj = ~is_junk
    out = []
    for K in scfg["sizes"]:
        if K > len(extra):
            continue
        for rep in range(scfg["repeats"] if K > 0 else 1):
            idx = rng.choice(len(extra), K, replace=False)
            T = np.concatenate([T0, Te[idx]])
            g = np.concatenate([groups, -np.ones(K, int) - 10])  # distractor groups never match
            cos = X @ T.T
            ka = kc = nv = 0
            for i in np.where(obj)[0]:
                t, s = fn(cos[i], g, distinct)
                if s > thr:
                    ka += 1
                    kc += int(g[t] == labels[i])
                k2 = g != labels[i]
                t2, s2 = fn(cos[i][k2], g[k2], distinct)
                nv += int(s2 > thr)
            n = obj.sum()
            out.append(dict(extra_names=K, repeat=rep, list_size=len(T), known_accept=ka / n,
                            known_correct_accept=kc / n, known_wrong_among_accepted=(ka - kc) / ka if ka else 0.0,
                            novel_accept=nv / n))
    return out, len(extra)


# ----------------------------------------------------------------------------- main
def run_variant(cfg, rows, syn, model, out_dir, extra_names):
    name = cfg["name"]
    e = cfg["embedding"]
    use = [r for r in rows if cfg["include_osod_known"] or not r["osod_known"]]
    ids, emb = clip_model.image_embeddings(use, model=model, margin=e["margin"], pad=e["pad"],
                                           flip=e["flip"], fp16=e["fp16"])
    emb_of = {int(i): v for i, v in zip(ids, emb)}

    objects = [r for r in use if not r["dropped"]]
    junk = [r for r in use if r["dropped"] and r["verified"] in cfg["junk_labels"]]
    pool = sorted({r["verified"] for r in objects})
    cid = {c: i for i, c in enumerate(pool)}
    entries = build_entries(pool, objects, syn, cfg["text"]["list_mode"])
    groups = np.array([cid[c] for _, c in entries])
    T = model.encode_text([cfg["text"]["template"].format(n) for n, _ in entries])

    test = objects + junk
    X = np.stack([emb_of[r["crop_id"]] for r in test])
    labels = np.array([cid[r["verified"]] if not r["dropped"] else -1 for r in test])
    is_junk = np.array([bool(r["dropped"]) for r in test])
    rule = cfg["rule"]["name"]
    distinct = cfg["rule"].get("distinct_groups", False)
    ktop, kstat, ntop, nstat, cos = static_stats(X, T, groups, labels, len(pool), rule, distinct)

    thr0 = cfg["rule"]["threshold"]
    res = dict(variant=name, pool=pool, entries=[n for n, _ in entries], n_objects=len(objects), n_junk=len(junk),
               class_counts={c: int((labels == cid[c]).sum()) for c in pool})
    res["static_at_threshold"] = static_metrics(thr0, labels, is_junk, ktop, kstat, nstat, len(pool))

    # error analysis
    obj = ~is_junk
    order = np.argsort(-cos, axis=1)
    top2_same = groups[order[:, 0]] == groups[order[:, 1]]
    res["error_analysis"] = dict(
        top2_same_class_frac=float(top2_same[obj].mean()),
        top2_same_class_rejected_frac=float((top2_same & obj & (kstat <= thr0)).sum() / max(1, (top2_same & obj).sum())),
        second_score_nonpositive=int((np.sort(cos, axis=1)[:, -2] <= 0).sum()),
        top1_correct_frac=float((ktop[obj] == labels[obj]).mean()),
        cos_top_mean=float(np.sort(cos, 1)[:, -1][obj].mean()),
        cos_second_mean=float(np.sort(cos, 1)[:, -2][obj].mean()),
    )
    per_class = []
    for c in pool:
        sel = obj & (labels == cid[c])
        acc = kstat > thr0
        a = (acc & sel).sum()
        wrong = acc & sel & (ktop != labels)
        preds = [pool[g] for g in ktop[wrong]]
        per_class.append(dict(variant=name, cls=c, n=int(sel.sum()), top1_correct=float((ktop[sel] == labels[sel]).mean()),
                              known_accept=float(acc[sel].mean()),
                              wrong_among_accepted=float(wrong.sum() / a) if a else 0.0,
                              novel_accept=float((nstat[sel] > thr0).mean()),
                              wrong_as=";".join(sorted(set(preds))),
                              median_stat=float(np.median(kstat[sel])),
                              top_runner_up=_most_common([entries[j][0] for j in order[sel, 1]])))
    # sweeps
    sweep = []
    for rname, thrs in cfg["sweep"].items():
        if rname != rule:
            continue
        for t in np.arange(*thrs):
            m = static_metrics(t, labels, is_junk, ktop, kstat, nstat, len(pool))
            sweep.append(dict(variant=name, rule=rule, threshold=round(float(t), 4), **m))

    stream = sorted(test, key=lambda r: (cfg["online"]["session_order"].index(r["session"]), r["frame"], r["box_idx"]))
    thr_list = [thr0] + [round(float(t), 4) for t in np.arange(*cfg["sweep"][rule])]
    canon_names = {c: n for n, c in build_entries(pool, objects, syn, "canonical")}
    online = online_replay(stream, emb_of, model, syn, cfg, thr_list, canon_names)
    res["online_at_threshold"] = online[0]

    scaling = []
    if cfg.get("scaling", {}).get("enabled"):
        scaling, n_extra = scaling_test(X, labels, is_junk, entries, groups, model, cfg, extra_names, thr0)
        res["scaling_extra_pool"] = n_extra
        for s in scaling:
            s["variant"] = name

    hist = dict(known_correct=kstat[obj & (ktop == labels)], known_wrong=kstat[obj & (ktop != labels)],
                novel=nstat[obj], junk=kstat[is_junk])
    return res, per_class, sweep, online[1:], scaling, hist


def _most_common(xs):
    if not xs:
        return ""
    u, c = np.unique(xs, return_counts=True)
    k = np.argsort(-c)[:2]
    return ";".join(f"{u[i]}({c[i]})" for i in k)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def plots(out_dir, variants, sweeps, onlines, scaling, hists):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for v in variants:
        s = [r for r in sweeps if r["variant"] == v["name"]]
        o = [r for r in onlines if r["variant"] == v["name"]]
        thr = v["rule"]["threshold"]
        lab = v["name"]
        x = [r["novel_accept"] for r in s]; y = [r["known_correct_accept"] for r in s]
        l, = ax[0].plot(x, y, label=lab)
        p = min(s, key=lambda r: abs(r["threshold"] - thr))
        ax[0].plot(p["novel_accept"], p["known_correct_accept"], "o", color=l.get_color())
        x = [r["known_wrong_among_accepted"] for r in s]; y = [r["known_accept"] for r in s]
        ax[1].plot(x, y, color=l.get_color())
        ax[1].plot(p["known_wrong_among_accepted"], p["known_accept"], "o", color=l.get_color())
        x = [r["error_among_accepted"] for r in o]; y = [r["resolved_without_llm"] for r in o]
        ax[2].plot(x, y, color=l.get_color())
        po = min(o, key=lambda r: abs(r["threshold"] - thr))
        ax[2].plot(po["error_among_accepted"], po["resolved_without_llm"], "o", color=l.get_color())
    ax[0].set(xlabel="novel crops accepted as known (LOCO)", ylabel="known crops accepted and correct",
              title="Static: repeat vs novel")
    ax[1].set(xlabel="wrong class among accepted known crops", ylabel="known crops accepted",
              title="Static: accept rate vs wrong class")
    ax[2].set(xlabel="error among accepted (wrong, novel, junk)", ylabel="crops resolved without LLM",
              title="Online replay")
    ax[0].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Dots = configured threshold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sweeps.png"), dpi=130)
    plt.close(fig)

    for name, h in hists.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        fin = [v[np.isfinite(v)] for v in h.values()]
        hi = max([np.percentile(v, 99) for v in fin if len(v)] + [2])
        bins = np.linspace(min([v.min() for v in fin if len(v)] + [0.8]), hi, 50)
        for (k, v), f in zip(h.items(), fin):
            ax.hist(np.clip(f, bins[0], bins[-1]), bins=bins, alpha=0.5, label=f"{k} (n={len(v)})", density=True)
        thr = [v for v in variants if v["name"] == name][0]["rule"]["threshold"]
        ax.axvline(thr, color="k", ls="--", lw=1)
        ax.set(xlabel="decision statistic", ylabel="density", title=f"{name}: statistic by crop type")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"hist_{name}.png"), dpi=130)
        plt.close(fig)

    if scaling:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for v in variants:
            s = [r for r in scaling if r["variant"] == v["name"]]
            if not s:
                continue
            Ks = sorted({r["list_size"] for r in s})
            for key, a in (("known_correct_accept", ax[0]), ("novel_accept", ax[1])):
                m = [np.mean([r[key] for r in s if r["list_size"] == k]) for k in Ks]
                a.plot(Ks, m, "o-", label=v["name"])
        ax[0].set(xscale="log", xlabel="names in class list", ylabel="known crops accepted and correct",
                  title="Scaling: repeats")
        ax[1].set(xscale="log", xlabel="names in class list", ylabel="novel crops accepted (LOCO)",
                  title="Scaling: novel")
        ax[0].legend(fontsize=8)
        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "scaling.png"), dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config", "baseline.yaml"))
    a = ap.parse_args()
    with open(a.config) as f:
        full = yaml.safe_load(f)
    base = full["defaults"]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(HERE, "output", "runs", f"{full['name']}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(a.config, os.path.join(out_dir, "config.yaml"))

    rows = load_manifest(os.path.join(HERE, base["manifest"]))
    syn = load_synonyms(os.path.join(HERE, base["synonyms"]))
    extra = [l.strip() for l in open(os.path.join(HERE, base["scaling"]["names_file"])) if l.strip() and not l.startswith("#")]
    model = clip_model.MobileCLIP(fp16=base["embedding"]["fp16"])

    variants = [deep_update(base, v) for v in full["variants"]]
    allres, allpc, allsw, allon, allsc, hists = [], [], [], [], [], {}
    for v in variants:
        res, pc, sw, on, sc, h = run_variant(v, rows, syn, model, out_dir, extra)
        for r in on:
            r["variant"] = v["name"]
        allres.append(res); allpc += pc; allsw += sw; allon += on; allsc += sc; hists[v["name"]] = h
        s, o = res["static_at_threshold"], res["online_at_threshold"]
        print(f"[{v['name']}] static: known_accept={s['known_accept']:.3f} wrong|acc={s['known_wrong_among_accepted']:.3f} "
              f"novel_accept={s['novel_accept']:.3f} junk_accept={s['junk_accept']:.3f} | "
              f"online: no_llm={o['resolved_without_llm']:.3f} err|acc={o['error_among_accepted']:.3f} "
              f"frames_q={o['frame_query_rate']:.3f}")

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(dict(config=full, variants=allres), f, indent=2, default=float)
    write_csv(os.path.join(out_dir, "per_class.csv"), allpc)
    write_csv(os.path.join(out_dir, "sweep_static.csv"), allsw)
    write_csv(os.path.join(out_dir, "sweep_online.csv"), allon)
    write_csv(os.path.join(out_dir, "scaling.csv"), allsc)
    plots(out_dir, variants, allsw, allon, allsc, hists)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
