"""Build a crop manifest from logged robot data for offline CLIP-stage evaluation.

Reads the saved robot frames + labels (YOLO normalized cx cy w h, class name may
contain spaces), converts boxes to pixel xyxy exactly as the robot crops them, and
writes one row per crop to a CSV manifest. Optionally renders contact sheets so the
labels can be checked by eye (see verified_labels.csv).

Usage:
    python clip_eval/build_dataset.py --out clip_eval/output/dataset
"""
import argparse
import csv
import os
import re

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# (session name, image dir, label dir, numeric-class -> name map)
SESSIONS = [
    ("cone", "updated_data_bucket/cone_data/images", "updated_data_bucket/cone_data/labels", {}),
    ("bucket", "updated_data_bucket/bucket_data/images", "updated_data_bucket/bucket_data/labels", {"12": "bucket"}),
]


def frame_index(fname):
    m = re.findall(r"\d+", fname)
    return int(m[-1]) if m else -1


def load_synonyms(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    syn = {}
    for canon, aliases in cfg["canonical"].items():
        syn[canon] = canon
        for a in aliases or []:
            syn[a] = canon
    return syn, set(cfg.get("osod_known", [])), set(cfg.get("drop", []))


def normalize(raw):
    return raw.strip().lower().replace("_", " ")


def build(out_dir, synonyms_path, overrides_path, sheets=True, tile=128, per_sheet=48):
    syn, osod_known, drop = load_synonyms(synonyms_path)
    overrides = {}
    if overrides_path and os.path.exists(overrides_path):
        with open(overrides_path) as f:
            overrides = {int(k): v for k, v in (yaml.safe_load(f).get("overrides") or {}).items()}
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for sess, img_dir, lab_dir, num_map in SESSIONS:
        for lab in sorted(os.listdir(os.path.join(REPO, lab_dir)), key=frame_index):
            img_path = os.path.join(img_dir, lab.replace(".txt", ".jpg"))
            if not os.path.exists(os.path.join(REPO, img_path)):
                continue
            im = cv2.imread(os.path.join(REPO, img_path))
            H, W = im.shape[:2]
            with open(os.path.join(REPO, lab_dir, lab)) as f:
                lines = [l.split() for l in f if l.strip()]
            for j, p in enumerate(lines):
                cx, cy, w, h = map(float, p[-4:])
                raw = " ".join(p[:-4])
                raw = num_map.get(raw, raw)
                x1, y1 = int(max(0, (cx - w / 2) * W)), int(max(0, (cy - h / 2) * H))
                x2, y2 = int(min(W, (cx + w / 2) * W)), int(min(H, (cy + h / 2) * H))
                n = normalize(raw)
                canon = syn.get(n, n)
                cid = len(rows)
                ver = overrides.get(cid, canon)
                ver = syn.get(ver, ver)
                rows.append(dict(
                    crop_id=cid, session=sess, image=img_path, frame=frame_index(lab), box_idx=j,
                    x1=x1, y1=y1, x2=x2, y2=y2, img_w=W, img_h=H, raw_name=raw,
                    canonical=canon, verified=ver, label_changed=int(ver != canon),
                    osod_known=int(ver in osod_known), dropped=int(ver in drop),
                ))
    man = os.path.join(out_dir, "manifest.csv")
    with open(man, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} crops to {man}")

    if sheets:
        sd = os.path.join(out_dir, "sheets")
        os.makedirs(sd, exist_ok=True)
        cache = {}
        cols = 8
        for s in range(0, len(rows), per_sheet):
            chunk = rows[s:s + per_sheet]
            nr = int(np.ceil(len(chunk) / cols))
            sheet = np.full((nr * (tile + 18), cols * tile, 3), 255, np.uint8)
            for k, r in enumerate(chunk):
                if r["image"] not in cache:
                    cache = {r["image"]: cv2.imread(os.path.join(REPO, r["image"]))}
                c = cache[r["image"]][r["y1"]:r["y2"], r["x1"]:r["x2"]]
                if c.size == 0:
                    continue
                sc = tile / max(c.shape[:2])
                c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))))
                yy, xx = (k // cols) * (tile + 18), (k % cols) * tile
                sheet[yy:yy + c.shape[0], xx:xx + c.shape[1]] = c
                cv2.putText(sheet, f"{r['crop_id']} {r['raw_name'][:13]}", (xx + 2, yy + tile + 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
            cv2.imwrite(os.path.join(sd, f"sheet_{s // per_sheet:02d}.jpg"), sheet)
        print(f"wrote contact sheets to {sd}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "output", "dataset"))
    ap.add_argument("--synonyms", default=os.path.join(HERE, "config", "synonyms.yaml"))
    ap.add_argument("--overrides", default=os.path.join(HERE, "config", "label_overrides.yaml"))
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    build(a.out, a.synonyms, a.overrides, sheets=not a.no_sheets)
