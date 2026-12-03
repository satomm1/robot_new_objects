# clip_eval: offline evaluation of the MobileCLIP stage

Replays logged robot crops through MobileCLIP-S0 to measure the "have I seen this unknown object before?" decision (paper Sec. 3.3 / 4.4) without the robot or the LLM. This is step 1 of `clip_stage_improvements.md`: a labeled crop set plus a baseline error analysis.

## Setup

Use the `detect` conda env. It needed `timm==0.9.16`, `open_clip_torch==2.24.0`, `sentencepiece==0.2.0`, `huggingface_hub<0.30` and `scikit-learn`. torch 1.12.1 was left unchanged.

```bash
curl -L -o clip_eval/checkpoints/mobileclip_s0.pt https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_s0.pt
python clip_eval/build_dataset.py      # manifest + contact sheets -> clip_eval/output/dataset
python clip_eval/replay.py             # config/baseline.yaml -> clip_eval/output/runs/<name>_<time>
```

`mobileclip/` is copied from `mattbot_image_detection` (noetic). The only change is `map_location="cpu"` when loading the checkpoint.

## Files

| File | Purpose |
|---|---|
| `build_dataset.py` | Turns `updated_data_bucket/{cone,bucket}_data` frames and labels into one row per crop (`manifest.csv`) and draws contact sheets. |
| `config/label_overrides.yaml` | Visual check of all 648 crops: corrected label, `junk` or `ambiguous`. Done by Claude from the contact sheets, so spot-check it. |
| `config/synonyms.yaml` | Maps logged LLM names to canonical classes (`traffic cone` → `cone`, etc.). |
| `config/extra_names.txt` | 800 frequent Gemini names from COCO pseudolabels, used to grow the class list in the scaling test. |
| `clip_model.py` | MobileCLIP wrapper that matches the robot (tight crop, resize to 256 + center crop, fp16, L2 norm). Options: crop margin, letterbox padding, flip averaging. Embeddings are cached. |
| `rules.py` | Decision rules: ratio (paper Eq. 2) and logit margin. |
| `replay.py` | Static, leave-one-class-out (LOCO), junk, online and scaling tests; threshold sweeps; plots. |
| `exemplars.py` | Exemplar banks (image, image+text agreement, fused logistic regression) vs text in the online replay, with clean or real (noisy) LLM labels; static LOCO novel test; end-to-end label error. |
| `clip_names.py` | Synonym merging for the class list; identical copy of the robot's `src/clip_names`. |

## Protocols

- **Static.** Uses a fixed list of all 16 object classes.
  - *Known:* each crop is scored against the full list and should be accepted with the right class.
  - *Novel (LOCO):* the crop's own class is removed from the list, so it should be forwarded.
  - *Junk:* background or sliver crops should be forwarded.
- **Online.** Frames are replayed in logged order (cone session, then bucket session). The list starts empty. A forwarded object crop is answered by the oracle LLM (the verified label, spelled the way the LLM spelled it), and the name is added after the frame. The robot's 10-name cap applies where configured.
- **Scaling.** Adds K extra names from `extra_names.txt` (names close to an existing class are dropped) and measures acceptance.

## Baseline results (run `baseline_20261203-112120`)

The dataset has 525 verified object crops in 16 classes, plus 63 junk/ambiguous crops. It is dominated by cones (249) and buckets (143). Chair, person and backpack are excluded because the OSOD already detects them.

| Variant | Text list | Known accepted @1.4 | Wrong among accepted | Novel accepted (LOCO) | Junk accepted | Online: resolved without LLM |
|---|---|---|---|---|---|---|
| robot_code | raw names, `"{}"` | 1.0% | 0% | 1.7% | 0% | 32.7% (cap 10; bucket never learned) |
| paper_template | raw names, `"a photo of a {}."` | 0.6% | 0% | 0.2% | 0% | 30.3% |
| paper_canonical | 1 name per class | 33.5% | 0% | 0.2% | 1.6% | 31.8% |
| paper_canonical_pad | same + letterbox crop | **51.4%** | 0% | 0.0% | 4.8% | **49.0%** |
| margin_canonical (thr 2.0) | 1 name per class | 79.2% | 11.8% | 47.2% | 30.2% | 77.7% (19.9% errors) |

Known accepted at matched novel-accept rate (LOCO ≤ 2%): ratio 39%, margin 45%, ratio + pad 53%.

### Findings

1. **The pipeline matches the paper.** With the Fig. 9 list (cone, helmet, recycle bin, computer tower, file cabinet), cone crops give cos 0.303 vs 0.202 and median φ = 1.50. The paper shows 0.291 / 0.186. fp16 vs fp32 makes no difference.
2. **Synonyms in the list break the ratio rule (suspected cause 2, confirmed).** With every logged alias in the list (cone / traffic cone, cabinet / file cabinet / filing cabinet, mat / mats, ...), the runner-up for 55% of crops is a synonym of the top entry. φ is then about 1.03 and essentially nothing is accepted. Merging names raises known acceptance from about 1% to 34% with no wrong-class accepts.
3. **Online results depend on order and on the cap.** In the robot replay the 10-name list fills with cone-session names (including both `mat` and `mats`). `bucket` is never added, so all 207 bucket-session crops go to the LLM.
4. **Outside cones and bottles, text matching barely accepts anything (suspected cause 4).** Top-1 is often right (monitor 96%, desk 100%, picture 80 to 87%), but φ sits around 1.05 to 1.2. The runner-ups are related objects, not synonyms: monitor/computer, picture/poster, bucket/recycle bin, cabinet/door. Macro (per-class) acceptance is only 7 to 21% at ≤ 2% novel. Image exemplars are the obvious next test.
5. **Ratio vs margin matters little (suspected cause 1 is minor).** At the same novel-accept rate, the margin rule accepts only a few points more, and the margin of 2.0 in the table is far too loose.
6. **Center-cropping hurts tall objects.** MobileCLIP preprocessing cuts the top and bottom off cone and bucket crops. Letterboxing raises bucket top-1 from 56% to 78% and known acceptance at 1.4 from 34% to 51%, but junk acceptance also rises (1.6% → 4.8%).
7. **Errors are almost all "forwarded", not "misclassified".** Wrong-class accepts at 1.4 are 0 in every ratio variant. More names make the rule more conservative: with 416 names, known acceptance falls from 51% to 8%, and wrong accepts stay at 0. This matches the conservative bias reported in the paper.
8. **The logged labels are themselves noisy.** 121 of 585 kept crops had a wrong or missing logged name. The cone session shows box-color mix-ups (names shifted between boxes in the same frame). In the bucket session every saved box is called bucket, including benches, monitors, chairs and framed pictures. Exemplars must not be harvested from these labels without checking.

### Robot fix: letterbox, no name cap, synonym merging (runs `robotfix_20261203-140707`, `merge_20261203-141058`)

`robot_patches/letterbox_nocap_merge.patch` applies to `mattbot_image_detection` (noetic). In `scripts/detect_with_dist_osod.py` it adds a `letterbox_square()` helper used before `clip_preprocess` (CLIP itself stays commented out there) and removes the 10-name cap in `labeled_callback`, which now calls `clip_names.find_merge` before adding an LLM name. It also adds the ROS-free package `src/clip_names` with `test/test_clip_names.py`, and registers it in `setup.py`. `clip_eval/clip_names.py` is an identical copy used by the replay (`online.merge`). The robot-side letterbox gives the same tensors as `clip_model.py`'s pad path (max pixel difference 0 on 40 crops).

Online replay, robot text setup (raw names, `"{}"`, ratio 1.4):

| Variant | Resolved without LLM | Frames needing the LLM | Errors among accepted | Final list |
|---|---|---|---|---|
| robot_code | 32.7% | 68.2% | 2.6% (all junk) | 10 names, no bucket |
| letterbox only | 48.0% | 56.1% | 4.6% | 10 names, no bucket |
| no cap only | **6.0%** | 98.1% | 0% | 21 names, incl. `traffic cone` |
| letterbox + no cap (`robot_code_pad_nocap`) | 49.1% | 51.9% | 3.8% (10 junk, 1 novel) | 20 names, incl. bucket |
| no cap + merge | 33.8% | 66.3% | 2.5% | 17 names; `traffic cone` merged into `cone` |
| letterbox + no cap + merge (`robot_code_pad_nocap_merge`) | 49.5% | 51.7% | 4.1% (11 junk, 1 novel) | 17 names |

Removing the cap on its own is harmful: the list then picks up `traffic cone`, the runner-up for every cone becomes a synonym, and cone acceptance collapses. With letterboxing, cones are accepted before the LLM is ever asked about one again, so `traffic cone` never enters, but that is luck of ordering. The list still holds `mat`/`mats`, `desk`/`table` and `cabinet`/`file cabinet`/`filing cabinet`, and static known acceptance stays at 3%. Without the cap, merging synonyms before adding a name is needed.

**Merging (`clip_names.find_merge`).** A new LLM name is merged into an existing entry if it is the same after normalization (case, `_`, plurals: `mats` = `mat`), if a one-word name is the last word of the other (`traffic cone` → `cone`, `filing cabinet` → `cabinet`), or if the bare-name text cosine is ≥ 0.92. Text cosine alone cannot be the main test: `computer` / `computer monitor` is 0.90 while `cabinet` / `filing cabinet` is 0.78. In the replay it merged `mat`→`mats`, `file cabinet` and `filing cabinet`→`cabinet`, and (without letterbox) `traffic cone`→`cone`, which undoes the 6% collapse (33.8%). On top of letterbox + no cap it changes little here (49.1% → 49.5%), because in this ordering the synonyms arrive late; replaying the bucket session first gives the same picture (48.8% → 49.0%). The cosine fallback did not fire on this data (rules-only gives identical numbers). It does not merge `desk`/`table` (0.83) or `computer`/`computer tower`, by design. On the robot the fallback only runs once CLIP is loaded; until then `file_cabinet` and `filing cabinet` stay separate.

## Image exemplars (run `exemplars_20261203-142411`, `exemplars.py`, `config/exemplars.yaml`)

Each class-list entry also keeps a bank of image embeddings of crops the LLM labeled with that name (≤ 30, the most redundant one evicted). A crop's image score for an entry is the mean of its top-2 cosines to the bank. The setup otherwise matches the robot now: letterboxed crops, raw names as text, no cap, `find_merge`. Rules compared:

- **text:** the robot's ratio rule.
- **image:** best image score > τ and margin to the next entry > δ.
- **image_agree:** as image, and the text top-1 must agree.
- **fused:** logistic regression on image and text features, predicting whether the top entry is right. It is trained on the other session (2-fold by session) from a pass that forwards every crop.

Two LLMs answer forwarded crops:

- **clean:** the verified label.
- **noisy:** the name Gemini actually logged, wrong or not. Junk crops get their logged name too.

Only LLM-labeled crops become exemplars (no self-training). Thresholds are swept. A point counts as valid only if static LOCO novel-accept is ≤ 5%; in that test the crop's own class is removed from a memory holding every other class's exemplars.

Best point at ≤ 2% errors among accepted crops (≤ 5% for the noisy image/fused rows, which have no ≤ 2% point):

| LLM | Rule | Resolved without LLM | Macro (per class) | Errors among accepted | LOCO novel accept | Wrong final labels, end to end |
|---|---|---|---|---|---|---|
| clean | text (thr 1.44) | 46.6% | 15.7% | 1.8% | 2.1% | 0.9% |
| clean | image (τ 0.75, δ 0.12) | **75.3%** | **54.8%** | 0.9% | 4.8% | 0.7% |
| clean | image_agree | 71.8% | 49.7% | 1.2% | 5.0% | 0.9% |
| clean | fused (p > 0.89) | 69.9% | 54.9% | 1.7% | 2.7% | 1.2% |
| noisy | text (thr 1.42) | 46.1% | 10.6% | 1.8% | 2.1% | 21.9% |
| noisy | image_agree (τ 0.85, δ 0) | 59.0% | 24.2% | 1.7% | 2.5% | 20.4% |
| noisy | image (≤ 5%) | 63.4% | 32.9% | 4.6% | 2.5% | 19.9% |
| noisy | fused (≤ 5%) | 51.9% | 31.2% | 4.9% | 3.8% | 20.1% |

Plots: `exemplar_curves.png` (resolved vs errors among accepted, Pareto front per rule) and `exemplar_end_to_end.png` (resolved vs wrong final labels from CLIP or LLM).

**Findings**

1. **Exemplars beat text clearly.** With clean labels, the image rule resolves 75% of crops without the LLM at 0.9% error, against 47% for text. It cuts frames needing the LLM from 52% to 30%. Per class it goes from 16% to 55%: bucket 5% → 87%, monitor 13% → 70%, picture 0% → 80%. The classes text could not separate now mostly work. Cones and bottles were already fine. Desk (7%), door (29%) and computer tower (20%) remain weak.
2. **The operating point is not knife-edge.** Image rules with τ 0.7 to 0.85 and δ 0.085 to 0.12 all give 72 to 77% resolved at about 1% error (clean). Thresholds were still picked on the same data, so treat the numbers as optimistic until checked on new sessions.
3. **Novel-object risk is higher than for text, but small.** At the chosen point 4.8% of crops from a class not yet in memory are accepted as a known class (text 2.1%). τ 0.85 gets it to 2.5% at 72% resolved.
4. **Noisy labels cost the image rule a lot, and the LLM is the bigger problem.** With Gemini's real names the image rule drops to 59 to 63% resolved, and its errors are mostly copies of earlier LLM mistakes: a bench accepted as `bucket` because the LLM called the first bench a bucket. But the LLM itself is wrong on about 40 to 47% of the crops it is asked about here. End to end, every exemplar rule gives slightly fewer wrong final labels than text (about 20% vs 22%) while making 25 to 35% fewer LLM calls. A consistent bank can even correct LLM answers that vary from frame to frame.
5. **image_agree is the safest choice under noise.** Requiring the text top-1 to agree removes most copied mistakes: it reaches 59% at 1.7% error with noisy labels, where plain image has no point below 2%. It costs about 3 points with clean labels.
6. **The fused model is not better than the plain image rule here.** It is trained on one session and tested on the other, with very different classes, and learns mostly a1 and a_margin. More sessions may change this.

**Caveats:** frames within a session are highly correlated, so seeing the same object again is easy; the 2-session data is cone-heavy; there are no Jetson timings yet. Scoring 17 banks of ≤ 30 exemplars is about 500 dot products of size 512 per crop, negligible next to the image encoder.

## Caveats (all runs)

- The data is small and imbalanced, and frames are highly correlated. Per-crop rates are dominated by cones.
- Labels were checked by Claude, not a human.
- The oracle LLM is perfect, so real LLM naming drift would make the alias case worse.
- No Jetson latency measurements yet.
