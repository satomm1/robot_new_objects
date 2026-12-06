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
| `coco_bench.py` | COCO benchmark of the exemplar rules (global or per-class τ, with or without a distractor bank of generic objects) vs number of known classes and exemplars per class, with held-out classes as unknown objects. |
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

## COCO benchmark: class-list size (run `coco_bench_20261203-173148`, `coco_bench.py`, `config/coco_bench.yaml`)

Tests the exemplar approach only (the text-ratio rule is not used), on public data with trusted labels.

- **Crops:** COCO train2017 ground-truth boxes (non-crowd, short side ≥ 48 px), letterboxed, with raw class names as text.
- **No overlap:** images are split in half. Exemplars (30 per class) and distractors come from one half, test crops (50 per class) from the other.
- **Classes:** per seed, 10 random classes are held out and should be left unknown. The known list grows as nested random subsets of the other 70: 10 → 40 → 70.
- **Repeats:** 5 seeds, mean ± std.
- **Fixed parameters** come from the robot replay; sweeps give the trade-off curves.

COCO asks for category-level recognition (a different chair in a different photo), which is harder than re-identifying the same object on the robot.

Rules (all `image_agree`, i.e. image match plus text agreement):

- **global:** one image threshold, τ 0.8, δ 0.075.
- **per_class:** each class's threshold is a low quantile of its own exemplars' leave-one-out scores, clipped to [0.6, 0.95] (`class_tau`; q 0.05). A varied class (chairs) gets a lower bar than a uniform one.
- **_d:** additionally the best class must beat a **distractor bank** of generic objects (d_delta 0).
  - The bank holds 202 Gemini-labeled names, 3,332 crops (lamp, curtain, shelf, rug, ...), from the exemplar image half.
  - Boxes overlapping a COCO object are dropped, and so are names close to any COCO class by name, text cosine ≥ 0.85, or mean image embedding ≥ 0.8. Held-out classes therefore never appear in the bank, so this is a conservative estimate.

**Why known objects are rejected (global, 70 classes).** The image top match is the right class for 77% of known crops, but only 25% are accepted. 24% are right but fail only τ; δ alone blocks 4% and the text check alone 0.1%. The "a photo of a" template makes no difference.

**At the fixed parameters, 30 exemplars/class**

| Rule | Known classes | Correct class | Wrong class | Left unknown | Held-out: correctly left unknown |
|---|---|---|---|---|---|
| global | 10 / 40 / 70 | 29.0 / 26.9 / 25.2% | 0.1 / 0.2 / 0.3% | 71 / 73 / 75% | 99.8 / 98.4 / 97.3% |
| per_class | 10 / 40 / 70 | 67.6 / 55.0 / 47.1% | 0.5 / 1.1 / 1.1% | 32 / 44 / 52% | 91.8 / 87.7 / 86.6% |
| per_class_d | 10 / 40 / 70 | 63.0 / 53.6 / 46.3% | 0.5 / 0.9 / 1.0% | 37 / 45 / 53% | 96.8 / 90.5 / 90.3% |

**Matched comparison.** Best correct-class rate of each rule's sweep while leaving at least the given share of held-out crops unknown. Wrong class is ≤ 1% everywhere.

| Held-out left unknown | Known classes | global | per_class | global_d | per_class_d |
|---|---|---|---|---|---|
| ≥ 95% | 10 | 61.1% | 58.8% | 64.6% | 64.2% |
| ≥ 95% | 40 | 38.9% | 44.1% | 38.8% | **48.0%** |
| ≥ 95% | 70 | 30.8% | 34.0% | 34.9% | 34.8% |
| ≥ 90% | 10 | 67.2% | 68.7% | **70.4%** | 68.2% |
| ≥ 90% | 40 | 51.5% | 49.1% | 53.6% | **54.4%** |
| ≥ 90% | 70 | 42.2% | 42.7% | 45.8% | **46.7%** |

Exemplar count (global rule, correct class at 10 / 40 / 70 classes):

| Exemplars/class | Correct class |
|---|---|
| 1 | 8.5 / 8.5 / 6.5% |
| 5 | 15.1 / 14.1 / 13.0% |
| 30 | 29.0 / 26.9 / 25.2% |

Figures: `coco_vs_classes.png` (outcomes vs known classes, all rules), `coco_vs_exemplars.png`, `coco_tradeoff.png` (Pareto curves per class count).

**Findings**

1. **Wrong-class answers stay rare as the list grows.** They are at most about 1% for every rule and class count. When unsure, the stage leaves the object unknown (sends it to the LLM).
2. **More classes cost acceptance and novel rejection, gradually.** For example, global τ at 95% held-out rejection goes 61% → 39% → 31% correct from 10 to 70 classes.
3. **Per-class τ mostly moves the operating point.** At the robot settings it nearly doubles correct answers (25% → 47% at 70 classes), but lets more held-out objects through (97% → 87% left unknown). At a matched held-out rate the gain is 0 to 5 points.
4. **The distractor bank helps a little, most clearly together with per-class τ.** per_class_d is the best or near-best rule at a matched rate, 3 to 9 points above global. At the fixed parameters it recovers held-out rejection (87% → 90%, 92% → 97%) for about 1 point of correct answers. This is with held-out classes deliberately absent from the bank.
5. **Exemplar count matters most:** correct answers roughly double from 1 to 5 and again from 5 to 30 exemplars, with no rise in wrong answers.
6. **The ceiling is the image embedding.** At 70 classes the image top match is right for only 77% of known crops, so no threshold rule can exceed that. Larger banks or a stronger image model (e.g. DINOv2) are the next levers.

**Robot replay check** (`exemplars_distractors_20261203-173646`). The distractor bank adapts as classes are learned: a distractor name stops counting once a list entry matches it by name or text cosine ≥ 0.85, or its mean crop embedding is ≥ 0.8 from an entry's mean exemplar.

| Rule (clean labels) | Resolved at ≤ 2% error | LOCO novel accept | Resolved at ≤ 5% error |
|---|---|---|---|
| image_agree | 71.8% | 5.0% | 72.4% |
| image_agree_pc | 73.1% | 3.0% | 73.1% |
| image_agree_d | 71.8% | 5.0% | 75.2% |
| image_agree_pc_d | 73.1% | 3.0% | 74.8% |

With noisy labels all four give 59 to 67% at ≤ 5%. On the robot, per-class τ is a small gain and the distractor bank is neutral: the robot mostly re-sees the same objects, and few genuinely novel ones need catching.

## COCO: bigger banks, label noise and bank cleaning (runs `coco_bench_20261203-181702`, `coco_cleaning_20261203-183304`)

Same benchmark as above, on a new crop set with up to 100 exemplar candidates per class (hair drier 50, toaster 56). It has the same 50 test crops per class and 5 seeds.

- **Label noise:** 20% of each class's exemplars are replaced by crops of its **confuser**, the most similar-looking other class by mean embedding (cat ↔ dog, bus → truck, fork → spoon, bench → chair). This simulates systematic LLM mislabels such as the robot's bench repeatedly called "bucket".
  - A first version drew mislabels uniformly from all other classes. That spread each held-out class over many banks, which acted like an extra distractor bank and made noise look harmless, so it was replaced.
- **Cleaning** (applied before the per-class τ is computed):
  - `mad`: drop exemplars whose leave-one-out score is > 2 robust std below the bank median.
  - `text_rank`: keep an exemplar only if its own class name is among its top-r text matches over the known names.
  - `text_vocab`: as `text_rank`, but compared against the known names plus the 800 generic names in `config/extra_names.txt` (minus entries that are the class itself).

Results are the best correct-class rate at matched held-out rejection, for 10 / 40 / 70 known classes. "—" means no swept setting reached that rejection.

| Bank (100 exemplars) | Global τ, ≥ 95% | Per-class τ + distractors, ≥ 95% | Per-class τ + distractors, ≥ 90% |
|---|---|---|---|
| clean labels | 63 / 40 / 31% | 67 / 42 / 37% | 71 / 53 / 42% |
| clean + text top-1 (known names) | 66 / 43 / 34% | 70 / 45 / — | 74 / 51 / 45% |
| clean + text top-1 (known + vocabulary) | 66 / 40 / 33% | 67 / 46 / **41%** | 67 / **58 / 52%** |
| 20% mislabels | 48 / 14 / 9% | 48 / — / — | 64 / — / — |
| mislabels + MAD | 48 / 13 / 9% | 47 / — / — | 62 / — / 20% |
| mislabels + text top-3 (known names) | 49 / 15 / 10% | 49 / — / — | 66 / — / — |
| mislabels + text top-1 (known names) | 53 / 20 / 19% | 53 / — / — | 72 / — / — |
| mislabels + text top-1 (known + vocabulary) | 65 / 39 / 32% | 67 / 45 / **41%** | 67 / 58 / 51% |

Wrong-class answers are ≤ 1% everywhere, except with the vocabulary check (1–2%).

**Findings**

1. **More than 30 exemplars helps little.** From 30 to 100, the matched correct-class rate changes by -2 to +2 points. At the fixed robot thresholds, global τ gains about 6 points because more exemplars raise the top-2 score.
2. **Systematic mislabels are very damaging.** At ≥ 95% rejection with 70 classes, correct answers fall from 31% to 9%. Two things cause it:
   - a held-out class is often a known class's confuser, so its crops get accepted from that bank;
   - two known classes whose banks overlap lose their margin.

   Wrong-class answers stay near 0 only because the margin rule then rejects almost everything.
3. **MAD cleaning does not help.** Systematic mislabels form their own tight cluster, so they are not outliers. The top-3 text check is too loose: a cat crop in the dog bank still has "dog" in its top 3.
4. **Text top-1 against known names plus a generic vocabulary fixes it.** With 20% mislabels it recovers the clean-label performance (41% vs 37% at ≥ 95%, 70 classes). It also improves clean banks, by removing odd or ambiguous ground-truth crops: 42% → 52% at ≥ 90%, 70 classes.
   - Costs: banks shrink to about 47 to 58 of 100 exemplars, and wrong answers rise to 1 to 2%.
   - Caveat: the generic vocabulary contains COCO words (e.g. "dog"), so it can name held-out classes. That is realistic for a robot, whose vocabulary would also hold common words, but it is easier than a vocabulary that never covers the unknown objects.
   - Without the vocabulary (known names only), top-1 recovers only part of the loss.
5. **Recommended bank policy:** keep an exemplar only if its own name is its top text match among known names plus a generic vocabulary; use per-class τ and the distractor bank; 30 to 100 exemplars per class.

## COCO: learned accept rule — final approach (runs `coco_fast_*_20261204-*`, `coco_learned_rates_20261204-112915`, `coco_no_distractors_20261205-113803`)

All runs here use clean labels and the cleaned 100-exemplar banks (`ex100_vocab1`, k = 2).

**Why change the decision rule.** `rejections.csv` (option `rejections: per_class_d`) records which checks reject each crop. At 70 classes:
- the image top-1 is right for 78% of known crops, but only 52% are accepted;
- the gap check (δ) is the only failing check for 12% of known crops, and τ for 4%;
- the distractor bank and text agreement are each the only failing check for ≤ 1% of known crops.

Sweeping δ (0 to 0.1) gains only 2 to 4 points, and only when δ is re-chosen for each list size: the blocked crops overlap with the held-out ones.

**Learned rule (`learned`).** A logistic regression replaces the hard checks. Its inputs, all of which the per-class τ rule already computes, are:
- the image score above the class's τ_c;
- the gap to the runner-up;
- text agreement;
- the text margin of the image top-1;
- the raw score;
- optionally, the score above the distractor bank (`distractors: true`). The chosen version leaves it out; see below.

It is retrained for every list (`learned_training`), from exemplars only, as the robot would have them. Each sampled exemplar of a known class gives two examples:
- **known-side:** scored with itself left out of its own bank; label 1 if its image top-1 is its class, else 0;
- **held-out-side:** scored with its class removed from the list; label 0.

The fixed threshold accepts `held_out_rate` of the held-out-side training examples, so no test crop is used to set it. On the robot this costs 5 multiply-adds per crop, plus a refit of a few ms whenever the list changes.

**Final results** (no distractor bank, training held-out rate 3%; mean ± std over 5 seeds):

| Known classes | Correct class | Wrong class | Left unknown | Held-out correctly left unknown |
|---|---|---|---|---|
| 10 | 67.9 ± 11.1% | 0.7 ± 0.3% | 31.5 ± 11.4% | 93.1 ± 5.9% |
| 40 | 49.2 ± 7.6% | 0.7 ± 0.2% | 50.1 ± 7.7% | 96.9 ± 1.7% |
| 70 | 41.0 ± 2.8% | 0.6 ± 0.2% | 58.4 ± 3.0% | 96.0 ± 2.5% |

**With vs without the distractor bank** (learned rule, 3%). The distractor input adds about 3–4 correct-class points at matched held-out rejection: 70 / 57 / 49% vs 67 / 54 / 46% at ≥ 95%, and 78 / 66 / 61% vs 75 / 62 / 57% at ≥ 90%. The cost is 0.2–0.9 points more wrong answers. At the fixed 3% setting with distractors the results are 72.6 / 53.7 / 45.4% correct, 1.1 / 1.0 / 0.9% wrong and 92.2 / 95.8 / 95.7% held-out left unknown. The distractor bank was dropped to keep the robot setup simple: no generic-object bank to collect or mask.

**Effect of the training held-out rate** (with the distractor input; correct / held-out correctly left unknown, 10 / 40 / 70 classes):

| Rate | 10 | 40 | 70 | Wrong class |
|---|---|---|---|---|
| 5% | 76 / 90% | 60 / 94% | 52 / 94% | 1.4–1.9% |
| **3%** | **73 / 92%** | **54 / 96%** | **45 / 96%** | **0.9–1.1%** |
| 2% | 68 / 95% | 49 / 97% | 40 / 97% | 0.6–0.9% |
| 1% | 63 / 96% | 42 / 98% | 32 / 98% | 0.3–0.5% |

3% was chosen to raise held-out rejection above 95% at 40 and 70 classes. At 10 classes the rule has few training examples, so results vary more between lists (± 6 points on held-out).

**Against per-class τ + distractors with fixed thresholds** (`per_class_d`, same banks), at matched held-out rejection:

| Held-out left unknown | Fixed thresholds | Learned rule |
|---|---|---|
| ≥ 95% | 67 / 46 / 41% | 70 / 57 / 49% |
| ≥ 90% | 67 / 58 / 52% | 78 / 66 / 61% |

Wrong-class answers: 0.6–1.8% with fixed thresholds, 0.8–2.9% with the learned rule.

**Tested without gain** (same benchmark):

| Change | Result |
|---|---|
| Context padding around the box (`margin` 0.1 / 0.2) | ±1 point at 10%; 0–2 points worse at 20%, with more wrong answers |
| Mirrored copy of every exemplar in its bank (`mirror_bank`) | 0–2 points |
| Top-k = 1, 3, 5 instead of 2 | within ±2 points (seed noise) |
| Retuning δ | see above |

## Caveats (all runs)

- The data is small and imbalanced, and frames are highly correlated. Per-crop rates are dominated by cones.
- Labels were checked by Claude, not a human.
- The oracle LLM is perfect, so real LLM naming drift would make the alias case worse.
- No Jetson latency measurements yet.
