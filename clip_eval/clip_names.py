"""Keep the CLIP class list free of synonyms.

The CLIP stage accepts a crop when the top text score is well above the runner-up
(ratio > 1.4). If the list holds two names for one thing (``cone`` and ``traffic cone``,
``mat`` and ``mats``), the runner-up is a synonym of the top entry, the ratio sits near 1
and nothing is accepted. On logged robot crops, letting ``traffic cone`` into the list
dropped crops resolved without the LLM from 49 % to 6 % (robot_new_objects/clip_eval).

:func:`find_merge` decides whether a name returned by the LLM is a new class or another name
for an entry already in the list. It is deliberately conservative: a missed merge only
lowers acceptance, while a wrong merge (``computer`` into ``computer monitor``) makes CLIP
report the wrong class.

1. Same name after normalization: case, ``_``/``-``, spaces, simple plurals
   (``file_cabinet`` = ``file cabinet``, ``mats`` = ``mat``).
2. A one-word name is the last word (head noun) of the other
   (``traffic cone`` -> ``cone``, ``filing cabinet`` -> ``cabinet``,
   ``computer monitor`` -> ``monitor``). ``cone stack`` stays apart from ``cone``.
3. Optional: the MobileCLIP text cosine of the bare names is >= ``cos_threshold``.
   Text cosine alone does not separate synonyms from related objects (``computer`` /
   ``computer monitor`` 0.90 vs ``cabinet`` / ``filing cabinet`` 0.78), so the default 0.92
   only catches near-identical spellings that rules 1-2 miss.

ROS-free, no dependencies (``test/test_clip_names.py``). A copy lives in
robot_new_objects/clip_eval/clip_names.py; keep the two identical.
"""

DEFAULT_COS_THRESHOLD = 0.92


def normalize(name):
    """Lower-case, ``_``/``-`` to spaces, collapse whitespace."""
    return " ".join(name.lower().replace("_", " ").replace("-", " ").split())


def singular(word):
    """Crude English singular for list matching (``mats`` -> ``mat``, ``boxes`` -> ``box``)."""
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _key(name):
    return tuple(singular(w) for w in normalize(name).split())


def find_merge(new_name, names, text_cos=None, cos_threshold=DEFAULT_COS_THRESHOLD):
    """Index of the entry in ``names`` that ``new_name`` is another name for, or None.

    ``text_cos`` (optional) holds the text cosine of ``new_name`` with each entry of ``names``.
    """
    new = _key(new_name)
    if not new:
        return None
    keys = [_key(n) for n in names]
    for i, k in enumerate(keys):
        if k == new:
            return i
    for i, k in enumerate(keys):
        if not k:
            continue
        if (len(k) == 1 and new[-1] == k[0]) or (len(new) == 1 and k[-1] == new[0]):
            return i
    if text_cos is not None and len(names):
        best = max(range(len(names)), key=lambda i: text_cos[i])
        if text_cos[best] >= cos_threshold:
            return best
    return None
