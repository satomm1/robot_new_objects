"""Accept/forward decision rules for the CLIP stage.

Every rule works on one crop's score vector over the current class-list entries and
returns (top_index, statistic). A crop is accepted when statistic > threshold.
Several list entries can map to the same canonical class (synonyms), so the rules
take an optional `groups` array (canonical id per entry).
"""
import numpy as np

LOGIT_SCALE = 100.0  # the robot multiplies cosine by 100 before the ratio


def _top2(scores, groups=None, distinct_groups=False):
    order = np.argsort(-scores)
    top = order[0]
    if distinct_groups and groups is not None:
        rest = [j for j in order[1:] if groups[j] != groups[top]]
        second = rest[0] if rest else None
    else:
        second = order[1] if len(order) > 1 else None
    return top, second


def ratio_stat(cos, groups=None, distinct_groups=False):
    """Paper Eq. 2: phi = s(1)/s(2) on 100*cos (scale does not change the ratio)."""
    s = LOGIT_SCALE * cos
    top, second = _top2(s, groups, distinct_groups)
    if second is None:
        return top, np.inf
    if s[second] <= 0:  # ratio undefined / sign-flipped; robot code would divide anyway
        return top, np.inf if s[top] > 0 else -np.inf
    return top, s[top] / s[second]


def margin_stat(cos, groups=None, distinct_groups=False):
    """Logit margin: 100*(cos(1) - cos(2))."""
    s = LOGIT_SCALE * cos
    top, second = _top2(s, groups, distinct_groups)
    if second is None:
        return top, np.inf
    return top, s[top] - s[second]


RULES = {"ratio": ratio_stat, "margin": margin_stat}
