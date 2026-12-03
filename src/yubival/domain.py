"""Shared vocabulary: ratings, sectors, seniority tiers, rating buckets.

Kept in one tiny module so every other file speaks the same language.
"""
from __future__ import annotations

import numpy as np

# Indian rating scale (CRISIL/ICRA style), best to worst. Index = "notch".
RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"]
RATING_INDEX = {r: i for i, r in enumerate(RATINGS)}

SECTORS = ["NBFC", "BANK", "INFRA", "POWER", "MFG", "REALTY", "PSU", "TELECOM"]
SECTOR_INDEX = {s: i for i, s in enumerate(SECTORS)}

# Seniority tiers, most senior first. Spreads must be non-decreasing down this list.
SENIORITY = ["SECURED", "UNSECURED", "SUBORDINATED"]

# Mondrian buckets for calibration: coverage is guaranteed *within* each bucket,
# so a well-calibrated AAA book cannot hide a mis-calibrated BBB book.
BUCKET_NAMES = ["AAA/AA+", "AA/AA-", "A", "BBB"]
_BUCKET_OF_NOTCH = np.array([0, 0, 1, 1, 2, 2, 2, 3, 3, 3])
N_BUCKETS = len(BUCKET_NAMES)


def rating_bucket(notch):
    """Map rating notch(es) 0..9 to calibration bucket(s) 0..3."""
    return _BUCKET_OF_NOTCH[np.asarray(notch)]
