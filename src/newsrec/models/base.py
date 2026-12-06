"""The Recommender interface every model implements.

The eval harness only needs one thing from a model: given a user (their id and click
history) and a list of candidate article ids, return a score per candidate. Keeping the
contract this small lets popularity, matrix factorization, two-tower, and SASRec all plug
into the same harness and serving layer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class Recommender(ABC):
    #: short identifier used in results tables and artifact filenames
    name: str = "recommender"

    @abstractmethod
    def score(
        self, user_id: str, history: Sequence[str], candidates: Sequence[str]
    ) -> np.ndarray:
        """Return a 1-D array of scores aligned with ``candidates`` (higher = better)."""
        raise NotImplementedError
