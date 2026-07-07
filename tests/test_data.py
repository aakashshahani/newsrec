"""Invariants for MIND parsing. These guard the assumptions models rely on."""
from newsrec.data.loader import _parse_impressions


def test_parse_impressions_basic():
    ids, labels = _parse_impressions("N1-0 N2-1 N3-0")
    assert ids == ["N1", "N2", "N3"]
    assert labels == [0, 1, 0]


def test_parse_impressions_empty():
    assert _parse_impressions("") == ([], [])
    assert _parse_impressions(float("nan")) == ([], [])


def test_parse_impressions_handles_hyphen_in_id():
    # rpartition splits on the LAST hyphen, so ids containing '-' survive
    ids, labels = _parse_impressions("N-42-1")
    assert ids == ["N-42"]
    assert labels == [1]
