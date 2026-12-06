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


def test_download_verification_rejects_a_changed_zip(tmp_path):
    import hashlib

    import pytest

    from newsrec.data.download import _verify

    z = tmp_path / "MINDsmall_dev.zip"
    z.write_bytes(b"not the real file")
    _verify(z, hashlib.sha256(b"not the real file").hexdigest())   # matches: kept
    assert z.exists()
    with pytest.raises(RuntimeError, match="does not match"):
        _verify(z, "0" * 64)
    assert not z.exists()   # deleted so a re-run downloads it again
