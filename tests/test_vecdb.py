import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from vecdb import Index  # noqa: E402


def data(n, dim, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def brute(base, q, k, metric):
    if metric == "cosine":
        b = base / np.linalg.norm(base, axis=1, keepdims=True)
        qq = q / np.linalg.norm(q, axis=1, keepdims=True)
        d = 1 - qq @ b.T
    else:
        d = ((q[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    return np.argsort(d, axis=1)[:, :k], np.sort(d, axis=1)[:, :k]


def recall(got, want):
    return np.mean([len(set(g) & set(w)) / len(w) for g, w in zip(got, want)])


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("dim", [1, 3, 17, 64, 100])  # odd sizes hit the non-SIMD tail loops
def test_exact_matches_numpy(metric, dim):
    base, q = data(500, dim), data(20, dim, 1)
    idx = Index(dim, metric)
    idx.add(base)
    ids, dist = idx.search(q, k=5, exact=True)
    want_ids, want_d = brute(base, q, 5, metric)
    np.testing.assert_allclose(dist, want_d, rtol=1e-3, atol=1e-4)
    if dim > 1:
        assert (ids == want_ids).mean() > 0.99


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("threads", [1, 8])
def test_graph_recall(metric, threads):
    base, q = data(20000, 32), data(200, 32, 1)
    idx = Index(32, metric, M=16, ef_construction=200)
    idx.add(base, threads=threads)
    want, _ = idx.search(q, k=10, exact=True)
    got, dist = idx.search(q, k=10, ef=200)
    assert recall(got, want) > 0.97
    assert (np.diff(dist, axis=1) >= 0).all()  # nearest first
    s = idx.stats()
    assert s["reachable"] == s["size"] == 20000  # nothing cut off from the entry point


def test_more_ef_never_much_worse():
    base, q = data(20000, 32), data(200, 32, 1)
    idx = Index(32, "l2")
    idx.add(base, threads=8)
    want, _ = idx.search(q, k=10, exact=True)
    r = [recall(idx.search(q, k=10, ef=ef)[0], want) for ef in (10, 40, 160, 640)]
    assert r == sorted(r) and r[-1] > 0.995


def test_single_thread_build_is_repeatable():
    base, q = data(3000, 16), data(50, 16, 1)
    out = []
    for _ in range(2):
        idx = Index(16, "l2", seed=7)
        idx.add(base, threads=1)
        out.append(idx.search(q, k=10, ef=50)[0])
    assert (out[0] == out[1]).all()


def test_add_in_batches_and_ids():
    base = data(5000, 24)
    idx = Index(24, "cosine")
    assert idx.add(base[:1]) == 0
    assert idx.add(base[1:1200], threads=4) == 1
    assert idx.add(base[1200:], threads=4) == 1200
    assert len(idx) == 5000
    ids, dist = idx.search(base[:300], k=1, ef=100)
    assert (ids[:, 0] == np.arange(300)).mean() > 0.99  # a stored vector finds itself
    assert dist[:, 0].max() < 1e-4


def test_filter():
    base, q = data(20000, 32), data(100, 32, 1)
    idx = Index(32, "l2")
    idx.add(base, threads=8)
    for keep_every in (2, 10, 200):  # 50%, 10%, 0.5% of vectors allowed
        allow = np.arange(0, 20000, keep_every)
        ids, _ = idx.search(q, k=5, ef=200, allow=allow)
        assert (ids % keep_every == 0).all() and (ids >= 0).all()
        want, _ = idx.search(q, k=5, exact=True, allow=allow)
        assert (want % keep_every == 0).all()
        assert recall(ids, want) > 0.9
    mask = np.zeros(20000, dtype=bool)
    mask[:7] = True
    ids, _ = idx.search(q[:3], k=10, exact=True, allow=mask)
    assert (np.sort(ids[:, :7], axis=1) == np.arange(7)).all() and (ids[:, 7:] == -1).all()


def test_empty_and_tiny():
    idx = Index(8, "l2")
    ids, _ = idx.search(data(2, 8), k=3)
    assert (ids == -1).all()
    idx.add(data(2, 8))
    ids, _ = idx.search(data(2, 8), k=5)
    assert sorted(ids[0][:2]) == [0, 1] and (ids[:, 2:] == -1).all()


def test_zero_vector_cosine_does_not_crash():
    idx = Index(4, "cosine")
    idx.add(np.zeros((3, 4), dtype=np.float32))
    idx.add(data(50, 4))
    ids, dist = idx.search(np.zeros((1, 4), dtype=np.float32), k=3)
    assert np.isfinite(dist).all()


def test_save_load_roundtrip(tmp_path):
    base, q = data(8000, 20), data(100, 20, 1)
    idx = Index(20, "cosine", M=12, ef_construction=100)
    idx.add(base, threads=8)
    p = tmp_path / "x.vdb"
    idx.save(p)
    assert not os.path.exists(str(p) + ".tmp")
    back = Index.load(p)
    assert len(back) == 8000 and back.dim == 20 and back.metric == "cosine"
    a, b = idx.search(q, k=10, ef=80), back.search(q, k=10, ef=80)
    assert (a[0] == b[0]).all() and np.array_equal(a[1], b[1])
    back.add(data(500, 20, 5), threads=4)  # a loaded index can keep growing
    assert len(back) == 8500 and back.stats()["reachable"] == 8500


def test_damaged_files_are_refused(tmp_path):
    idx = Index(8, "l2")
    idx.add(data(2000, 8), threads=4)
    p = tmp_path / "x.vdb"
    idx.save(p)
    raw = p.read_bytes()
    rng = np.random.default_rng(0)
    cases = {"truncated": raw[: len(raw) // 2], "empty": b"", "wrong magic": b"NOPE" + raw[4:],
             "short": raw[:-1], "huge count": raw[:48] + (2**31).to_bytes(8, "little") + raw[56:]}
    for i in range(40):  # flip one byte somewhere
        pos = int(rng.integers(0, len(raw)))
        b = bytearray(raw)
        b[pos] ^= 0xFF
        cases[f"flip@{pos}"] = bytes(b)
    for name, blob in cases.items():
        bad = tmp_path / "bad.vdb"
        bad.write_bytes(blob)
        with pytest.raises(OSError):
            Index.load(bad)
            pytest.fail(f"loaded a damaged file: {name}")
    with pytest.raises(OSError):
        Index.load(tmp_path / "missing.vdb")


def test_bad_arguments():
    with pytest.raises(ValueError):
        Index(0)
    with pytest.raises(ValueError):
        Index(8, M=1)
    idx = Index(8)
    with pytest.raises(ValueError):
        idx.add(data(3, 9))
