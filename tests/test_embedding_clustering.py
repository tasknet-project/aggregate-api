"""Cleanup -> persistent embeddings -> bounded, source-preserving text draws, all offline."""
from types import SimpleNamespace

import numpy as np
import pytest

from aggregate import Aggregator, Atoms, Config
from aggregate.aggregation import blocks, cluster, refile
from aggregate.cache import Embeddings
from aggregate.processing.normalize import _Pass


class Client:
    """Return indexed results in reverse order to exercise the provider/cache boundary."""

    def __init__(self):
        self.embeddings = self
        self.calls = []

    def create(self, model, input):
        self.calls.append(list(input))
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[3, 0] if s.startswith("A") else [0, 2])
                                     for i, s in reversed(list(enumerate(input)))])


def test_process_embeds_only_cleaned_distinct_tasks(tmp_path, monkeypatch):
    cfg = Config.load(blocks={"cluster_chunk": 2})
    client = Client()
    agg = Aggregator(cfg, client=client, workdir=tmp_path)

    def fake_pass(self, tagged):
        if self.name == "filter":
            return {r["id"]: {"keep": r["text"] != "junk"} for r in tagged}
        if self.name == "normalize":
            return {r["id"]: {"normalized": "Arrange BrandName files."} for r in tagged}
        assert self.name == "brand"
        return {r["id"]: {"scrubbed": "Arrange files."} for r in tagged}

    monkeypatch.setattr(_Pass, "call", fake_pass)
    rows = [{"task": s, "status": "added", "source": "1"} for s in ("raw", "repeat", "junk")]
    atoms = agg.process({"first": rows, "second": rows})
    assert atoms.sources == {"Arrange files.": {"first:1", "second:1"}}
    assert len(atoms.rows) == 2 and client.calls == [["Arrange files."]]
    assert not agg.context().embeddings._mem
    assert agg.process(rows).tasks == ["Arrange files."]
    assert len(client.calls) == 1


def test_cleaned_atoms_to_semantic_draws_across_restarts(tmp_path, monkeypatch):
    cfg = Config.load(blocks={"cluster_chunk": 2})
    client = Client()
    rows = [{"source": s, "task": t} for s, t in
            [("1", "A1"), ("1", "B1"), ("1", "A1"), ("3", "B2"), ("3", "A2"), ("4", "A2")]]
    atoms = Aggregator(cfg, workdir=tmp_path, client=client).process(rows)
    assert atoms.sources["A2"] == {"3", "4"} and len(atoms.rows) == 5
    assert client.calls == [["A1", "B1", "B2", "A2"]]
    atoms.write(tmp_path / "atoms.csv")
    ctx = Aggregator(cfg, workdir=tmp_path, client=client).context(Atoms.read(tmp_path / "atoms.csv"))
    draws = []

    def draw(ctx, labels):
        draws.append(sorted(labels))
        if sorted(labels) == ["A", "B"]:
            return []  # leave both heads intact
        return [{"head": labels[0][0], "members": labels}]

    monkeypatch.setattr(cluster, "group", draw)
    art = cluster.propose(ctx, cluster.seed(ctx))
    assert sorted(draws) == [["A", "B"], ["A1", "A2"], ["B1", "B2"]]
    assert {f["head"]: f["sources"] for f in art["core"]} == {"A": ["1", "3", "4"], "B": ["1", "3"]}
    assert len(client.calls) == 1 and not art["released"]


def test_default_and_invalid_chunk_sizes(agg):
    assert agg.process([{"source": "s1", "task": "A"}]).tasks == ["A"]
    assert not agg.context().embeddings.dir.exists()
    for size in (1, -1):
        agg.config["blocks"]["cluster_chunk"] = size
        with pytest.raises(ValueError, match="cluster_chunk"):
            agg.process([])


def test_embedding_batches_resume_and_bound_memo(tmp_path, monkeypatch):
    client = Client()
    store = Aggregator(client=client, workdir=tmp_path).context().embeddings
    monkeypatch.setattr(Embeddings, "BATCH", 2)
    monkeypatch.setattr(Embeddings, "MEM_LIMIT", 1)
    create = client.create

    def incomplete(model, input):
        return create(model, input) if "A2" not in input else SimpleNamespace(data=[])

    monkeypatch.setattr(client, "create", incomplete)
    with pytest.raises(ValueError, match="indices"):
        store.warm(["A1", "B1", "A2", "B2"])
    monkeypatch.setattr(client, "create", create)
    vectors = store(["A1", "B1", "A2", "B2"])
    assert client.calls == [["A1", "B1"], ["A2", "B2"]]
    assert len(store._mem) <= 1
    assert np.array_equal(vectors["B1"], [0, 1]) and np.array_equal(vectors["A2"], [1, 0])


def test_hard_cap_and_reproducibility_on_skewed_vectors(ctx, monkeypatch):
    labels = [str(i) for i in range(2100)]
    sizes = []

    def embed(batch):
        sizes.append(len(batch))
        return {s: [1, 0] if s != "0" else [0, 1] for s in batch}

    monkeypatch.setattr(ctx.judges, "embed", embed)
    chunks = blocks.kmeans_chunks(ctx, labels, 31)
    assert chunks == blocks.kmeans_chunks(ctx, reversed(labels), 31)
    assert max(sizes) <= 256 and max(map(len, chunks)) <= 31
    assert sorted(s for c in chunks for s in c) == sorted(labels)


def test_multiple_heading_rounds_never_cross_functions(ctx, monkeypatch):
    ctx.config["blocks"].update(cluster_chunk=4, by="function")
    ctx.atoms = Atoms({"task": f"{fn}{i}", "source": str(i), "function": fn}
                      for fn in ("data", "people") for i in range(64))
    monkeypatch.setattr(ctx.judges, "embed", lambda batch: {s: [1, 0] for s in batch})
    seen = []

    def draw(ctx, labels):
        assert len({s[0] for s in labels}) == 1 and len(labels) <= 4
        seen.append(len(labels))
        return [{"head": min(labels) + "!", "members": labels}]

    monkeypatch.setattr(cluster, "group", draw)
    art = cluster.propose(ctx, cluster.seed(ctx))
    assert len(seen) == 2 * (16 + 4 + 1)
    assert [f["function"] for f in art["core"]] == ["data", "people"]
    assert all(f["prevalence"] == len(f["members"]) == 64 for f in art["core"])
    assert not art["released"]


def test_nonshrinking_heads_and_omitted_atoms(ctx, monkeypatch):
    ctx.config["blocks"]["cluster_chunk"] = 4
    monkeypatch.setattr(ctx.judges, "embed", lambda batch: {s: [1, 0] for s in batch})
    seen = []

    def draw(ctx, labels):
        seen.extend(labels)
        if labels[0].startswith("H"):
            return []
        return [{"head": "H" + labels[0], "members": labels[:-1]}]

    monkeypatch.setattr(cluster, "group", draw)
    groups = cluster.group_chunked(ctx, [f"{i:02}" for i in range(32)])
    assert len(seen) == 32 + 8
    assert sorted(m for g in groups for m in g["members"]) == [f"{i:02}" for i in range(32) if i % 4 != 3]


def test_large_families_and_next_cycle_read_vectors_in_batches(ctx, monkeypatch):
    ctx.config["blocks"]["cluster_chunk"] = 512
    labels = [f"A{i:04}" for i in range(2100)]
    sizes = []

    def embed(batch):
        sizes.append(len(batch))
        return {s: np.array([1., 0.]) for s in batch}

    monkeypatch.setattr(ctx.judges, "embed", embed)
    assert blocks.cap_members(ctx, labels, 4) == labels[:4]
    assert blocks.assign_nearest(ctx, labels, [[], ["A"]]) == dict.fromkeys(labels, 1)
    assert max(sizes) <= 256
    sizes.clear()
    monkeypatch.setattr(ctx.judges, "covers_all", lambda jobs: dict.fromkeys(jobs, False))
    missing, off_home = refile.excluded(ctx, [{"statement": "A", "members": []}], labels)
    assert missing == labels and list(off_home) == labels
    assert sizes == [1025, 1025, 53]  # 1024 atoms per scan plus the statement


def test_large_pile(tmp_path, monkeypatch):
    """Set AGGREGATE_TEST_SOURCES=1000000 to exercise 2.1M distinct atoms and the real disk cache."""
    import os
    from tempfile import TemporaryDirectory

    n = int(os.environ.get("AGGREGATE_TEST_SOURCES", "1000"))
    count = 2 * n + (n + 9) // 10
    rows = ({"source": str(i), "task": f"Task {3*i + j}", "status": "extracted"}
            for i in range(n) for j in range(3 if i % 10 == 0 else 2))
    rng = np.random.default_rng(42)
    centers = rng.standard_normal((100, 256), dtype=np.float32)
    embedded = 0
    sizes = []

    def create(model, input):
        nonlocal embedded
        assert len(input) <= 256
        embedded += sum(s.startswith("Task ") for s in input)
        batch = centers[[int(s.split()[-1]) % len(centers) for s in input]]
        vectors = batch + rng.standard_normal(batch.shape, dtype=np.float32) * 0.1
        return SimpleNamespace(data=[SimpleNamespace(embedding=v) for v in vectors])

    def draw(ctx, labels):
        sizes.append(len(labels))
        return [{"head": "Group " + min(labels).split()[-1], "members": labels}]

    monkeypatch.setattr(cluster, "group", draw)
    if n == 1000:
        monkeypatch.setattr(blocks, "_FULL_VECTOR_BYTES", 1024**2)  # exercise projection on small CI runs too
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    cfg = Config.load(blocks={"cluster_chunk": 512})
    with TemporaryDirectory(dir=tmp_path) as workdir:
        atoms = Aggregator(cfg, workdir=workdir, client=client).process(rows)
        assert embedded == count
        ctx = Aggregator(cfg, workdir=workdir, client=client).context(atoms)
        art = cluster.propose(ctx, cluster.seed(ctx))
    print(f"{embedded:,} distinct atoms, {len(sizes):,} text draws, largest {max(sizes)}")
    assert embedded == count and max(sizes) <= 512
    assert not art["released"] and len(art["core"]) == 1
    assert len(art["core"][0]["members"]) == count
    assert art["core"][0]["prevalence"] == n
