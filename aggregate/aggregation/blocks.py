"""blocks — the scale knobs for a large build: FJA-function blocking, member caps, chunked draws (configs.yml
`blocks`). Every knob is OFF by default, so an interview build is byte-identical with none of them:

    blocks.by = function     atoms and families carry a source-function orientation (data / people / things, the
                             atoms' `function` column); overlap pairs, disposer candidate lists, writer siblings and
                             cluster chunks stay inside one block
    blocks.member_cap = 40   the writer, the coverage check, duties and merge_or_separate see at most this many
                             members per family — the most prevalent, then the most central. Stamps and ledgers
                             still key on the FULL member set
    blocks.cluster_chunk     embed at cleanup, then draw both atoms and heads in bounded semantic chunks
    blocks.refile_scope = publishable   the disposer hears pile atoms only when two or more sources report them
"""
from __future__ import annotations

import heapq
from collections import Counter

import numpy as np

_VECTOR_BATCH = 256
_PROJECTION_DIM = 128
_FULL_VECTOR_BYTES = 128 * 1024**2
_SPLIT_SAMPLE = 1024


def block_by(ctx) -> str:
    return str(ctx.config.get("blocks.by", "") or "").strip()


def member_cap(ctx) -> int:
    return int(ctx.config.get("blocks.member_cap", 0) or 0)


def cluster_chunk(ctx) -> int:
    size = int(ctx.config.get("blocks.cluster_chunk", 0) or 0)
    if size < 0 or size == 1:
        raise ValueError("blocks.cluster_chunk must be 0 (off) or at least 2")
    return size


def refile_scope(ctx) -> str:
    return str(ctx.config.get("blocks.refile_scope", "") or "").strip()


def function_of(ctx, members) -> str:
    """The majority source-function of a family's members, or "" when unknown or blocking is off."""
    if block_by(ctx) != "function":
        return ""
    meta = ctx.atoms.meta
    c = Counter(meta.get(m, {}).get("function", "") for m in members)
    c.pop("", None)
    return c.most_common(1)[0][0] if c else ""


def duty_of(ctx, members) -> str:
    meta = ctx.atoms.meta
    c = Counter(meta.get(m, {}).get("duty", "") for m in members)
    c.pop("", None)
    return c.most_common(1)[0][0] if c else ""


def same_block(ctx, fa, fb) -> bool:
    """May two things be compared? Yes unless blocking is on and both carry DIFFERENT known functions."""
    return block_by(ctx) != "function" or not fa or not fb or fa == fb


def _vector_batches(ctx, labels):
    """Read only one batch of full-width vectors at a time, even for a very large family."""
    for start in range(0, len(labels), _VECTOR_BATCH):
        batch = labels[start:start + _VECTOR_BATCH]
        yield batch, ctx.judges.embed(batch)


def _centroid(ctx, labels):
    total = sum(np.sum([vectors[s] for s in batch], axis=0)
                for batch, vectors in _vector_batches(ctx, labels))
    return total / (np.linalg.norm(total) or 1.0)


def cap_members(ctx, atoms, cap=None):
    """Show the most prevalent members, breaking ties by cosine to the family centroid."""
    cap = member_cap(ctx) if cap is None else cap
    atoms = sorted(set(atoms))
    if not cap or len(atoms) <= cap:
        return atoms
    sources = ctx.atoms.sources
    center = _centroid(ctx, atoms)
    scores = ((-len(sources.get(a, ())), -float(vectors[a] @ center), a)
              for batch, vectors in _vector_batches(ctx, atoms) for a in batch)
    return sorted(a for _, _, a in heapq.nsmallest(cap, scores))


def _features(ctx, labels, rng):
    """Keep full vectors for small blocks. For large ones, use a single seeded Gaussian
    projection across batches. A million projected float32 rows take 488 MiB."""
    projection = None
    start = 0
    for batch, vectors in _vector_batches(ctx, labels):
        rows = np.asarray([vectors[s] for s in batch], dtype=np.float32)
        if start == 0:
            width = rows.shape[1]
            if width > _PROJECTION_DIM and len(labels) * width * rows.itemsize > _FULL_VECTOR_BYTES:
                projection = rng.standard_normal((width, _PROJECTION_DIM), dtype=np.float32)
                width = _PROJECTION_DIM
            features = np.empty((len(labels), width), dtype=np.float32)
        if projection is not None:
            rows = rows @ projection
            rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        features[start:start + len(batch)] = rows
        start += len(batch)
    return features


def _bisect(features, ids, rng):
    """Fit two spherical centroids on a bounded sample, then score the whole node in batches."""
    sample_ids = rng.choice(ids, size=_SPLIT_SAMPLE, replace=False) if len(ids) > _SPLIT_SAMPLE else ids
    sample = features[sample_ids]
    a = sample[rng.integers(len(sample))]
    b = sample[(sample @ a).argmin()]
    direction = a - b
    previous = None
    for _ in range(10):
        left = sample @ direction >= 0
        if left.all() or not left.any() or np.array_equal(left, previous):
            break
        previous = left
        a, b = sample[left].mean(axis=0), sample[~left].mean(axis=0)
        direction = a / (np.linalg.norm(a) or 1.0) - b / (np.linalg.norm(b) or 1.0)

    scores = np.empty(len(ids), dtype=np.float32)
    for start in range(0, len(ids), _SPLIT_SAMPLE):
        batch = ids[start:start + _SPLIT_SAMPLE]
        scores[start:start + len(batch)] = features[batch] @ direction
    left = scores >= 0
    # Limit depth even with identical vectors or an isolated outlier. Stable ties follow label order.
    if not len(ids) / 4 <= left.sum() <= 3 * len(ids) / 4:
        order = np.argsort(scores, kind="stable")
        left[:] = False
        left[order[:len(ids) // 2]] = True
    return ids[left], ids[~left]


def kmeans_chunks(ctx, labels, chunk, seed=None):
    """Bisect until every leaf fits a text draw. No pairwise or corpus-by-centroid matrix."""
    labels = sorted(set(labels))
    if chunk <= 0 or len(labels) <= chunk:
        return [labels]
    rng = np.random.default_rng(ctx.config.get("seed", 0) if seed is None else seed)
    features = _features(ctx, labels, rng)
    pending = [np.arange(len(labels))]
    chunks = []
    while pending:
        ids = pending.pop()
        if len(ids) <= chunk:
            chunks.append([labels[i] for i in ids])
        else:
            pending.extend(_bisect(features, ids, rng))
    return chunks


def assign_nearest(ctx, orphans, parts):
    """{orphan: index of the part whose shown members' centroid is nearest}. Empty parts are never chosen."""
    orphans, parts = list(orphans), [list(p) for p in parts]
    if not orphans or not any(parts):
        return {}
    centers = {i: _centroid(ctx, p) for i, p in enumerate(parts) if p}
    return {o: max(centers, key=lambda i: float(vectors[o] @ centers[i]))
            for batch, vectors in _vector_batches(ctx, orphans) for o in batch}


def publishable_pile(ctx, pile, min_prev=2):
    """The pile atoms the disposer should hear: with refile_scope=publishable, those with >= min_prev sources."""
    if refile_scope(ctx) != "publishable":
        return list(pile)
    W = ctx.atoms.sources
    return [a for a in pile if len(W.get(a) or ()) >= min_prev]
