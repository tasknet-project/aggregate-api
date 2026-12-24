"""cluster — draw the occupation's task FAMILIES over a pile of atoms, and apply the source floor.

    build = cluster.seed(ctx)                 # fresh: empty core, every atom in the pile
    build = cluster.propose(ctx, build)       # draw over the pile, append the new families (head-only)
    n_new = len(build["draw_pile_log"]["founded"])

Each call sees a pile or one semantic chunk (prompts/aggregation/cluster/cluster.txt) and returns
`[{"head", "members"}]`; the same partitioner serves the first round of a fresh build (the whole corpus) and
every later round (what refile left). It may leave atoms UNFILED by design — that pile is what the next round
reads. A family publishes only on min_sources distinct sessions; survivors are appended head-only for
synthesize to write and the hearings to judge. Draw variance is real (~15-20% per draw), which is why an
adopted list is amended rather than redrawn.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict

from .. import families
from ..cache import NoCache
from ..engine import bare_model
from ..lib import bounded_map, sha256
from . import blocks

SEP = "␟"


def _ladder(max_out, effort, max_cap=128000):
    """The truncation rungs: raise the cap at the configured effort FIRST, degrade effort only last. No rung asks
    for more than `max_cap` (the model's completion limit, models.cluster.max_out_cap) unless max_out already does."""
    big = min(max_out * 3, max(max_cap, max_out)) if max_cap else max_out * 3
    return ([(max_out, effort), (big, effort), (big, "low")] if effort != "low"
            else [(max_out, "low"), (big, "low")])


def chat(ctx, prompt, max_out, tag, model=None, effort=None, cache_prefix=None):
    """One call, retried up the ladder on truncation. -> (content, the effort that produced it). Shared with
    the writer — the package's only call path that escalates on `finish_reason == "length"`."""
    model = model or ctx.model("cluster")
    effort = effort or ctx.effort("cluster")
    timeout = int(ctx.config.get("models.cluster.timeout_s", 300))
    if cache_prefix and bare_model(model).startswith("claude") and prompt.startswith(cache_prefix):
        content = [{"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": prompt[len(cache_prefix):]}]
    else:
        content = prompt
    rungs = _ladder(max_out, effort, int(ctx.config.get("models.cluster.max_out_cap", 128000) or 0))
    for i, (cap, eff) in enumerate(rungs):
        kw = {**ctx.engine.chat_kwargs(model, cap, effort=eff), "timeout": timeout}
        r = ctx.engine.create(model, [{"role": "user", "content": content}], **kw)
        if r.choices[0].finish_reason != "length":
            return r.choices[0].message.content or "", eff
        nxt = rungs[i + 1] if i + 1 < len(rungs) else None
        print(f"  chat[{tag}]: truncated at cap={cap:,} effort={eff}"
              + (f" — retrying at cap={nxt[0]:,} effort={nxt[1]}" if nxt else " — no retry left"), file=sys.stderr)
    raise RuntimeError(f"{model} hit the output cap ({max_out}) at every effort")


def _items(labels):
    return "\n".join(f"{i}. {lab}" for i, lab in enumerate(labels, 1))


def _parse_groups(content, labels):
    """"<heading> :: 3, 7, 12" lines -> [{"head", "members"}]; one atom, one family."""
    out, seen_heads, claimed, junk = [], set(), set(), []
    for line in (content or "").splitlines():
        line = line.strip().lstrip("-•*").strip()
        if "::" not in line:
            continue
        parts = line.split("::")
        head = parts[0].strip().rstrip(".")
        pos = parts[-1]
        if not head or head in seen_heads:
            continue
        members = []
        for tok in re.split(r"[,;\s]+", pos.strip()):
            tok = tok.strip(".:;()[]").strip()
            if not tok:
                continue
            nums = []
            if tok.isdigit():
                nums = [int(tok)]
            elif (m := re.fullmatch(r"(\d+)\s*[-–—]\s*(\d+)", tok)):
                a, b = int(m.group(1)), int(m.group(2))
                nums = list(range(a, b + 1)) if a <= b <= a + 200 else []
            if not nums:
                junk.append(tok)
                continue
            for n in nums:
                if 1 <= n <= len(labels) and (lab := labels[n - 1]) not in claimed and lab not in members:
                    members.append(lab)
        if not members:
            continue
        seen_heads.add(head)
        claimed.update(members)
        out.append({"head": head, "members": sorted(members)})
    if junk:
        print(f"  _parse_groups: {len(junk)} unparsed member token(s) discarded: {', '.join(sorted(set(junk))[:8])}",
              file=sys.stderr)
    return out


def group(ctx, task_labels):
    """ONE clustering draw: families AND their members from a single call -> [{"head", "members"}].
    The memo section and key prefix are historical ("rollup_decompose_groups", "DECOMPOSEG") and must stay."""
    model, effort = ctx.model("cluster"), ctx.effort("cluster")
    template = ctx.prompt("cluster", occupation=ctx.occupation)
    labels = sorted(task_labels)
    items = _items(labels)
    cap = max(int(ctx.config.get("models.cluster.max_out_min", 32000)),
              int(ctx.config.get("models.cluster.max_out_per_atom", 120)) * len(labels))
    if int(ctx.config.get("models.cluster.max_out_cap", 128000) or 0):  # never above the model's completion limit
        cap = min(cap, int(ctx.config.get("models.cluster.max_out_cap", 128000)))
    key = sha256(SEP.join(["DECOMPOSEG", model, effort, str(cap), sha256(template), items]))

    def compute():
        content, eff = chat(ctx, template.replace("$items", items), cap, "draw")
        got = _parse_groups(content, labels)
        if eff != effort:
            print(f"  group: DEGRADED to effort={eff}; using it but NOT caching it", file=sys.stderr)
            return NoCache(got)
        return got
    return ctx.cache.memo("rollup_decompose_groups", key, compute)


def _draw_chunks(ctx, labels, chunk):
    """Run bounded text draws in deterministic chunk order, including for large sets of heads."""
    if len(labels) <= chunk:
        yield from group(ctx, sorted(labels)) or []
        return
    chunks = blocks.kmeans_chunks(ctx, labels, chunk)
    print(f"  group_chunked: {len(labels):,} labels in {len(chunks):,} chunks", file=sys.stderr, flush=True)
    draws = bounded_map(lambda part: group(ctx, part) or [], chunks, ctx.workers_for("cluster"))
    for groups in draws:
        yield from groups


def _draw_block(ctx, labels, chunk):
    """Reconcile across leaves before applying the source floor. Each level maps heads back
    to original atoms. Omitted heads keep their members, omitted atoms stay in the pile."""
    if len(labels) <= chunk:
        return group(ctx, labels) or []
    by_head = defaultdict(list)
    for g in _draw_chunks(ctx, labels, chunk):
        by_head[g["head"]].extend(g["members"])

    # A model can leave almost everything separate. Bound the number of levels even if
    # only one pair merges per round, and stop immediately when there is no reduction.
    for _ in range(len(by_head).bit_length()):
        if len(by_head) < 2:
            break
        count = len(by_head)
        merged = defaultdict(list)
        for g in _draw_chunks(ctx, list(by_head), chunk):
            parts = [h for h in g["members"] if h in by_head]
            if parts:
                head = g["head"] if len(parts) > 1 else parts[0]
                for h in parts:
                    merged[head].extend(by_head.pop(h))
        for h, members in by_head.items():
            merged[h].extend(members)
        by_head = merged
        if count <= chunk or len(by_head) >= count:
            break
    return [{"head": head, "members": sorted(members)} for head, members in by_head.items()]


def group_chunked(ctx, pile):
    """Embed and partition the pile before text clustering, keeping all draws within function blocks."""
    chunk = blocks.cluster_chunk(ctx)
    if not chunk:
        return group(ctx, pile) or []
    if blocks.block_by(ctx) != "function":
        return _draw_block(ctx, pile, chunk)
    meta = ctx.atoms.meta
    by_fn = defaultdict(list)
    for a in pile:
        by_fn[meta.get(a, {}).get("function", "")].append(a)
    return [g for fn in sorted(by_fn) for g in _draw_block(ctx, by_fn[fn], chunk)]


def admit(groups, sources, min_sources, floor=None):
    """Apply the source floor -> (kept, thin). `floor(head, sources) -> bool` is the rule (ctx.floor.clears,
    aggregation/floor.py); without it, min_sources distinct sources."""
    kept, thin = [], []
    for g in groups:
        w = sorted({w for m in g["members"] for w in sources[m]})
        rec = {"sid": families.new_sid(), "head": g["head"], "members": g["members"], "sources": w, "prevalence": len(w)}
        ok = floor(g["head"], w) if floor is not None else len(w) >= min_sources
        (kept if ok else thin).append(rec)
    return kept, thin


def seed(ctx) -> dict:
    """A FRESH seed artifact: empty core, every corpus atom in the pile."""
    atoms = ctx.atoms
    return {"meta": {"occupation": ctx.occupation, "code": atoms.code, "title": atoms.title,
                     "model": ctx.model("cluster"), "effort": ctx.effort("cluster"), "min_sources": ctx.min_sources,
                     "n_atoms": len(atoms), "prompt": sha256(ctx.prompt("cluster", occupation="$OCC"))[:12],
                     **({"instruments": {i: {"sources": n, "floor": ctx.floor.need(i)} for i, n in ctx.floor.sizes.items()}}
                        if ctx.floor.multi else {})},
            "core": [], "released": sorted(atoms.tasks)}


def propose(ctx, build) -> dict:
    """Draw families over the build's PILE and append the survivors as head-only families. Consumed atoms leave
    the pile; the rest stay; nothing is written for the new families here. Reconciles with the corpus first:
    atoms ingested since the seed enter the pile, members the corpus no longer has leave their family.
    Mutates and returns build, with `draw_pile_log` for this round and `draw_log` appended."""
    core = build["core"]
    W = ctx.atoms.sources
    corpus = set(W)
    known = {m for f in core for m in f["members"]} | {a for k in families.LEFTOVERS for a in build.get(k) or []}
    new = sorted(corpus - known)
    gone = sorted(known - corpus)
    if gone:
        gs = set(gone)
        for f in core:
            f["members"] = [m for m in f["members"] if m not in gs]
        for k in families.LEFTOVERS:
            if build.get(k):
                build[k] = sorted(set(build[k]) - gs)
        core[:] = [f for f in core if f["members"]]
    if new:
        build["released"] = sorted(set(build.get("released") or []) | set(new))
    build.setdefault("meta", {})["n_atoms"] = len(corpus)
    filed = {m for f in core for m in f["members"]}
    pile = [a for a in families.pile(build) if a not in filed]
    founded = []
    if len(pile) >= 2:
        groups = group_chunked(ctx, pile)
        fl = ctx.floor
        if fl.multi:
            fl.prefill([(g["head"], {w for m in g["members"] for w in W.get(m) or ()}) for g in groups])
        fams, _thin = admit(groups, W, ctx.min_sources,
                            floor=fl.clears if fl.multi else None)
        consumed = set()
        for f in fams:
            ms = sorted(set(f["members"]) - consumed - filed)
            if len(ms) < 2:
                continue
            core.append({"sid": families.new_sid(), "head": f["head"], "members": ms, "sources": f["sources"],
                         "prevalence": f["prevalence"], "founded_by": "cluster --over-pile",
                         **({"function": blocks.function_of(ctx, ms), "duty": blocks.duty_of(ctx, ms)}
                            if blocks.block_by(ctx) else {})})
            consumed.update(ms)
            founded.append(f["head"])
        for k in families.LEFTOVERS:
            if build.get(k):
                build[k] = sorted(set(build[k]) - consumed)
    families.recount(ctx, core)
    entry = {"pile": len(pile), "founded": founded, "corpus_new": len(new), "corpus_gone": gone}
    build["draw_pile_log"] = entry
    build.setdefault("draw_log", []).append({"round": len(build.get("draw_log") or []) + 1, **entry})
    return build
