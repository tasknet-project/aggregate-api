# TaskNet-aggregate

Aggregate takes a table of raw task statements (interviews, job postings, anything a source
turns into atoms), cleans them, groups them into families, and writes one statement per family. It is agnostic to the
source of the statements. Repositories that produce statements from different sources can include this package to write the list.

The code builds on the work for interviews in *Building Occupational Task Inventories from Worker Interviews
at Scale* (Wang, Haupt, Robinson, Lewis, Brynjolfsson, Yang, 2026). MIT.

## Install

```bash
pip install 'tasknet-aggregate @ git+https://github.com/S-ONET/aggregate.git@v0.1.1'   # the import name is `aggregate`
```

## Building a task list

A build starts from the task statements the sources reported, as rows, and ends with a list of statements, each
backed by the original sources clustered under it.

```python
import openai
from aggregate import Aggregator, Atoms, Config

cfg = Config.load("configs.yml")          # to overwrite defaults, e.g. the models or the source floor
agg = Aggregator(cfg, client=openai.OpenAI(), workdir="results/lawyers")

atoms = agg.process(rows)                 # generate atoms from "raw" task rows: split, filter, rewrite, debrand, deduplicate
atoms = Atoms.read("atoms.csv")           # or read them in from a file
build = agg.build(atoms)                  # the list; every invariant is checked before it returns
```

### Rows

A row is one thing one source said they do. A source is whoever reported the task, e.g., an interviewed worker, an
employer's posting, or a work observation. `occupation` is any
code the data uses (which may or may not be SOC) and `title` is the occupation's name, which the prompts are rendered with. 

```python
rows = [
    {"source": "s17", "task": "I draft motions and file them with the court", "occupation": "23-1011.00", "title": "Lawyers", "status": "added"},
    {"source": "s17", "task": "Advising clients on whether to settle",         "occupation": "23-1011.00", "title": "Lawyers", "status": "edited"},
    {"source": "s42", "task": "Draft motions for filing.",                      "occupation": "23-1011.00", "title": "Lawyers", "status": "confirmed"},
]
```

### Atoms

`agg.process` rewrites each row into a verb-led statement, drops non-tasks, and removes exact duplicates
within a source. An atom is one distinct task text plus the set of sources that reported it; the table has one
row per (source, task). It is a CSV you can keep and hand around:

```
source,task,occupation,title,status,original
s17,Draft motions and file them with the court.,23-1011.00,Lawyers,added,I draft motions and file them with the court
s17,Advise clients on whether to settle.,23-1011.00,Lawyers,edited,Advising clients on whether to settle
s42,Draft motions and file them with the court.,23-1011.00,Lawyers,confirmed,Draft motions for filing.
```

Optional columns `duty, function, level, verb, object` carry structured task fields an extractor can
fill (`prompts/shared/fja_hta.txt` defines them, and they are used in a posting example repo); 
the chain uses `function` to keep comparisons within one
worker function when `blocks.by: function` is set. `Atoms.read` also accepts the older column names
(`session_id` or `worker`, `task_name`, `onet_code`, `onet_title`) from interviews.

### Embedding-based clustering at scale (WildChat)

Suppose you have extracted a list of atomic tasks per [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M)
conversation and selected the conversations for one occupation. Extraction happens outside the API.
In this illustrative example each chat is one source, even if it reports several tasks.

```python
from aggregate import Aggregator, Config

chat_ids = ["c17", "c23", "c42"]  # stable IDs from your extraction
tasks_by_chat = [
    ["Draft a motion.", "Review a contract."],
    ["Prepare motions for filing."],
    ["Check a contract for risks.", "Draft a motion."],
]
rows = (
    {"source": source, "title": "Lawyers", "task": task.strip(), "status": "extracted"}
    for source, tasks in zip(chat_ids, tasks_by_chat, strict=True)
    for task in tasks if task.strip()
)
cfg = Config.load(blocks={"cluster_chunk": 512, "member_cap": 40}, batch={"items": True})
agg = Aggregator(cfg, workdir="results/lawyers")
atoms = agg.process(rows)  # deduplicate and embed the cleaned tasks
build = agg.build(atoms)   # k-means, then iterative language-model clustering
```

With `blocks.cluster_chunk` enabled, `process` embeds each distinct task after cleanup. The
`extracted` status above skips rewriting already-cleaned atoms. With `added`, `edited` or `confirmed`,
embedding follows normalization and debranding. Each batch of up to 256 vectors is saved in SQLite
under `cache_dir`. Reuse that directory and `models.embed` across runs. A build from CSV fills
missing embeddings on demand.

At an assumed 2.1 tasks per chat and 20 tokens per task, each chat contributes about 42 tokens of
task text. A million chats yield about 2.1 million task rows before deduplication.
A full 512-task clustering call would contain roughly 10,240 tokens of task text, plus numbering
and instructions. The limit counts items, so reduce it for longer tasks. Conversation transcripts
never enter the clustering prompt.

On each cycle, piles above the limit are split by bisecting spherical k-means before the text model
groups tasks. Oversized sets of proposed headings go through the same bounded process. The source
floor applies after reconciliation. Small piles like the example fit in one draw. The default
`cluster_chunk: 0` keeps the original single draw and skips cleanup-time embedding.

For large blocks the partitioner uses a seeded 128-dimensional projection (about 488 MiB per million
distinct tasks). Allow additional memory for rows and source sets. The SQLite cache stores the
original vectors at four bytes per dimension, about 25.8 GB before indexes and overhead for
2.1 million distinct tasks at 3,072 dimensions. `member_cap` limits the examples shown to the
writer and judges. Coverage checks can still require a model verdict per task.

### The build

`agg.build` returns a dict and saves it as `workdir/build.json`. `core` holds one entry per published family:
its statement, the atoms it covers (`members`), the sources behind them and their count (`prevalence`), and
two stamps. Atoms that reached no family sit in the pile (`released`, `declined`, `dropped_atoms`,
`thin_members`); `meta.n_atoms` is what the two sides must add up to.

```json
{"meta": {"occupation": "Lawyers", "code": "23-1011.00", "n_atoms": 412, "min_sources": 2, "mode": "FRESH"},
 "core": [
   {"sid": "s_3f9a21c0",
    "statement": "Draft motions, briefs, and other pleadings for filing with the court.",
    "members": ["Draft motions and file them with the court.", "Write appellate briefs.", "..."],
    "sources": ["s17", "s42", "s63"], "prevalence": 3,
    "written_for": "7c1e…", "written_with": "a9f0…"},
   {"sid": "s_b07d4e11", "statement": "Advise clients on the risks and likely outcomes of settling a dispute.", "...": "..."}
 ],
 "released": ["Order office supplies for the practice.", "..."]}
```

The two stamps allow for caching: `written_for` is the hash of
the member set the statement was written for, and `written_with` the hash of the writer's prompt. A family
whose members and prompt both match its stamps is skipped; one whose members changed (an atom was filed in or
out) or whose prompt changed is written again. A family publishes only with `min_sources` distinct sources
behind it (2 by default; the postings runs use 3).

`aggregate.statements(build)` is the plain list of statements, in `core` order:

```python
["Draft motions, briefs, and other pleadings for filing with the court.",
 "Advise clients on the risks and likely outcomes of settling a dispute.",
 "Negotiate settlement terms with opposing counsel."]
```

### The client and the configuration

The client is anything with the OpenAI SDK's `chat.completions.create` and `embeddings.create`; pass
`router=lambda model: client` to route by model, or nothing to read the environment: `OPENAI_API_KEY`
(optionally `OPENAI_BASE_URL`), `CLAUDE_API_KEY` + `CLAUDE_BASE_URL` for `claude-*` models through an
OpenAI-compatible gateway (there is no default gateway), or one `LLM_API_KEY` + `LLM_BASE_URL` for every model.
Every model, threshold and batching knob is a key in `aggregate/configs.yml`; a file passed to `Config.load`
overlays those defaults by key, so a run that only changes the writer is a one-line file:

```yaml
models:
  write: {model: gpt-5.4}
```

### Several instruments

A list can be built from several kinds of data at once — interviews and job postings, say. Each kind is an
*instrument*, and each sees only part of the work: postings list what employers hire for and rarely the routine
nobody asks for; interviews hear the routine and rarely the credentials. So one floor for everything would
either drop posting-only duties for lack of interviews or keep tasks only one instrument could ever report.

Pass the atoms per instrument, and describe each instrument in the config:

```python
build = agg.build({"interview": Atoms.read("interviews.csv"), "posting": Atoms.read("postings.csv")})
atoms = agg.process({"interview": interview_rows, "posting": posting_rows})   # or process them per instrument
```

```yaml
min_sources: 2               # still required in all
instruments:
  interview:
    scope: Tasks a worker describes doing day to day, including routine and informal work.
    min_share: 0.05          # 5% of the interviews
  posting:
    scope: Duties an employer hires for and screens on; not routine a worker does unasked.
    min_sources: 3
    min_share: 0.01
```

`Atoms.combine` (which `build` and `process` call on a dict) adds an `instrument` column and namespaces each
source id as `interview:s17`, so ids from different instruments never collide; the same task text from two
instruments is one atom with sources from both. A scope judge (`models.scope`, `prompts/aggregation/scope/scope.txt`)
reads each instrument's `scope` text and decides, per statement, whether that instrument could be expected to
report the task. A family publishes when it has `min_sources` sources in all, is in scope for at least one
instrument, and, for **every** instrument it is in scope for, has `max(min_sources, ceil(min_share × that
instrument's sources))` of that instrument's sources (an instrument's `min_sources` defaults to 1). An
out-of-scope instrument asks nothing of the family. The same rule decides cluster's admissions, fusion's splits,
refile's demotions and the invariant check. Each published family carries `scope` (the verdict per instrument),
`scope_for` (the hash of the text judged) and `by_instrument` (its sources per instrument); `meta.instruments`
records each instrument's size and floor. With `instruments: {}` (the default) nothing changes and no scope call
is made.

## Evaluating a list

An evaluation compares lists of statements on data that was not used to build them. Each step takes the
lists to compare and the documents they are measured on; nothing is read from disk, and the first key of
`lists` is treated as ours. A comparison list is just a list of statements — O*NET's task list for the
occupation, a list another method built, an older adopted list:

```python
reference_statements = [
    "Prepare legal briefs and opinions, and file appeals in state and federal courts of appeal.",
    "Advise clients concerning business transactions, claim liability, advisability of prosecuting or defending lawsuits, or legal rights and obligations.",
    "Negotiate settlements of civil disputes.",
]
```

```python
import aggregate
from aggregate import DocSet

lists = {"ours": aggregate.statements(build), "reference": reference_statements}
heldout = DocSet.read("heldout.json")

agg.evaluate.coverage(lists, heldout)                       # share of held-out atoms a list describes, bootstrap over sourcestrap
agg.evaluate.silhouette(lists, heldout, pool=atoms.tasks)   # do held-out tasks group more tightly under one list?
agg.evaluate.incidence(lists, heldout)                      # documents x statements, PCA / CA, covariate correlations
agg.evaluate.crosswalk(lists["ours"], lists["reference"])   # each of our statements: new / refined / related
agg.evaluate.exclusivity(lists)                             # related pairs within a list
agg.evaluate.exposure(lists, title="Lawyers")               # AI-exposure rubrics per statement
agg.judges.covers(atom, statement)                          # the judges themselves, as an instrument
print(agg.usage())
```

### Held-out documents

A held-out document is one source — a worker's interview, an employer's posting — that was not among those
the list was built from, with the atoms extracted from it the same way the build's atoms were, and any
covariates known about it. `split` says whether the document was held out or was part of the build
(`construction`); the incidence step uses both.

```json
{"slug": "lawyers", "source": "postings", "docs": [
  {"id": "job_8812", "split": "heldout",
   "atoms": ["Draft discovery requests.", "Negotiate settlements with opposing counsel.", "Bill hours to client matters."],
   "meta": {"employer": "rcid:4471", "salary": 118000, "seniority": 4, "year": 2025}},
  {"id": "job_0193", "split": "construction", "atoms": ["Draft motions and file them with the court."], "meta": {"salary": 95000}}
]}
```

### What an evaluation returns

Every step returns a dict the caller saves or renders. Coverage, for instance, gives the share of held-out
atoms each list describes, the gap between lists with a bootstrap over sources (documents), and the per-atom
verdicts:

```python
{"available": True, "n_sources": 40, "n_tasks": 212, "k": {"ours": 47, "reference": 32},
 "cov": {"ours": 0.78, "reference": 0.61},
 "gaps": {"ours-reference": {"est": 0.17, "se": 0.034, "ci": [0.10, 0.24], "p": 0.0001, "n": 40}},
 "per_task": [{"source": "job_8812", "text": "Draft discovery requests.", "ours": True, "reference": False, "n_cover": {"ours": 2, "reference": 0}}, "..."]}
```

## Amending an adopted list

A build you have reviewed and adopted is `final.json`: a copy of a `build.json` made by you, never by the
chain. When new atoms arrive, pass that dict as `standing` and the chain seeds itself from it instead of
redrawing: standing families stay byte-identical, their statements are kept wherever the member sets still
match, and only the new atoms are clustered, heard and filed. A rebuild is then an amendment of what was
reviewed rather than a fresh opinion.

```python
final = json.loads(Path("results/lawyers/final.json").read_text())
build = agg.build(atoms, standing=final)
```

## How the chain works

cluster → write → split → write → merge / sharpen → split the merged families → write → refile, repeated until cluster proposes no new family
that clears the source floor (cycle 1 always runs in full), capped at `chain.max_cycles`. Every judge
verdict is memoised on (model, prompt hash, inputs) under `cache_dir`, so a rebuild is nearly free, and the
ledgers under `workdir/ledgers/` replay settled hearings. Cache keys are an interface:
`tests/test_cache_keys.py` pins every recipe to what earlier builds paid for.

## Files

| | |
|---|---|
| `aggregate/configs.yml` | every knob and its default |
| `config.py`, `prompts.py`, `engine.py`, `cache.py`, `context.py` | the infrastructure every stage receives as one `Context` |
| `atoms.py` | the atoms table (`source, task, occupation, title, status, original`) |
| `judges.py` | `covers`, `overlaps`, `duties`, `dispose`, `merge_or_separate`, `sharpen`, `writing_defects`, `relation`, `embed` |
| `aggregation/` | `cluster`, `synthesize`, `fusion`, `overlap`, `refile`, `verify`, `blocks`, and `chain.build` |
| `processing/` | `normalize`, `dedup`, `condense`, `lines` |
| `evaluate/` | `coverage`, `silhouette`, `incidence`, `crosswalk`, `exclusivity`, `occupational`, `exposure`, `equal_length`, `discovery` |
| `prompts/` | every prompt, by bare name; `prompt_set: fja` picks `<name>_fja.txt` variants |
| `tests/` | the offline suite; `test_cache_keys.py` is the key guard |
