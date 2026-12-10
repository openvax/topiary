# AGENTS.md — topiary

Guide for coding agents working in `topiary`. Read this before touching code.
---

## Golden Rules

1. **Never commit to `master`.** Always `git checkout -b <feature-branch>` before editing and land via PR.
2. **Every PR bumps the version.** Even doc-only or tooling PRs get at minimum a patch bump in `topiary/__init__.py`, committed in the PR itself.
3. **"Done" means merged AND deployed to PyPI.** Never stop at merge. After CI is green and the PR merges, pull a clean `master` and run `./deploy.sh` (takes no arguments; reads `topiary.__version__`). See `RELEASING.md` for full details. Verify the new version is live on PyPI (`pip index versions topiary`). Skipping deploy = task not done.
4. **File problems as issues — don't silently work around them.** If you hit a bug here or in a sibling OpenVax / PIRL-UNC repo, open a GitHub issue on the owning repo and link it from the PR.
5. **After a PR ships, triage and look for the next block of work.** Close superseded issues as you notice them, then read open issues across the relevant OpenVax repos and prioritize foundational changes that unblock downstream libraries.
---

## OpenVax Ecosystem Standards

- **Universal dependency floors**: Python **3.11+**, **NumPy 2+ (`numpy>=2,<3`)**, and **Pandas 3+ (`pandas>=3,<4`)** (for packages that use NumPy/Pandas). Do not add or preserve Python <3.11, NumPy 1.x, or Pandas 2.x compatibility shims.
- **Reuse shared OpenVax libraries**:
  - Use **`datacache`** for downloading, caching, and managing external files or datasets — do not reimplement ad-hoc download/cache logic.
  - Use **`mhcgnomes`** for parsing, normalizing, and classifying MHC allele, gene, and species names — never use `startswith("HLA-")` or string/regex hacks (alleles are not always human).
  - Reuse sibling OpenVax libraries (`pyensembl`, `varcode`, `isovar`, `mhctools`, `topiary`, `mhcseqs`, `gtfparse`, `serializable`, `orfdata`, `oncoref`, etc.) rather than duplicating their logic downstream.
- **Simple Python API + thin CLI**: Design a clean, composable Python API first, and expose user workflows through the `topiary` CLI calling that API. Avoid proliferating one-off scripts in `scripts/` or the repo root — promote reusable workflows into the library API and CLI, and delete superseded one-offs.
- **Living Technical Report & Preprints**:
  - Maintain a **living Technical Report** (e.g., `docs/technical-report.md` or `docs/technical-report/`) covering architecture, scientific methods, data sources, benchmarks/validation, and design decisions. Stamp it with the **package version and date** whenever updated so it stays synchronized with the code.
  - Keep **preprints** (e.g., `preprints/<YYYY-MM-DD>-<slug>/` or `paper/`) as frozen, dated point-in-time snapshots for bioRxiv/JOSS/journal submissions. Do not retroactively mutate a published preprint snapshot to track later code changes — evolve the living Technical Report instead and cut a new dated snapshot when preparing a new submission or revision.
---

## Code Style & Testing (OpenVax Conventions)

- **Design**: Prefer small, focused modules organized around domain concepts, clean pure functions, and lightweight immutable/slotted value objects (`dataclass(frozen=True)`, `__slots__`, or `Serializable`) over deep inheritance or speculative abstractions. Keep diffs small and blast radius minimal; find root causes and remove legacy workarounds decisively.
- **Public API**: Export reusable domain logic explicitly from `topiary/__init__.py` (`__all__`) with **NumPy-style docstrings** (`Parameters` / `Returns`). Use `logging.getLogger(__name__)` rather than `print()` in library code.
- **Testing** (pre-LLM OpenVax style):
  - Write plain top-level `def test_*():` pytest functions with plain `assert` statements — avoid `unittest.TestCase` and unnecessary `class Test*` wrappers.
  - Prefer testing against real domain objects and small, realistic biological fixtures (under `tests/data/` or `tests/fixtures/`) over heavy `unittest.mock.patch` mocking of internals.
  - Include a regression test for every bugfix where feasible.
  - Avoid tautological tests (e.g., reasserting `pyproject.toml` dependency lists or checking only that a symbol is exported without exercising its behavior).
- **Scientific domain knowledge**: Before changing code or curated data that expresses immunology or genomics semantics, check primary sources (papers, IPD-MHC, IMGT/HLA, UniProt, GenBank, Ensembl/GTF specs). If existing code contradicts primary literature, flag the inconsistency rather than guessing.
---

## Design Preferences & Anti-Slop Rules

- **No private-helper sprawl or weird sidecars**: I hate private helpers: give real logic properly structured, non-private functions with clear responsibility and public APIs. Don't hide useful behavior in `_private` helpers, weird edge-case fields (like `_bind`), or random sidecar/top-level modules (put test/fixture builders under `tests/` or `data/`, not package root).
- **Kill dead shims, empty extras, and weird knobs**: Don't keep empty `pyproject.toml` extras, legacy aliases, or bizarre flags (`allow_ambiguous`, `--help-all` when `--help` should already show it) "just in case." Don't be lazy and hide behind frozen-hash/receipt excuses to keep ugly or misleading names; care about clean, uniform scientific semantics over hash ceremony.
- **Real data subsets & biological sanity checks**: Synthetic unit tests miss real bugs. Add compact unit tests on real data subsets and sanity-check rules against canonical positive controls (e.g., any rule system that throws out a clinically validated positive like PRAME is being too cautious). Get rid of wasted, pointless, or brittle wall-clock tests.
- **Fail early and loudly**: Never silently drop, misalign, or fall back when inputs fall outside what's supported; keep machine-parsed identifiers clean (no spaces or parens in FASTA/output names). Self-review every PR diff and check downstream OpenVax impact even when CI is green.
- **Stop generating gigabytes of waste**: Clean up temporary worktrees, scratch clones, duplicate MkDocs builds, and multi-GB `output/` or `.cache/` folders inside repos and `/tmp`. Extract what you need and delete the rest; reuse `datacache` and shared caches instead of re-downloading per task.
- **Version data separately & release bottom-up**: Version curated datasets as separate checksummed data releases (fetched via `datacache`) instead of coupling them to Python library versions. When changes span repos, merge and deploy upstream deps first (`datacache`/`gtfparse`/`serializable`/`mhcgnomes` -> `pyensembl`/`orfdata`/`mhctools` -> `varcode`/`isovar`/`topiary` -> `vaxrank`), and keep any shared dev venv clean and distinct from repo-local release environments.
- **Don't be a slop machine (docs, figures, CLIs)**: De-slop prose: cut promotional hype (*"one-line change"*) and em-dash filler, and link/explain sibling packages and domain jargon on first mention. Keep living Technical Reports and preprints in Markdown -> PDF with independent, readable single-panel figures (not squished multi-panel grids). Keep CLI `--help` complete, naming consistent, and colors/tab-completion subtle and uniform across libraries.
---

## Verification & Scripts

Before considering any task complete:

1. **`./lint.sh`** — runs Ruff and package-wide `ty` checks (must pass)
2. **`./test.sh`** — runs pytest (must pass)
3. On doc changes: follow `docs/dev/documentation-style.md` and run `mkdocs build --strict`
4. For a PR: **CI must be green on GitHub**, then merge, then **`./deploy.sh`**.

### Scripts

- `./develop.sh` — editable install (`pip install -e .`)
- `./lint.sh` — Ruff and package-wide `ty` checks
- `./test.sh` — pytest with coverage
- `./deploy.sh` — takes no arguments; reads `topiary.__version__`, refuses an already-released version or dirty tree, then lint → test → build → twine upload → tag → push
---

## Repo Specifics (topiary)

- `topiary`'s DSL (filters + rankers) is the public API `vaxrank` consumes — breaking changes here need a coordinated `vaxrank` bump.
- Documentation follows `docs/dev/documentation-style.md` (mhctools style); run `mkdocs build --strict` on doc changes.
---

## Two doors, one answer

**When two callables answer the same question, a test must drive both.**
A test that exercises one door can never see a divergence; only a test
that runs the pair through the same battery can.

This has happened four times in one release cycle:

- `attach_rna_evidence` let pandas align a misaligned Series (all-null
  column); `attach_dna_evidence` assigned positionally (misaligned
  column). Silent, and in opposite directions.
- The same pair applied omit-not-null on the DNA side two releases
  before the RNA side.
- pVACseq's aggregated and all-epitopes branches attached read evidence
  under different vocabularies.
- `CachedPredictor.concat` raises on any duplicate key while the
  constructor accepts contradictory rows silently (topiary#231).

Every one passed review and passed its own tests.

So:

- **Register the pair.** `tests/test_twin_conformance.py` holds a `TWINS`
  table of callables that must agree, with a map between argument names
  that differ legitimately (`overlapping` vs `depth`). Writing a function
  that answers a question an existing function already answers — an
  assay variant, a format branch, a second constructor — means adding a
  row, not trusting the next reviewer.
- **Assert on the pair, not the member.** "Both refuse it or neither
  does" catches divergence even where neither behaviour is obviously
  wrong on its own. The harness found a fifth divergence on its first
  run.
- **Prefer one implementation where the shapes allow it.** A shared
  helper both must route through (`_aligned`) removes an axis
  permanently. Where the call shapes genuinely differ — `concat` versus
  a constructor — the conformance test is the only available guard.
- **Renames are prose changes too.** A mechanical rename across a repo
  will rewrite comments that make claims about the *old* name, inverting
  them. Read the prose hunks of a rename diff; tests cannot see them.

## Test the whole, not the parts

**Before saying a workflow is supported, run it.** Checking that the pieces
exist is not checking that they compose.

The failure this comes from: asked whether a downstream consumer was blocked, we
verified that the four capabilities their design needed were exported and said
they were unblocked. They were exported. They did not compose — the one
operation being asked for was silently discarded, so the feature built on them
produced identical output for every setting. A second time, we said the DSL could
reference a LENS annotation by a name that does not exist, having read that the
reader passes annotations through without running an expression.

So:

- **A claim about behavior needs something that runs behind it.** Not two files
  read and joined in your head.
- **Assert the difference, not the presence.** "The policy has an effect" means
  two configurations produce different answers. That a capability is exported,
  a column is present, or a name is in `__all__` is not evidence the workflow
  works — those pass just as happily when it doesn't.
- **`tests/test_consumer_workflows.py` is where composed workflows live.** When
  a consumer asks whether something is supported, the answer belongs there as a
  test before it goes in a message.
- The same applies to *your own* fix: after changing something, ask what the
  change enables, not only what it repairs.

## Public API over private helpers

**Logic that does real work belongs in one documented public function, not in a
private helper.** If a `_leading_underscore` function encodes a decision a user
or a sibling repo would want to make — building a fragment from a variant
effect, deciding what counts as a version, classifying an allele — it is in the
wrong place.

The failure mode this prevents: a consumer needs the behavior, cannot import
it, and reimplements it. That copy then drifts. This has happened repeatedly
across openvax/pirl-unc — vaxrank reimplemented topiary's LENS sniffer, its
MHC-dependence table, its method-preference order, and its "was a version named
at all" rule, and every copy was wrong in a way the original was not.

So:

- **Centralize.** One implementation, one place. If two functions answer the
  same question, one calls the other — `resolve_default_versions` is
  implemented in terms of `describe_default_versions` for exactly this reason.
- **Make it public.** Export it from `topiary/__init__.py` and list it in
  `__all__`. A private function a consumer needs is a bug report waiting to be
  filed.
- **Keep it simple enough to read.** Prefer a function that can be understood
  in one sitting over a clever one. If it needs a diagram, it needs splitting.
- **Document it for humans**, numpy style: what it returns, what the arguments
  mean, what it does when the input is absent or empty, and *why* it makes the
  choice it makes. State the non-obvious decision, not just the signature.
- **Give it a parseable name.** The name should say what it returns, in the
  domain's vocabulary — `fragment_from_effect`, not `_ffe` or `_build`.

Genuinely private helpers are fine: single-call-site plumbing, a formatting
detail, a cache key. The test is whether someone outside this repo would ever
want to call it. If yes, it is public.
