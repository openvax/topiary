# Static Typing & `py.typed`

Topiary ships a PEP 561 `topiary/py.typed` marker and runs package-wide static
type checking as part of `./lint.sh` and CI.

## Supported checker and stubs

Install the development tools with `pip install -e ".[dev]"`, then
run `./lint.sh`. The supported checker baseline is `ty>=1.1,<2` with
`pandas-stubs>=3,<4` in `pyproject.toml`, keeping pandas 3 signatures and
static checks fast and reproducible.

## Checked scope

`[tool.ty]` in `pyproject.toml` checks the entire `topiary` package and
`tests/typing` (`include = ["topiary", "tests/typing"]`) with:

- `python-version = "3.11"` (matching `requires-python`);
- `unused-ignore-comment = "error"` and `unused-type-ignore-comment = "error"`
  (plus `--error-on-warning` in `./lint.sh`), so negative consumer assertions
  in `tests/typing/` stay enforced and cannot silently become stale.

There are no per-module suppressions or global ignores.

## Consumer verification and packaging

- `tests/typing/public_tables.py` checks table, metadata, view, cache, and
  Isovar hypothesis workflows, including negative cases whose expected errors
  must stay errors.
- `tests/typing/public_api.py` checks expanded public APIs including
  `ProteinFragment` and fragment I/O, LENS loaders, read/DNA/RNA evidence
  helpers, allele class derivation, and cleavage tables, along with negative
  boundary checks.
- `tests/check_distributions.py` verifies that `topiary/py.typed` is included
  in both the wheel and source distribution, and CI (`test-and-package` on PRs,
  plus `python-matrix` on `master`/weekly runs) verifies `py.typed` in the
  installed wheel outside the source checkout.

## Relationship to runtime validation

Prediction-table cells, custom metadata, and dynamically supplied predictor
plugins still use `Any` where the input schema is open. Pandas-compatible
indexing on `TopiaryResult` can return a `Series` or another `TopiaryResult`;
use `.df` when a consumer needs pandas' full indexing API.

Static typing complements, and does not replace, runtime input validation and
clear error messages at public, notebook, and CLI boundaries.
