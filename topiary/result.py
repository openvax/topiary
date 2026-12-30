"""TopiaryResult: DataFrame + provenance and pipeline metadata.

Carries all metadata fields directly (no nested ``.metadata`` indirection).
Filter/sort state is stored in both string form (for serialization) and
AST form (for programmatic use without re-parsing).
"""

from __future__ import annotations

import hashlib
import warnings
from collections import OrderedDict
from collections.abc import Mapping, Iterable, Iterator
from os import PathLike
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .ranking import DSLNode, KindAccessor

import numpy as np
import pandas as pd

from .io import Metadata, model_version_str, _models_from_dataframe, _version_from_rows
from .wide import detect_form, concat_frames


class _MissingIdentityValue:
    def __repr__(self) -> str:
        return "<NA>"


_MISSING_IDENTITY_VALUE = _MissingIdentityValue()


_SOURCE_CONTEXT_IDENTITY_COLUMNS = (
    "sample_name",
    "allele_set",
    "source_sequence_name",
    "peptide_offset",
    "peptide_length",
    "n_flank",
    "c_flank",
)


def _hash_series_into(hasher, series_or_index: pd.Series | pd.Index) -> None:
    """Update *hasher* with an order-sensitive uint64 hash for one column or index."""
    try:
        hashes = pd.util.hash_pandas_object(series_or_index, index=False).to_numpy(
            dtype="uint64", copy=False
        )
    except (TypeError, ValueError):
        # Only this column carries unhashable container cells (e.g. list/dict);
        # stringify just this one column rather than the entire DataFrame (#985).
        hashes = pd.util.hash_pandas_object(
            series_or_index.astype(str), index=False
        ).to_numpy(dtype="uint64", copy=False)
    hasher.update(np.ascontiguousarray(hashes).tobytes())


def _dataframe_fingerprint(df):
    """Return a cheap, order-sensitive fingerprint for detecting active-frame mutation (#966, #985)."""
    columns = tuple(str(column) for column in df.columns)
    dtypes = tuple(str(dtype) for dtype in df.dtypes)
    try:
        hasher = hashlib.blake2b(digest_size=16)
        _hash_series_into(hasher, df.index)
        for col_idx in range(len(df.columns)):
            _hash_series_into(hasher, df.iloc[:, col_idx])
        value_hash: bytes | object = hasher.digest()
    except (TypeError, ValueError):
        value_hash = object()
    return (id(df), df.shape, columns, dtypes, value_hash)


class TopiaryResult:
    """A prediction DataFrame bundled with its provenance and pipeline state.

    Delegates common DataFrame operations so most code that worked on a
    bare DataFrame continues to work.  **Follows pandas conventions for
    iteration / membership**:

    - ``"peptide" in result`` checks whether ``"peptide"`` is a *column*,
      not a row value.  Use ``"SIINFEKL" in result.df["peptide"].values``
      for row-value membership.
    - ``for x in result`` iterates column *names*, matching
      ``for x in df``.  Use ``result.iterrows()`` or ``result.df.values``
      for row iteration.

    Parameters
    ----------
    df : pandas.DataFrame
        The active prediction data view.  TopiaryResult keeps lazy long and
        wide views internally when conversion is possible, so Topiary-level
        operations can normalize representation without requiring callers to
        choose a form up front.
    topiary_version : str, optional
    form : str, optional
        "long" or "wide". Auto-detected from columns if not provided.
    models : dict, optional
        Model name → version string.
    sources : list of str, optional
        Files / tags that contributed rows.
    filter_by_str : str, optional
        Human-readable filter expression.
    filter_by_ast : DSLNode, optional
        Parsed filter — a :class:`topiary.ranking.DSLNode` (typically a
        :class:`Comparison` or :class:`BoolOp`). Supports ``&`` for
        ANDing with additional filters via :meth:`filter_by`.
    sort_by_str : str, optional
    sort_by_ast : DSLNode or list of DSLNode, optional
        Parsed sort expression(s).
    extra : dict, optional
        Custom comment-block keys. TSV/CSV writers reject top-level keys used
        by built-in metadata (see :class:`~topiary.io.Metadata`); nest dataset
        fields such as ``source`` under a custom key instead.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        metadata: Metadata | None = None,
        *,
        topiary_version: str | None = None,
        form: str | None = None,
        models: Mapping[str, str] | None = None,
        sources: Iterable[str] | None = None,
        filter_by_str: str | None = None,
        filter_by_ast: DSLNode | None = None,
        sort_by_str: str | None = None,
        sort_by_ast: DSLNode | list[DSLNode] | None = None,
        extra: Mapping[str, Any] | None = None,
        _long_df: pd.DataFrame | None = None,
        _wide_df: pd.DataFrame | None = None,
    ) -> None:
        # Compat: accept a Metadata positionally and unpack its fields.
        if metadata is not None:
            topiary_version = topiary_version or metadata.topiary_version
            form = form or metadata.form
            models = models if models is not None else metadata.models
            sources = sources if sources is not None else metadata.sources
            filter_by_str = filter_by_str or getattr(metadata, "filter_by", None)
            sort_by_str = sort_by_str or getattr(metadata, "sort_by", None)
            extra = extra if extra is not None else metadata.extra

        if models is None and hasattr(df, "attrs"):
            models = _models_from_dataframe(df)

        self.topiary_version = topiary_version
        input_form = form or detect_form(df)
        if input_form not in {"long", "wide", "unknown"}:
            raise ValueError(f"Unknown TopiaryResult form: {input_form!r}")
        self._df = df
        self._unknown_df: pd.DataFrame | None = None
        self._long_df = _long_df
        self._wide_df = _wide_df
        if input_form == "long":
            self._long_df = df
        elif input_form == "wide":
            self._wide_df = df
        else:
            self._unknown_df = df
        self._long_source_fingerprint: tuple | None = None
        self._wide_source_fingerprint: tuple | None = None
        if self._df is self._long_df and self._wide_df is not None:
            self._wide_source_fingerprint = _dataframe_fingerprint(self._long_df)
        if self._df is self._wide_df and self._long_df is not None:
            self._long_source_fingerprint = _dataframe_fingerprint(self._wide_df)
        self.models = OrderedDict(models) if models else OrderedDict()
        self.sources = list(sources) if sources else []
        self.filter_by_str = filter_by_str
        self.filter_by_ast = filter_by_ast
        self.sort_by_str = sort_by_str
        self.sort_by_ast = sort_by_ast
        self.extra = OrderedDict(extra) if extra else OrderedDict()

    # -- DataFrame delegation ---------------------------------------------

    @property
    def form(self) -> str:
        """Form of the active ``.df`` view."""
        if self._df is self._long_df:
            return "long"
        if self._df is self._wide_df:
            return "wide"
        if self._df is self._unknown_df:
            return "unknown"
        return detect_form(self._df)

    @form.setter
    def form(self, value: str | None) -> None:
        value = value or "unknown"
        if value == self.form:
            return
        if value == "long":
            self._df = self.long_df
            if self._wide_df is not None:
                self._wide_source_fingerprint = _dataframe_fingerprint(self._long_df)
            return
        if value == "wide":
            self._df = self.wide_df
            if self._long_df is not None:
                self._long_source_fingerprint = _dataframe_fingerprint(self._wide_df)
            return
        if value == "unknown":
            if self._unknown_df is None:
                raise ValueError("Cannot set TopiaryResult form to 'unknown'")
            self._df = self._unknown_df
            return
        raise ValueError(f"Unknown TopiaryResult form: {value!r}")

    @property
    def df(self) -> pd.DataFrame:
        """Active DataFrame view for pandas-style access."""
        return self._df

    @df.setter
    def df(self, value: pd.DataFrame) -> None:
        """Replace the active DataFrame and invalidate converted views."""
        detected = detect_form(value)
        self._df = value
        self._unknown_df = None
        self._long_df = value if detected == "long" else None
        self._wide_df = value if detected == "wide" else None
        if detected == "unknown":
            self._unknown_df = value
        self._long_source_fingerprint = None
        self._wide_source_fingerprint = None

    def __len__(self) -> int:
        return len(self.df)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.df)

    def __getitem__(self, key: Any) -> pd.Series | TopiaryResult:
        result = self.df[key]
        if isinstance(result, pd.DataFrame):
            kwargs = self._field_kwargs()
            kwargs["form"] = detect_form(result)
            return TopiaryResult(result, **kwargs)
        return result

    def __contains__(self, key: Any) -> bool:
        return key in self.df

    def __repr__(self) -> str:
        n = len(self.df)
        sources = ", ".join(self.sources) if self.sources else "<none>"
        return f"<TopiaryResult form={self.form} rows={n} sources=[{sources}]>"

    @property
    def columns(self) -> pd.Index:
        return self.df.columns

    @property
    def shape(self) -> tuple[int, int]:
        return self.df.shape

    @property
    def empty(self) -> bool:
        return self.df.empty

    def head(self, n: int = 5) -> TopiaryResult:
        return TopiaryResult(self.df.head(n), **self._field_kwargs())

    def tail(self, n: int = 5) -> TopiaryResult:
        return TopiaryResult(self.df.tail(n), **self._field_kwargs())

    def iterrows(self) -> Iterator[tuple[Any, pd.Series]]:
        return getattr(self.df, "iterrows")()

    def itertuples(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        return self.df.itertuples(*args, **kwargs)

    # -- Form conversion --------------------------------------------------

    def to_wide(self) -> TopiaryResult:
        wide_df = self.wide_df.copy()
        long_df = self.long_df.copy() if self._long_df is not None else None
        kwargs = self._field_kwargs()
        kwargs["form"] = "wide"
        return TopiaryResult(
            wide_df,
            **kwargs,
            _long_df=long_df,
            _wide_df=wide_df,
        )

    def to_long(self) -> TopiaryResult:
        long_df = self.long_df.copy()
        wide_df = self.wide_df.copy() if self._wide_df is not None else None
        kwargs = self._field_kwargs()
        kwargs["form"] = "long"
        return TopiaryResult(
            long_df,
            **kwargs,
            _long_df=long_df,
            _wide_df=wide_df,
        )

    @property
    def long_df(self) -> pd.DataFrame:
        """Long-form DataFrame view, computed lazily when needed."""
        if (
            self._df is self._wide_df
            and self._long_df is not None
            and self._long_source_fingerprint != _dataframe_fingerprint(self._wide_df)
        ):
            self._long_df = None
            self._long_source_fingerprint = None
        if self._long_df is None:
            if self._wide_df is not None:
                from .wide import from_wide
                self._long_df = from_wide(self._wide_df, metadata=self.metadata)
                self._long_source_fingerprint = _dataframe_fingerprint(self._wide_df)
            else:
                raise ValueError(
                    f"Cannot convert TopiaryResult with form {self.form!r} "
                    "to long form"
                )
        return self._long_df

    @property
    def wide_df(self) -> pd.DataFrame:
        """Wide-form DataFrame view, computed lazily when needed."""
        if (
            self._df is self._long_df
            and self._wide_df is not None
            and self._wide_source_fingerprint != _dataframe_fingerprint(self._long_df)
        ):
            self._wide_df = None
            self._wide_source_fingerprint = None
        if self._wide_df is None:
            if self._long_df is not None:
                from .wide import to_wide as _to_wide
                self._wide_df = _to_wide(self._long_df)
                self._wide_source_fingerprint = _dataframe_fingerprint(self._long_df)
            else:
                raise ValueError(
                    f"Cannot convert TopiaryResult with form {self.form!r} "
                    "to wide form"
                )
        return self._wide_df

    # -- DSL operations ---------------------------------------------------

    def _kind_support(self):
        """Per-(model, kind) metadata for the DSL, when this result has it.

        Readers (``read_pvacseq``, ``read_lens``) and predictor runs
        stash it in ``extra``; nodes that dispatch on ``mhc_dependence``
        need it to tell ``haplotype`` from ``single_allele``.  Anything
        that isn't a mapping is ignored rather than passed on.
        """
        kind_support = self.extra.get("kind_support")
        return kind_support if isinstance(kind_support, Mapping) else None

    def filter_by(self, expr: str | DSLNode | KindAccessor, *,
                  default_methods: Mapping[str, str] | None = None,
                  group_keys: list[str] | None = None) -> TopiaryResult:
        """Apply a filter expression. ANDs with any existing filter.

        Parameters
        ----------
        expr : str, DSLNode or KindAccessor
            A string like ``"affinity <= 500"`` or a DSL node like
            ``Affinity <= 500``; anything :func:`as_dsl_node` accepts.
        default_methods : dict, optional
            Per-kind default ``prediction_method_name``, for resolving
            unqualified references when several methods produce the
            same kind.
        group_keys : list of str, optional
            Override the inferred peptide-allele grouping — for a frame
            that gained a provenance column the inferred keys would
            collapse.

        Returns
        -------
        TopiaryResult
            New result with rows filtered and filter_by_str /
            filter_by_ast updated (ANDed with any previous filter).
        """
        from .ranking import apply_filter, as_dsl_node

        new_ast = as_dsl_node(expr)
        new_str = expr if isinstance(expr, str) else new_ast.to_expr_string()

        df = self.long_df
        if df.empty:
            filtered_df = df
        else:
            filtered_df = apply_filter(
                df, new_ast, kind_support=self._kind_support(),
                default_methods=default_methods, group_keys=group_keys,
            )

        combined_ast = (
            self.filter_by_ast & new_ast
            if self.filter_by_ast is not None
            else new_ast
        )
        combined_str = _combine_filter_str(self.filter_by_str, new_str)

        kwargs = self._field_kwargs()
        kwargs["form"] = "long"
        kwargs["filter_by_str"] = combined_str
        kwargs["filter_by_ast"] = combined_ast
        return TopiaryResult(filtered_df, **kwargs)

    def sort_by(self, expr: str | DSLNode | KindAccessor | list[str | DSLNode | KindAccessor] | tuple[str | DSLNode | KindAccessor, ...], *,
                  default_methods: Mapping[str, str] | None = None,
                  group_keys: list[str] | None = None) -> TopiaryResult:
        """Sort rows by an expression. Replaces any previous sort.

        Parameters
        ----------
        expr : expression, or list/tuple of expressions
            Sort expression(s), each anything :func:`as_dsl_node` accepts.
            The first in a list is the primary key.
        default_methods : dict, optional
            Per-kind default ``prediction_method_name``.  Sorting is
            strict about ambiguity — unlike filtering it does not
            auto-aggregate across methods — so a frame with two methods
            for one kind needs this to sort on an unqualified reference.
        group_keys : list of str, optional
            Override the inferred peptide-allele grouping.

        Returns
        -------
        TopiaryResult
            New result with rows sorted.
        """
        from .ranking import apply_sort, as_dsl_node, as_dsl_nodes

        if isinstance(expr, (list, tuple)):
            sort_nodes = as_dsl_nodes(expr)
            new_ast: DSLNode | list[DSLNode] = sort_nodes
            new_str = ", ".join(n.to_expr_string() for n in sort_nodes)
        else:
            new_ast = as_dsl_node(expr)
            new_str = expr if isinstance(expr, str) else new_ast.to_expr_string()
            sort_nodes = [new_ast]

        df = self.long_df
        if df.empty:
            sorted_df = df
        else:
            sorted_df = apply_sort(
                df, sort_nodes, kind_support=self._kind_support(),
                default_methods=default_methods, group_keys=group_keys,
            )

        kwargs = self._field_kwargs()
        kwargs["form"] = "long"
        kwargs["sort_by_str"] = new_str
        kwargs["sort_by_ast"] = new_ast
        return TopiaryResult(sorted_df, **kwargs)

    # -- Result merging ----------------------------------------------------

    def stack_with(self, *others: TopiaryResult | list[TopiaryResult] | tuple[TopiaryResult, ...]) -> TopiaryResult:
        """Stack independent TopiaryResults as more result rows.

        This is the object-oriented form of :func:`stack_results`.
        """
        return stack_results(_with_self(self, others))

    def combine_predictions(
        self, *others: TopiaryResult | pd.DataFrame | list[TopiaryResult | pd.DataFrame] | tuple[TopiaryResult | pd.DataFrame, ...],
        on: str | Iterable[str] = ("peptide", "allele"),
        coverage: str | bool = "complete",
    ) -> TopiaryResult:
        """Combine complementary predictor outputs for the same identity grid.

        This is the object-oriented form of :func:`combine_predictions`.
        """
        return combine_predictions(
            _with_self(self, others), on=on, coverage=coverage,
        )

    # -- Serialization -----------------------------------------------------

    def to_tsv(self, path: str | PathLike[str]) -> None:
        from .io import to_tsv as _to_tsv
        _to_tsv(self, path)

    def to_csv(self, path: str | PathLike[str]) -> None:
        from .io import to_csv as _to_csv
        _to_csv(self, path)

    def to_parquet(
        self,
        path: str | PathLike[str],
        *,
        compression: str = "zstd",
    ) -> None:
        from .io import to_parquet as _to_parquet
        _to_parquet(self, path, compression=compression)

    def attach_self_evidence(self, self_evidence: TopiaryResult) -> TopiaryResult:
        """Attach bounded all-origin self evidence onto this prediction result."""
        from .self_evidence import _attach_self_evidence

        return _attach_self_evidence(self, self_evidence)

    # -- Accessors / helpers ----------------------------------------------

    @property
    def metadata(self) -> Metadata:
        """A fresh :class:`Metadata` built from this result's fields.

        Useful for passing to functions that expect a ``Metadata`` (e.g.
        :func:`to_tsv`, :func:`from_wide`) and for serializing the
        comment-block without touching private internals.
        """
        return Metadata(
            topiary_version=self.topiary_version,
            form=self.form,
            models=OrderedDict(self.models),
            sources=list(self.sources),
            filter_by=self.filter_by_str,
            sort_by=self.sort_by_str,
            extra=OrderedDict(self.extra),
        )

    def _field_kwargs(self) -> dict[str, Any]:
        """Return kwargs dict for reconstructing a copy."""
        return dict(
            topiary_version=self.topiary_version,
            form=self.form,
            models=OrderedDict(self.models),
            sources=list(self.sources),
            filter_by_str=self.filter_by_str,
            filter_by_ast=self.filter_by_ast,
            sort_by_str=self.sort_by_str,
            sort_by_ast=self.sort_by_ast,
            extra=OrderedDict(self.extra),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _combine_filter_str(old, new):
    """Combine two filter expression strings with AND.

    Parenthesizes both sides to handle cases where ``old`` or ``new``
    contains ``|`` or other operators.
    """
    if not old:
        return new
    if not new:
        return old
    return f"({old}) & ({new})"


def _with_self(result, others):
    """Build a merge input list for instance methods."""
    if len(others) == 1 and isinstance(others[0], (list, tuple)):
        return [result, *others[0]]
    return [result, *others]


def _merge_mhc_class(existing: Any, incoming: Any) -> Any:
    if existing == incoming:
        return existing
    if not existing or existing == "none":
        return incoming
    if not incoming or incoming == "none":
        return existing
    if {existing, incoming} <= {"I", "II", "both"}:
        return "both"
    raise ValueError(
        f"Conflicting mhc_class values in stack_results kind_support: "
        f"{existing!r} vs {incoming!r}"
    )


def _merge_kind_support(results: list[TopiaryResult]) -> dict[str, Any] | None:
    """Deep-merge nested ``extra['kind_support']`` dicts across stacked results."""
    merged: dict[str, Any] = {}
    for r in results:
        ks = r.extra.get("kind_support")
        if not isinstance(ks, Mapping):
            continue
        for method, kind_map in ks.items():
            if not isinstance(kind_map, Mapping):
                merged[method] = kind_map
                continue
            target_kinds = merged.setdefault(method, {})
            if not isinstance(target_kinds, dict):
                target_kinds = {}
                merged[method] = target_kinds
            for kind, spec in kind_map.items():
                if not isinstance(spec, Mapping):
                    target_kinds[kind] = spec
                    continue
                if kind not in target_kinds or not isinstance(target_kinds[kind], dict):
                    target_kinds[kind] = dict(spec)
                    continue
                existing = target_kinds[kind]
                for field, value in spec.items():
                    if field not in existing or existing[field] is None:
                        existing[field] = value
                    elif field == "mhc_class":
                        existing[field] = _merge_mhc_class(existing[field], value)
                    elif field == "mhc_dependence":
                        if value is not None and existing[field] != value:
                            raise ValueError(
                                f"Conflicting mhc_dependence for ({method!r}, {kind!r}) "
                                f"in stack_results: {existing[field]!r} vs {value!r}"
                            )
                    elif value is not None and existing[field] != value:
                        raise ValueError(
                            f"Conflicting kind_support[{method!r}][{kind!r}][{field!r}] "
                            f"in stack_results: {existing[field]!r} vs {value!r}"
                        )
    return merged or None


def _merge_topiary_model_keys(
    results: list[TopiaryResult],
    *,
    form: str,
) -> dict[str, list[str]] | None:
    """Merge wide ``topiary_model_keys`` from both ``extra`` and ``df.attrs``."""
    merged: dict[str, list[str]] = {}
    for r in results:
        sources_to_check: list[Any] = [r.extra.get("topiary_model_keys")]
        if hasattr(r.df, "attrs"):
            sources_to_check.append(r.df.attrs.get("topiary_model_keys"))
        if form == "wide" and hasattr(r.wide_df, "attrs"):
            sources_to_check.append(r.wide_df.attrs.get("topiary_model_keys"))
        for mapping in sources_to_check:
            if not isinstance(mapping, Mapping):
                continue
            for key, spec in mapping.items():
                if isinstance(spec, (list, tuple)) and len(spec) >= 2:
                    normalized = [str(spec[0]), str(spec[1])]
                elif isinstance(spec, (list, tuple)) and len(spec) == 1:
                    normalized = [str(spec[0]), ""]
                else:
                    continue
                key_str = str(key)
                if key_str in merged and merged[key_str] != normalized:
                    raise ValueError(
                        f"Conflicting topiary_model_keys definition for {key_str!r} "
                        f"in stack_results: {merged[key_str]!r} vs {normalized!r}"
                    )
                merged[key_str] = normalized
    return merged or None


def stack_results(results: Iterable[TopiaryResult]) -> TopiaryResult:
    """Stack independent TopiaryResults as more result rows.

    Parameters
    ----------
    results : iterable of TopiaryResult
        Results to stack. Long and wide results may be mixed; mixed
        inputs are normalized to long form.

    Returns
    -------
    TopiaryResult
        DataFrames stacked; metadata merged (sources combined,
        models union with warning on version conflicts; filter_by / sort_by
        preserved only if all inputs agree).  The active output form is the
        shared input form when all inputs match, otherwise long.
    """
    results = list(results)
    if not results:
        return TopiaryResult(pd.DataFrame())
    for result in results:
        if not isinstance(result, TopiaryResult):
            raise TypeError(
                "topiary.stack_results expects TopiaryResult inputs; use "
                "TopiaryResult(df) to attach Topiary semantics before "
                f"stacking, got {type(result).__name__}"
            )

    forms = {r.form for r in results}
    if "unknown" in forms:
        raise ValueError(
            f"Cannot stack TopiaryResults with unknown form: {forms}"
        )
    form = results[0].form if len(forms) == 1 else "long"

    # Merge models with conflict detection.
    merged_models: OrderedDict[str, str] = OrderedDict()
    for r in results:
        for model, version in r.models.items():
            if model in merged_models and merged_models[model] != version:
                warnings.warn(
                    f"Model {model!r} has conflicting versions: "
                    f"{merged_models[model]!r} vs {version!r}",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                merged_models[model] = version

    merged_sources = []
    for r in results:
        merged_sources.extend(r.sources)

    merged_extra: OrderedDict[str, Any] = OrderedDict()
    for r in results:
        for k, v in r.extra.items():
            if k in ("kind_support", "topiary_model_keys"):
                continue
            merged_extra[k] = v

    merged_kind_support = _merge_kind_support(results)
    if merged_kind_support is not None:
        merged_extra["kind_support"] = merged_kind_support

    merged_model_keys = _merge_topiary_model_keys(results, form=form)
    if merged_model_keys is not None:
        merged_extra["topiary_model_keys"] = merged_model_keys

    topiary_version = None
    for r in results:
        if r.topiary_version:
            topiary_version = r.topiary_version
            break

    # Preserve filter/sort only if all inputs agree.
    filter_strs = {r.filter_by_str for r in results}
    if len(filter_strs) == 1 and None not in filter_strs:
        filter_by_str = next(iter(filter_strs))
        filter_by_ast = results[0].filter_by_ast
    else:
        filter_by_str = None
        filter_by_ast = None
        if any(r.filter_by_str for r in results):
            present = sorted({r.filter_by_str for r in results if r.filter_by_str})
            warnings.warn(
                "Dropping filter_by metadata: inputs to stack_results() have "
                f"differing filter history (found: {present}).  The rows are "
                "still filtered per their individual histories, but the "
                "combined result has no single filter expression that "
                "describes all of them.",
                UserWarning,
                stacklevel=2,
            )

    sort_strs = {r.sort_by_str for r in results}
    if len(sort_strs) == 1 and None not in sort_strs:
        sort_by_str = next(iter(sort_strs))
        sort_by_ast = results[0].sort_by_ast
    else:
        sort_by_str = None
        sort_by_ast = None
        if any(r.sort_by_str for r in results):
            present = sorted({r.sort_by_str for r in results if r.sort_by_str})
            warnings.warn(
                "Dropping sort_by metadata: inputs to stack_results() have "
                f"differing sort history (found: {present}).  The stacked "
                "rows are no longer in a consistent sort order.",
                UserWarning,
                stacklevel=2,
            )

    if form == "long":
        frames = [r.long_df for r in results]
    elif form == "wide":
        frames = [r.wide_df for r in results]
    else:
        raise ValueError(f"Cannot stack TopiaryResults with form {form!r}")

    df = concat_frames(frames)
    if merged_models:
        df.attrs["topiary_models"] = dict(merged_models)
    if merged_model_keys is not None:
        df.attrs["topiary_model_keys"] = {
            k: list(v) for k, v in merged_model_keys.items()
        }

    return TopiaryResult(
        df,
        topiary_version=topiary_version,
        form=form,
        models=merged_models,
        sources=merged_sources,
        filter_by_str=filter_by_str,
        filter_by_ast=filter_by_ast,
        sort_by_str=sort_by_str,
        sort_by_ast=sort_by_ast,
        extra=merged_extra,
    )


def combine_predictions(
    results: Iterable[TopiaryResult | pd.DataFrame],
    on: str | Iterable[str] = ("peptide", "allele"),
    coverage: str | bool = "complete",
) -> TopiaryResult:
    """Combine complementary predictor outputs into one prediction result.

    This is stricter than :func:`stack_results`: duplicate predictions are
    rejected, and by default every emitted prediction method/kind must cover
    the same identity key set.  It supports both common split patterns:

    - different predictors run separately on the same peptides;
    - the same predictor run separately over disjoint allele/length shards.

    Parameters
    ----------
    results : iterable of TopiaryResult or pandas.DataFrame
        Separate predictor outputs to combine.
    on : tuple of str
        Columns defining the strict identity set. Defaults to
        ``("peptide", "allele")``.  Source context columns such as
        ``sample_name``, ``source_sequence_name``, and ``peptide_offset``
        are also checked when present so repeated peptide/allele rows
        remain distinct.
    coverage : {"complete", "partial"} or bool
        ``"complete"`` (default) requires each emitted
        ``(prediction_method_name, kind)`` group to cover the same identity
        key set, matching a normal multi-predictor run.  ``"partial"``
        allows sparse unions but still rejects duplicate predictions.
        ``True`` and ``False`` are accepted as aliases for ``"complete"``
        and ``"partial"``.

    Returns
    -------
    TopiaryResult
        Combined long-form result with merged model metadata.
    """
    normalized_results = [_as_topiary_result(r) for r in results]
    normalized_results = [r for r in normalized_results if not r.df.empty]
    if not normalized_results:
        return TopiaryResult(pd.DataFrame())
    # Skip redundant deep copies for results already in long form (#985).
    normalized_results = [
        r if r.form == "long" else r.to_long() for r in normalized_results
    ]

    if isinstance(on, str):
        on = (on,)
    on = tuple(on)
    coverage = _normalize_coverage_mode(coverage)

    for i, result in enumerate(normalized_results):
        _validate_predictor_result(result, i, on)

    normalized_results = [_drop_non_identity_source(result, on) for result in normalized_results]
    identity_columns = _identity_columns(normalized_results, on)
    combined = stack_results(normalized_results)
    _validate_no_duplicate_predictions(combined.df, identity_columns)
    if coverage == "complete":
        _validate_complete_prediction_coverage(combined.df, identity_columns)
    combined.models = _models_from_observed_rows(combined.df, combined.models)
    if "kind_support" in combined.extra:
        extra = OrderedDict(combined.extra)
        extra.pop("kind_support", None)
        combined.extra = extra
    return combined


def _as_topiary_result(result):
    if isinstance(result, TopiaryResult):
        return result
    if isinstance(result, pd.DataFrame):
        return TopiaryResult(result)
    raise TypeError(
        "combine_predictions expects TopiaryResult or pandas.DataFrame "
        f"inputs, got {type(result).__name__}"
    )


def _validate_predictor_result(result, index, on):
    if result.form != "long":
        raise ValueError(
            "combine_predictions only supports long-form predictor "
            f"results; result {index} has form {result.form!r}"
        )
    required = set(on) | {"kind", "prediction_method_name"}
    missing = sorted(c for c in required if c not in result.df.columns)
    if missing:
        raise ValueError(
            f"combine_predictions result {index} is missing required "
            f"column(s): {missing}"
        )
    if not _prediction_methods(result):
        raise ValueError(
            f"combine_predictions result {index} has no "
            "prediction_method_name values"
        )


def _prediction_methods(result):
    return {
        str(method)
        for method in result.df["prediction_method_name"].dropna().unique()
    }


def _normalize_coverage_mode(coverage):
    if coverage is True:
        return "complete"
    if coverage is False:
        return "partial"
    if coverage not in {"complete", "partial"}:
        raise ValueError(
            "combine_predictions coverage must be 'complete' or "
            f"'partial', got {coverage!r}"
        )
    return coverage


def _drop_non_identity_source(result, on):
    if "source" not in result.df.columns or "source" in on:
        return result
    return TopiaryResult(
        result.df.drop(columns=["source"]),
        **result._field_kwargs(),
    )


def _models_from_observed_rows(df, fallback_models):
    models = OrderedDict()
    fallback = OrderedDict(
        (str(model).strip(), model_version_str(version))
        for model, version in fallback_models.items()
        if str(model).strip()
    )
    for method, rows in (
        df.dropna(subset=["prediction_method_name"])
        .groupby("prediction_method_name", sort=False)
    ):
        method_str = str(method).strip()
        if not method_str:
            continue
        version = _version_from_rows(rows)
        if not version:
            version = fallback.get(method_str, "")
        models[method_str] = version
    return models


def _identity_columns(results, on):
    columns = list(on)
    for column in _SOURCE_CONTEXT_IDENTITY_COLUMNS:
        if column not in columns and any(column in r.df.columns for r in results):
            columns.append(column)
    return tuple(columns)


def _identity_frame(df, columns):
    identity_df = pd.DataFrame(index=df.index)
    for column in columns:
        if column in df.columns:
            identity_df[column] = df[column]
        else:
            identity_df[column] = pd.NA
    return identity_df


def _key_set(df):
    return {
        tuple(_normalize_identity_value(value) for value in key)
        for key in df.drop_duplicates().itertuples(index=False, name=None)
    }


def _normalize_identity_value(value):
    try:
        if pd.isna(value):
            return _MISSING_IDENTITY_VALUE
    except (TypeError, ValueError):
        pass
    return value


def _prediction_key_frame(df, identity_columns):
    return pd.concat(
        [
            _identity_frame(df, ("prediction_method_name", "kind")),
            _identity_frame(df, identity_columns),
        ],
        axis=1,
    )


def _validate_no_duplicate_predictions(df, identity_columns):
    key_df = _prediction_key_frame(df, identity_columns)
    try:
        dup_mask = key_df.duplicated(keep=False)
        if not dup_mask.any():
            return
        check_df = key_df.loc[dup_mask]
    except TypeError:
        check_df = key_df
    seen = {}
    duplicates = []
    for row_index, key in zip(
        check_df.index, check_df.itertuples(index=False, name=None)
    ):
        normalized = tuple(_normalize_identity_value(value) for value in key)
        if normalized in seen:
            duplicates.append(normalized)
        else:
            seen[normalized] = row_index
    if duplicates:
        raise ValueError(
            "combine_predictions found duplicate predictions for "
            "(prediction_method_name, kind, identity) keys: "
            f"{_format_key_examples(set(duplicates))}"
        )


def _prediction_group_key_sets(df, identity_columns):
    key_df = _prediction_key_frame(df, identity_columns)
    key_df = key_df.rename(
        columns={
            "prediction_method_name": "_prediction_method_name",
            "kind": "_kind",
        }
    )
    groups = OrderedDict()
    for (method, kind), group in key_df.groupby(
        ["_prediction_method_name", "_kind"], dropna=False, sort=False
    ):
        method_key = _normalize_identity_value(method)
        kind_key = _normalize_identity_value(kind)
        groups[(method_key, kind_key)] = _key_set(group.loc[:, list(identity_columns)])
    return groups


def _validate_complete_prediction_coverage(df, identity_columns):
    if df.empty:
        return
    # Fast C-speed completeness check: because duplicates within each
    # (method, kind) group were already rejected above, every group covers the
    # exact same identity set iff every group's size equals the total number of
    # distinct identity tuples across the frame (#985).
    try:
        key_df = _prediction_key_frame(df, identity_columns)
        id_cols = list(identity_columns)
        n_unique_ids = int(
            key_df[id_cols].groupby(id_cols, dropna=False, sort=False).ngroups
        )
        group_sizes = key_df.groupby(
            ["prediction_method_name", "kind"], dropna=False, sort=False
        ).size()
        if len(group_sizes) <= 1 or (group_sizes == n_unique_ids).all():
            return
    except TypeError:
        pass

    groups = _prediction_group_key_sets(df, identity_columns)
    if not groups:
        return

    baseline_group, baseline_keys = next(iter(groups.items()))
    for group, keys in list(groups.items())[1:]:
        missing = baseline_keys - keys
        extra = keys - baseline_keys
        if missing or extra:
            message = [
                "combine_predictions coverage='complete' requires every "
                "(prediction_method_name, kind) group to cover the same "
                f"{identity_columns!r} keys; group {group!r} differs from "
                f"group {baseline_group!r}."
            ]
            if missing:
                message.append(
                    f"Missing from group {group!r}: {_format_key_examples(missing)}"
                )
            if extra:
                message.append(
                    f"Extra in group {group!r}: {_format_key_examples(extra)}"
                )
            raise ValueError(" ".join(message))


def _format_key_examples(keys, limit=5):
    ordered = sorted(keys, key=repr)
    shown = ordered[:limit]
    suffix = "" if len(ordered) <= limit else f" ... +{len(ordered) - limit} more"
    return f"{shown}{suffix}"
