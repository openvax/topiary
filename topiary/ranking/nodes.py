"""
Filtering and ranking of epitope predictions across prediction kinds.

Single-tree DSL: every node is a :class:`DSLNode` whose ``.eval(ctx)``
returns a :class:`pandas.Series` indexed by the unique peptide-allele
group tuples of the DataFrame.  Booleans and numbers live in the same
tree — comparisons (``<=``, ``>=``, ...) return boolean-valued nodes
that still participate in arithmetic (pandas idiom).

Examples::

    from topiary import Affinity, Presentation

    # Comparison (boolean node)
    Affinity.value <= 500

    # Compound boolean
    (Affinity.value <= 500) | (Presentation.rank <= 2.0)
    (Affinity.value <= 500) & (Presentation.rank <= 2.0)

    # Composite numeric ranking
    0.5 * Affinity.value.norm(mean=500, std=200) \
      + 0.5 * Presentation.score.norm(mean=0.5, std=0.3)

    # Boolean-as-number composition (allowed and encouraged)
    (Affinity <= 500) * Affinity.score \
      + (Affinity > 500) * 0.5 * Affinity.score

Applying a tree to a DataFrame::

    from topiary.ranking import apply_filter, apply_sort
    df = apply_filter(df, (Affinity.value <= 500) | (Presentation.rank <= 2.0))
    df = apply_sort(df, [Presentation.score, Affinity.score])

Implementation is organized into focused submodules under
:mod:`topiary.ranking` (``kinds``, ``defaults``, ``context``, ``base``,
``fields``, ``ops``, and ``accessors``); this module remains the stable
compatibility facade re-exporting all DSL symbols.
"""

from __future__ import annotations

from mhctools import (
    Kind as Kind,
    MHC_DEPENDENCE_VALUES as MHC_DEPENDENCE_VALUES,
)

from .kinds import (
    ALLELE_SET_COLUMN as ALLELE_SET_COLUMN,
    KIND_ALIASES as KIND_ALIASES,
    KIND_MHC_DEPENDENCE as KIND_MHC_DEPENDENCE,
    NOT_STATED as NOT_STATED,
    NULL_TEXT as NULL_TEXT,
    _ALLELE_SET_SEPARATOR as _ALLELE_SET_SEPARATOR,
    _CONTAINER_TYPES as _CONTAINER_TYPES,
    _FIELD_ALIASES as _FIELD_ALIASES,
    _MHC_DEPENDENCE_VALUES as _MHC_DEPENDENCE_VALUES,
    _build_kind_aliases as _build_kind_aliases,
    _dependence_conflict_error as _dependence_conflict_error,
    _has_real_values as _has_real_values,
    _is_blank as _is_blank,
    _methods_present as _methods_present,
    _mhc_dependence as _mhc_dependence,
    _model_base_name as _model_base_name,
    _reported_dependences as _reported_dependences,
    _resolve_field as _resolve_field,
    _resolve_mhc_dependence as _resolve_mhc_dependence,
    _rows_for_kind as _rows_for_kind,
    _warn_missing_allele as _warn_missing_allele,
    format_allele_set as format_allele_set,
    is_named_version as is_named_version,
    is_stated as is_stated,
    kind_matches as kind_matches,
    kind_name as kind_name,
    kind_short_name as kind_short_name,
    kind_value as kind_value,
    known_kinds as known_kinds,
    known_versions as known_versions,
    mhc_dependence as mhc_dependence,
    resolve_kind as resolve_kind,
    resolve_qualified_kind as resolve_qualified_kind,
    row_mhc_dependence as row_mhc_dependence,
    split_allele_set as split_allele_set,
    stated_values as stated_values,
)
from .defaults import (
    CANONICAL_METHOD_PREFERENCE as CANONICAL_METHOD_PREFERENCE,
    _UNPARSEABLE_VERSION as _UNPARSEABLE_VERSION,
    _UnparseableVersion as _UnparseableVersion,
    _canonical_kind_key as _canonical_kind_key,
    _method_not_found_error as _method_not_found_error,
    _normalize_default_methods as _normalize_default_methods,
    _normalize_default_versions as _normalize_default_versions,
    _version_sort_key as _version_sort_key,
    describe_default_versions as describe_default_versions,
    resolve_default_methods as resolve_default_methods,
    resolve_default_versions as resolve_default_versions,
    validate_default_methods as validate_default_methods,
    validate_default_versions as validate_default_versions,
)
from .context import (
    EvalContext as EvalContext,
    _ALLELE_DIMENSION_KEYS as _ALLELE_DIMENSION_KEYS,
    _GROUP_KEYS as _GROUP_KEYS,
    _GROUP_KEYS_FRAGMENT as _GROUP_KEYS_FRAGMENT,
    _GROUP_KEYS_VARIANT as _GROUP_KEYS_VARIANT,
    _PeptideAlleleLookup as _PeptideAlleleLookup,
    _SAMPLE_GROUP_KEY as _SAMPLE_GROUP_KEY,
    _check_inferred_group_keys as _check_inferred_group_keys,
    _missing_column_error as _missing_column_error,
    _normalize_group_keys as _normalize_group_keys,
    _peptide_keys as _peptide_keys,
    _pick_group_keys as _pick_group_keys,
    _validate_declared_alleles as _validate_declared_alleles,
    _with_optional_allele_set_key as _with_optional_allele_set_key,
    _with_optional_peptide_identity_key as _with_optional_peptide_identity_key,
    _with_optional_sample_key as _with_optional_sample_key,
    prediction_field_values as prediction_field_values,
    prediction_mhc_scope as prediction_mhc_scope,
)
from .base import (
    AlleleClass as AlleleClass,
    AlleleGene as AlleleGene,
    AlleleMetadata as AlleleMetadata,
    AlleleSpecies as AlleleSpecies,
    Column as Column,
    Const as Const,
    Count as Count,
    DSLNode as DSLNode,
    Includes as Includes,
    IsIn as IsIn,
    Len as Len,
    PeptideProperty as PeptideProperty,
    _as_node as _as_node,
    _fmt_num as _fmt_num,
    mhc_class as mhc_class,
    mhc_gene as mhc_gene,
    mhc_species as mhc_species,
)
from .fields import (
    BestAlleleField as BestAlleleField,
    Field as Field,
    PeptideView as PeptideView,
    _best_direction as _best_direction,
    _broadcast_per_peptide as _broadcast_per_peptide,
    _field_short as _field_short,
    _filter_kind_method_version as _filter_kind_method_version,
    _has_best_direction as _has_best_direction,
    _unwrap_peptide_view as _unwrap_peptide_view,
    peptide_view as peptide_view,
)
from .ops import (
    AggExpr as AggExpr,
    BinOp as BinOp,
    BoolOp as BoolOp,
    ClipExpr as ClipExpr,
    Comparison as Comparison,
    DEFAULT_INV_RANK_FLOOR as DEFAULT_INV_RANK_FLOOR,
    DEFAULT_ODDS_MAX_P as DEFAULT_ODDS_MAX_P,
    InvRankAgg as InvRankAgg,
    InvRankExpr as InvRankExpr,
    LogisticExpr as LogisticExpr,
    LogisticNormalizedExpr as LogisticNormalizedExpr,
    NormExpr as NormExpr,
    OddsExpr as OddsExpr,
    SurvivalExpr as SurvivalExpr,
    UnaryOp as UnaryOp,
    WhereExpr as WhereExpr,
    _AGG_OPS as _AGG_OPS,
    _BOOL_SYMBOLS as _BOOL_SYMBOLS,
    _CMP_SYMBOLS as _CMP_SYMBOLS,
    _ERF_UFUNC as _ERF_UFUNC,
    _OP_PREC as _OP_PREC,
    _OP_SYMBOLS as _OP_SYMBOLS,
    _UNARY_NAMES as _UNARY_NAMES,
    _UNARY_NP as _UNARY_NP,
    _as_bool_series as _as_bool_series,
    _collect_unqualified_kinds as _collect_unqualified_kinds,
    _combine_bool as _combine_bool,
    _gauss_cdf as _gauss_cdf,
    _gauss_cdf_vec as _gauss_cdf_vec,
    _op_prec as _op_prec,
    geomean as geomean,
    inv_rank as inv_rank,
    inv_rank_geomean as inv_rank_geomean,
    inv_rank_mean as inv_rank_mean,
    maximum as maximum,
    mean as mean,
    median as median,
    minimum as minimum,
    odds as odds,
    where as where,
)
from .accessors import (
    Affinity as Affinity,
    CellularUptake as CellularUptake,
    CppClassification as CppClassification,
    DistributionVolume as DistributionVolume,
    EndolysosomalCleavage as EndolysosomalCleavage,
    ErapTrimming as ErapTrimming,
    Foreignness as Foreignness,
    Immunogenicity as Immunogenicity,
    KindAccessor as KindAccessor,
    PeptideHalfLife as PeptideHalfLife,
    Presentation as Presentation,
    Processing as Processing,
    ProteasomeCleavage as ProteasomeCleavage,
    Scope as Scope,
    Stability as Stability,
    SubstrateCleavage as SubstrateCleavage,
    SystemicClearance as SystemicClearance,
    SystemicExposure as SystemicExposure,
    TapTransport as TapTransport,
    TcrBinding as TcrBinding,
    TissueConcentration as TissueConcentration,
    _CONTEXT_KEYWORDS as _CONTEXT_KEYWORDS,
    class_i as class_i,
    class_ii as class_ii,
    self_mimic as self_mimic,
    self_nearest as self_nearest,
    self_scope as self_scope,
    self_strongest_nearby as self_strongest_nearby,
    shuffled as shuffled,
    wt as wt,
)
