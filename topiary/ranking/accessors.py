"""KindAccessor proxies, MHC class filters, and alternate peptide Scopes."""

from __future__ import annotations

from typing import Optional

from mhctools import Kind

from .base import Count, IsIn, Len, PeptideProperty
from .fields import BestAlleleField, Field
from .kinds import KIND_ALIASES


# =============================================================================
# KindAccessor — attribute-style access to Fields for a given Kind
# =============================================================================


class KindAccessor:
    """Proxy for a prediction Kind with typed field access.

    Bracket indexing supports method and optional version::

        Affinity["netmhcpan"]               # method only
        Affinity["netmhcpan", "4.1b"]       # method + version

    Scope to an alternate peptide context via :class:`Scope`::

        wt.Affinity.score
        shuffled.Affinity.value
    """

    __slots__ = ("kind", "method", "version", "scope")

    def __init__(self, kind, method: Optional[str] = None,
                 version: Optional[str] = None, scope: str = ""):
        self.kind = kind
        self.method = method
        self.version = version
        self.scope = scope

    def __getitem__(self, key) -> "KindAccessor":
        if isinstance(key, tuple):
            if len(key) == 2:
                method, version = key
            elif len(key) == 1:
                method, version = key[0], None
            else:
                raise ValueError(
                    f"KindAccessor[...] accepts 1 or 2 elements "
                    f"(method, version), got {len(key)}"
                )
        else:
            method, version = key, None
        return KindAccessor(
            self.kind, method=method, version=version, scope=self.scope,
        )

    @property
    def value(self) -> Field:
        return Field(self.kind, "value", method=self.method,
                     version=self.version, scope=self.scope)

    @property
    def rank(self) -> Field:
        return Field(self.kind, "percentile_rank", method=self.method,
                     version=self.version, scope=self.scope)

    @property
    def score(self) -> Field:
        return Field(self.kind, "score", method=self.method,
                     version=self.version, scope=self.scope)

    # -- best-allele aggregation: max/min across alleles per peptide,
    #    broadcast back to per-(peptide, allele) groups. Use these when
    #    the underlying predictor reports `mhc_dependence='haplotype'`
    #    (e.g. MHCflurry presentation in haplotype mode) so that one
    #    "presented anywhere" answer applies regardless of which
    #    allele's row a downstream node evaluates against.

    @property
    def best_value(self) -> "BestAlleleField":
        return BestAlleleField(self.kind, "value", method=self.method,
                               version=self.version, scope=self.scope)

    @property
    def best_score(self) -> "BestAlleleField":
        return BestAlleleField(self.kind, "score", method=self.method,
                               version=self.version, scope=self.scope)

    @property
    def best_rank(self) -> "BestAlleleField":
        return BestAlleleField(self.kind, "percentile_rank",
                               method=self.method, version=self.version,
                               scope=self.scope)

    @property
    def best_value_allele(self) -> "BestAlleleField":
        return BestAlleleField(self.kind, "value", method=self.method,
                               version=self.version, scope=self.scope,
                               return_allele=True)

    @property
    def best_score_allele(self) -> "BestAlleleField":
        return BestAlleleField(self.kind, "score", method=self.method,
                               version=self.version, scope=self.scope,
                               return_allele=True)

    @property
    def best_rank_allele(self) -> "BestAlleleField":
        return BestAlleleField(self.kind, "percentile_rank",
                               method=self.method, version=self.version,
                               scope=self.scope, return_allele=True)

    # -- delegations to .value so Affinity <= 500 and Affinity.norm(...) work --

    def __le__(self, other): return self.value.__le__(other)
    def __lt__(self, other): return self.value.__lt__(other)
    def __ge__(self, other): return self.value.__ge__(other)
    def __gt__(self, other): return self.value.__gt__(other)

    def ascending_cdf(self, mean=0.0, std=1.0):
        return self.value.ascending_cdf(mean, std)

    norm = ascending_cdf

    def descending_cdf(self, mean=0.0, std=1.0):
        return self.value.descending_cdf(mean, std)

    def logistic(self, midpoint=0.0, width=1.0):
        return self.value.logistic(midpoint, width)

    def logistic_normalized(self, midpoint=0.0, width=1.0):
        return self.value.logistic_normalized(midpoint, width)

    def clip(self, lo=None, hi=None):
        return self.value.clip(lo, hi)

    def hinge(self):
        return self.value.hinge()

    def log(self): return self.value.log()
    def log2(self): return self.value.log2()
    def log10(self): return self.value.log10()
    def log1p(self): return self.value.log1p()
    def exp(self): return self.value.exp()
    def sqrt(self): return self.value.sqrt()
    def odds(self, max_p=0.9999): return self.value.odds(max_p)
    def inv_rank(self, floor=0.01): return self.value.inv_rank(floor)

    def __neg__(self): return -self.value
    def __abs__(self): return abs(self.value)
    def __add__(self, other): return self.value + other
    def __radd__(self, other): return other + self.value
    def __sub__(self, other): return self.value - other
    def __rsub__(self, other): return other - self.value
    def __mul__(self, other): return self.value * other
    def __rmul__(self, other): return other * self.value
    def __truediv__(self, other): return self.value / other
    def __rtruediv__(self, other): return other / self.value
    def __pow__(self, other): return self.value ** other


def _kind_accessor(attr: str) -> KindAccessor:
    """Build a KindAccessor for a mhctools.Kind constant (or string fallback)."""
    return KindAccessor(getattr(Kind, attr, attr))


# Top-level accessors for all canonical mhctools prediction kinds
Affinity = KindAccessor(Kind.pMHC_affinity)
Presentation = KindAccessor(Kind.pMHC_presentation)
Stability = KindAccessor(Kind.pMHC_stability)
TcrBinding = _kind_accessor("pMHC_TCR_binding")
Immunogenicity = _kind_accessor("immunogenicity")
Foreignness = KindAccessor(Kind.foreignness)
Processing = KindAccessor(Kind.antigen_processing)
ProteasomeCleavage = _kind_accessor("proteasome_cleavage")
EndolysosomalCleavage = _kind_accessor("endolysosomal_cleavage")
SubstrateCleavage = _kind_accessor("substrate_cleavage")
TapTransport = _kind_accessor("tap_transport")
ErapTrimming = _kind_accessor("erap_trimming")
PeptideHalfLife = _kind_accessor("peptide_half_life")
SystemicClearance = _kind_accessor("systemic_clearance")
DistributionVolume = _kind_accessor("distribution_volume")
SystemicExposure = _kind_accessor("systemic_exposure")
CppClassification = _kind_accessor("cpp_classification")
CellularUptake = _kind_accessor("cellular_uptake")
TissueConcentration = _kind_accessor("tissue_concentration")

# Pre-built IsIn nodes for the most common categorical filter: MHC class.
# Both require a ``mhc_class`` column in the DataFrame — present after
# :func:`topiary.read_pvacseq` and other loaders that derive it from
# alleles.  Fresh ``TopiaryPredictor`` output doesn't carry the column
# (class lives in :attr:`kind_support` at the model level); derive with
# ``df["mhc_class"] = df["allele"].map(...)`` first if you need these
# on a fresh prediction result.
class_i = IsIn("mhc_class", ["I"])
class_ii = IsIn("mhc_class", ["II"])


# =============================================================================
# Scope — alternate peptide context (wt, shuffled, self)
# =============================================================================

_CONTEXT_KEYWORDS = {"wt", "shuffled", "self", "self_nearest", "self_mimic", "self_strongest_nearby"}


class Scope:
    """Select an alternate peptide context for field access."""

    __slots__ = ("prefix", "name")

    def __init__(self, name: str):
        self.name = name
        self.prefix = name + "_"

    def __getattr__(self, attr):
        if attr in ("prefix", "name"):
            raise AttributeError(attr)
        if attr == "len":
            return Len(scope=self.prefix)
        attr_lower = attr.lower()
        if attr_lower in KIND_ALIASES:
            return KindAccessor(KIND_ALIASES[attr_lower], scope=self.prefix)
        # Lazy import — topiary.properties depends on this module.
        from ..properties import resolve_property
        resolved_prop = resolve_property(attr_lower)
        if resolved_prop is not None:
            prop_name, compute_fn = resolved_prop
            return PeptideProperty(prop_name, compute_fn, scope=self.prefix)
        available = sorted(KIND_ALIASES.keys())
        raise AttributeError(
            f"Unknown kind {attr!r} in scope {self.name!r}. "
            f"Available: {available}"
        )

    def count(self, chars: str) -> "Count":
        return Count(chars, scope=self.prefix)

    def __repr__(self):
        return self.name


wt = Scope("wt")

# Reserved for columns a producer computes elsewhere: ``shuffled.affinity``
# reads ``shuffled_value``, ``self.affinity.score`` reads ``self_score``, the
# way ``wt.`` reads ``wt_*``. Topiary never populates either prefix, so an
# expression under one evaluates to NaN unless the caller supplies the column
# — which filters to False rather than passing the row. ``self`` is a
# producer's own definition of a self-match, not nearest-self: the columns
# Topiary computes are ``self_nearest_*``, under the scope below.
shuffled = Scope("shuffled")
self_scope = Scope("self")

# DSL scope for "nearest-self healthy-tissue peptide" data.  Topiary
# computes these columns itself — ``SelfProteome`` plus
# ``TopiaryPredictor(predict_self_nearest=True)``, added in 5.8.0 and
# 5.26.0 — and the scope also reads them when a producer supplies them
# instead (via BLAST / edit distance against a healthy-tissue proteome,
# with a producer-chosen definition of "self").  The scope reads
# ``self_nearest_*`` columns; when absent, evaluates to NaN.
# See docs/self_proteome.md, and docs/fragments.md for the column namespace.
self_nearest = Scope("self_nearest")
self_mimic = Scope("self_mimic")
self_strongest_nearby = Scope("self_strongest_nearby")
