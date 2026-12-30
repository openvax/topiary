# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Internal cache coverage checks, protein-context matching, and error types."""

from __future__ import annotations

from numbers import Integral
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._cached_identity import (
    _dependence_tag,
    _flank_flag,
    _flank_key,
    _more_suffix,
    _stored_peptide_inference_identity,
    prediction_flank_limits,
)
from .ranking import prediction_mhc_scope, row_mhc_dependence


#: How many mismatched flank contexts :func:`_raise_on_uncovered_occurrences`
#: keeps per uncovered key, for its error message. Matches the ``5`` this
#: module already previews elsewhere (missed peptides, overlapping keys);
#: :data:`Counter` in the producer tracks the true count past this cap, so
#: the raised message can still say "(and N more)" accurately.
_MAX_STORED_MISMATCHES_PER_KEY = 5


class CachedPredictorCoverageError(KeyError):
    """A peptide or occurrence the cache cannot answer for.

    Raised for exactly two conditions: a peptide missed by every cached
    row with no fallback set to resolve it, and a protein-scan occurrence
    a flank or genotype mismatch leaves with no applicable cached row
    (#296, #302). Both are ``KeyError`` — a lookup that found no entry —
    so this subclasses it rather than introducing an unrelated type a
    caller already catching ``KeyError`` would stop seeing.

    It exists as its own type so a caller can catch *this* specifically
    — the CLI does, to turn it into a clean error message — without also
    silently catching an unrelated ``KeyError`` from a genuine bug
    elsewhere in the same call graph and reporting it the same way.
    """

    def __str__(self):
        """The message, without ``KeyError``'s repr quoting.

        ``KeyError.__str__`` reprs its argument, because a key is
        usually a value worth seeing quoted — ``KeyError('x')`` prints
        as ``'x'``.  Here the argument is always a prepared sentence, so
        that quoting is noise: it reaches tracebacks and logs as
        ``"CachedPredictor: 'SIINFEKLA' occurs in ..."``, quotes and all,
        and turns any newline into a literal ``\\n``.

        Fixing it here rather than at each call site means every
        caller gets the readable form — a library user reading a
        traceback, a log line, the CLI — and no caller needs a
        formatting special case of its own.
        """
        if len(self.args) == 1:
            return str(self.args[0])
        return super().__str__()


class PredictorSetupError(RuntimeError):
    """Predictor setup the caller has to finish before predicting.

    Raised when a predictor is reachable but not usable yet and the fix
    belongs to whoever is running it — mhcflurry installed with no model
    release fetched, for instance, whose message says to run
    ``mhcflurry-downloads fetch``.  Distinct from a bug: the message
    names an action, so a CLI can show it as a one-line error instead of
    a stack trace.

    Its own type for the same reason
    :class:`CachedPredictorCoverageError` has one.  ``RuntimeError``
    itself is far too broad to catch: ``NotImplementedError`` and
    ``RecursionError`` both subclass it, as do the internal-invariant
    failures dependencies raise, so catching it wholesale would report
    genuine bugs as clean user errors — with an empty message, since a
    bare ``NotImplementedError()`` stringifies to ``""``.
    """


def prediction_matches_protein_context(
    row: Mapping[Any, Any] | pd.Series, sequence: str, offset: int | np.integer,
) -> bool:
    """Whether a measurement applies to a peptide occurrence in a protein.

    Parameters
    ----------
    row : mapping
        Prediction with a peptide, optional inference flanks and
        ``prediction_flanks_supplied``. False means annotated flanks were not
        model inputs; True records explicit inference inputs. Optional
        ``prediction_n_flank_limit`` / ``prediction_c_flank_limit`` declare the
        scanner's maximum input windows, including zero for an unused side.
    sequence : str
        Requested original protein sequence. No padding or context is invented.
    offset : int
        Zero-based peptide start in that sequence. Invalid coordinates raise.

    Returns
    -------
    bool
        True only when the peptide and recorded inference context apply here.
        Declared limits select bounded upstream/downstream neighbours; shorter
        strings must reach the corresponding protein boundary. Without a limit,
        a populated flank must match all available context on that side: its
        length cannot establish whether the old input reached a boundary or a
        configured limit. Explicit empty flanks require that boundary unless
        the declared limit is zero.
        Missing legacy flanks are unconstrained, not evidence of a terminus.
        Model/version and MHC scope must be matched separately by the caller.
    """
    if not isinstance(sequence, str) or isinstance(offset, bool) or not isinstance(offset, Integral) or offset < 0:
        raise ValueError("Protein context requires a sequence and nonnegative integer offset")
    peptide = row.get("peptide")
    if not isinstance(peptide, str) or not peptide:
        raise ValueError("Protein context requires a nonempty peptide")
    offset = int(offset)
    length = len(peptide)
    if sequence[offset:offset + length].upper() != peptide.upper():
        return False
    # Administered chemical form / PeptideInput context is distinct from
    # tumor-source protein scan windows; neither may substitute for the other.
    if _stored_peptide_inference_identity(row):
        return False
    supplied = _flank_flag(row.get("prediction_flanks_supplied"))
    limits = prediction_flank_limits(row)
    if supplied is False:
        return True
    flanks = tuple(_flank_key(row.get(column)) for column in ("n_flank", "c_flank"))
    if supplied is True and not all(isinstance(row.get(column), str) for column in ("n_flank", "c_flank")):
        return False
    available = (offset, len(sequence) - offset - length)
    for side, (flank, limit, count) in enumerate(zip(flanks, limits, available)):
        if supplied is None and not flank:
            # Missing legacy context does not declare a terminus.
            continue
        # Unknown limits cannot justify clipping a longer protein context.
        expected_length = count if limit is None else min(limit, count)
        if len(flank) != expected_length:
            return False
        observed = (sequence[offset - expected_length:offset] if side == 0
                    else sequence[offset + length:offset + length + expected_length])
        if observed.upper() != flank:
            return False
    return True


def _prediction_dependence(row):
    # Resolve explicit invocation metadata before annotations or kind defaults
    # without constructing a per-row DataFrame (#984).
    explicit = _dependence_tag(row.get("prediction_mhc_dependence"))
    if explicit is not None:
        return explicit
    return row_mhc_dependence(
        row["kind"],
        allele=row.get("allele"),
        allele_set=row.get("allele_set"),
        has_allele_field="allele" in row,
    )


def _coverage_key(row, name, offset):
    """Internal occurrence key using the public measurement-scope definition."""
    mode = _prediction_dependence(row)
    scope = prediction_mhc_scope(row.get("allele"), dependence=mode, allele_set=row.get("allele_set"))
    allele = scope[1] if scope is not None and mode == "single_allele" else ""
    genotype = ",".join(scope[1:]) if scope is not None and mode == "haplotype" else ""
    return (row["peptide"], allele, row["kind"], genotype, mode, name, offset)


def _raise_on_uncovered_occurrences(
    expanded, unmatched_context, unmatched_counts,
) -> None:
    """Fail loudly when flank mismatch left a kind with no row.

    A peptide whose only cached rows were predicted in a different
    flanking context is not a cache hit for this occurrence. A compatible
    protein-scanning fallback may fill it before this final coverage check.
    Raise when no compatible result remains, rather than reuse a score
    computed for different neighbours or genotype context.

    Coverage is decided per :func:`_coverage_key` — ``(peptide, allele,
    kind, allele_set, MHC dependence, source, offset)`` — rather than per occurrence,
    because the two are not the same question for a cache holding both a
    flank-reading predictor and one that ignores flanks, or two
    genotypes' haplotype-mode calls for the same peptide and allele.
    Deciding it per occurrence let the surviving kind or genotype vouch
    for the excluded one, so a presentation score predicted in another
    context disappeared behind an affinity row, or behind a different
    genotype's row, and the caller read the silence as a weak presenter
    (#302).

    A kind the cache simply does not hold for a peptide is not this
    situation and stays quiet: only rows that were found and then
    excluded are recorded here.

    *unmatched_counts* is consulted rather than ``len(unmatched_context
    [key])`` because the latter is capped at
    :data:`_MAX_STORED_MISMATCHES_PER_KEY`: a cache can hold more
    distinct mismatched flanking contexts for one key than are worth
    storing to preview, but the message should still say truthfully how
    many exist rather than silently under-reporting once the cap is hit.
    """
    if not unmatched_context:
        return
    covered = {
        _coverage_key(r, r["source_sequence_name"], r["offset"])
        for r in expanded
    }
    # Every key element is a str except offset, which is an int -- both
    # orderable and type-consistent within their position across every
    # key, so plain `sorted()` gives the natural, numeric offset order.
    # An earlier `key=repr` sorted offsets as strings instead ("10"
    # before "9"), reporting a later occurrence as if it were first.
    uncovered = sorted(key for key in unmatched_context if key not in covered)
    if not uncovered:
        return
    peptide, allele, kind, allele_set, _mode, name, offset = uncovered[0]
    # Distinct cache keys can share strings but declare different window limits.
    stored_rows = unmatched_context[uncovered[0]]
    contexts = [
        f"n_flank={_flank_key(row.get('n_flank'))!r}, "
        f"c_flank={_flank_key(row.get('c_flank'))!r}, "
        f"window_limits={prediction_flank_limits(row)!r}"
        for row in stored_rows
    ]
    contexts_extra = _more_suffix(
        unmatched_counts[uncovered[0]], len(contexts),
    )
    if len(contexts) == 1:
        context_clause = f"an incompatible flanking context ({contexts[0]})"
    else:
        joined = "; ".join(contexts)
        context_clause = (
            f"incompatible flanking contexts ({joined}){contexts_extra}"
        )
    occurrences_extra = _more_suffix(len(uncovered), 1)
    genotype_clause = f" (genotype {allele_set!r})" if allele_set else ""
    raise CachedPredictorCoverageError(
        f"CachedPredictor: {peptide!r} occurs in {name!r} at offset "
        f"{offset}, but the only cached {kind!r} prediction(s) for it and "
        f"allele {allele!r}{genotype_clause} were made in {context_clause}, "
        f"so their scores are not predictions about this "
        f"occurrence{occurrences_extra}. Unknown window limits cannot justify "
        f"clipping longer context. Re-predict these sequences, or supply the "
        f"original scanner's documented window limits."
    )
