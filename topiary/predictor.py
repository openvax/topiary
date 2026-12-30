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

"""Core MHC epitope prediction orchestration via `TopiaryPredictor`.

Coordinates one or more configured `mhctools` (or `CachedPredictor`) models
across named protein sequences, whole peptides, explicit peptide occurrences,
`ProteinFragment` records, and `varcode` variant effects, then normalizes
output into Topiary's long-form prediction schema and applies optional
wildtype/self-nearest passes, DSL filtering, and ranking.
"""

import logging
import sys
from typing import Any

import numpy as np
import pandas as pd
from varcode import DEFAULT_RAISE_ON_ERROR

from .protein_inputs import (
    filter_protein_sequences, predict_panel_proteins, predict_protein_batch, predict_protein_windows,
    predict_x_free_proteins, protein_scan_flank_lengths,
)

from .ranking import (
    ALLELE_SET_COLUMN,
    kind_value,
    format_allele_set,
    apply_filter,
    apply_sort,
    as_dsl_node,
    as_dsl_nodes,
    is_stated,
    prediction_mhc_scope,
    row_mhc_dependence,
    stated_values,
)
from .io import model_version_str
from .wide import concat_frames
from .protein_fragment import unique_fragments
from .prediction_batch import predict_with_cache_miss_report
from .sequence_helpers import check_padding_around_mutation

from ._predictor_specs import (
    _build_model_lookup as _build_model_lookup,
    _describe_model_record,
    _model_metadata_name,
    _model_metadata_versions,
    _resolve_model_name as _resolve_model_name,
    _unique_model_keys,
    is_whole_peptide_epitope_model,
    model_accepts_peptide_length,
    model_from_spec,
    model_scan_peptide_lengths,
)
from ._predictor_frames import (
    _MUTATION_END_KEY as _MUTATION_END_KEY,
    _MUTATION_START_KEY as _MUTATION_START_KEY,
    _RECORD_COLUMN,
    _SUBSEQ_OFFSET_KEY as _SUBSEQ_OFFSET_KEY,
    _add_legacy_mutation_columns,
    _attach_expression_data as _attach_expression_data,
    _normalize_prediction_frame as _normalize_prediction_frame,
    _transcript_expression_dict_from_data,
    fragment_from_effect,
    from_predictions,
)

__all__ = [
    "TopiaryPredictor",
    "describe_prediction_models",
    "fragment_from_effect",
    "from_predictions",
    "model_from_spec",
]

_MODEL_KEY_COLUMN = "_topiary_model_key"
_WT_OFFSET_COLUMN = "_topiary_wt_peptide_offset"


class TopiaryPredictor:
    """Predict, annotate, filter, and rank MHC-presented peptides.

    `TopiaryPredictor` wraps one or more configured `mhctools` models (or
    `CachedPredictor` instances) and exposes uniform entry points for every
    antigen source supported by Topiary:

    - `predict_from_named_sequences()` / `predict_from_sequences()` —
      sliding-window scans of protein sequences.
    - `predict_from_named_peptides()` — whole-peptide scoring without
      windowing (including allele-free peptide predictors).
    - `predict_from_peptide_occurrences()` — exact peptide occurrences
      with explicit source coordinates and flanking context.
    - `predict_from_fragments()` — `ProteinFragment` candidates from any
      source (variants, fusions, splice junctions, non-canonical ORFs, or
      external pipelines).
    - `predict_from_variants()` / `predict_from_mutation_effects()` —
      `varcode` variant and effect collections with optional expression data.

    All entry points normalize model output into Topiary's long-form
    `pandas.DataFrame` schema (one row per peptide, allele, and prediction
    kind), optionally attach nearest-self (`self_proteome` /
    `predict_self_nearest`) annotations and predictions, and apply configured
    `filter_by` and `sort_by` DSL expressions. Optional wildtype comparator
    scoring (`predict_wt`) applies to fragment, variant, and effect entry
    points (`predict_from_fragments()`, `predict_from_variants()`,
    `predict_from_mutation_effects()`) and comparator-bearing occurrence
    inputs (`predict_from_peptide_occurrences()`), and does not apply to
    `predict_from_named_sequences()`, `predict_from_sequences()`, or
    `predict_from_named_peptides()`.
    """

    def __init__(
        self,
        models=None,
        alleles=None,
        filter_by=None,
        sort_by=None,
        sort_direction="auto",
        default_methods=None,
        padding_around_mutation=None,
        only_novel_epitopes=False,
        raise_on_error=DEFAULT_RAISE_ON_ERROR,
        mhc_model=None,
        mhc_models=None,
        self_proteome=None,
        predict_self_nearest=False,
        predict_wt=False,
        name=None,
        cache_miss_handler=None,
        protein_x_policy="skip",
    ):
        """
        Parameters
        ----------
        models : class, factory, instance, str, or list
            Predictor model(s), each built by :func:`model_from_spec`.
            Can be:

            - A model class or factory, or a list of them. mhctools'
              ``NetMHCpan``, ``NetMHC`` and ``NetMHCIIpan`` are factories
              that choose a class from the installed tool's version;
              either form is built here, and takes ``alleles`` when the
              model uses them::

                  TopiaryPredictor(models=[NetMHCpan, MHCflurry], alleles=["A0201"])

            - A model instance or list of instances::

                  TopiaryPredictor(models=NetMHCpan(alleles=["A0201"]))

            - A case-insensitive mhctools registry or public class name, or list::

                  TopiaryPredictor(
                      models=["netmhcpan41", "mhcflurry"],
                      alleles=["A0201"],
                  )

              A name that mhctools registers for a factory, such as
              ``"netmhcpan"``, means in Python what it means on the
              command line: the installed version of that tool.

        alleles : list of str, optional
            HLA alleles, required when a model class or factory built here
            takes them. Allele-free models do not receive this argument.
            Pass a configured model instance for other constructor options.

        filter_by : DSLNode or str, optional
            Boolean filter expression. Accepts a parsed DSL node or a
            string that will be parsed::

                filter_by=(Affinity <= 500) | (Presentation.rank <= 2.0)
                filter_by="affinity <= 500 | el.rank <= 2"

        sort_by : DSLNode or list of DSLNode, optional
            Sort expression(s). Multiple expressions act as
            lexicographic tie breakers with missing values falling
            through to later keys::

                sort_by=[Presentation.score, Affinity.score]

            Or a composite::

                sort_by=0.5 * Affinity.score + 0.5 * Presentation.score

        sort_direction : "auto", "asc", or "desc"
            Direction for every sort key; "auto" infers per-key
            (asc for percentile_rank and raw affinity, whether named by
            a DSL field or by a bare column in
            :data:`topiary.LOWER_IS_BETTER_COLUMNS`; desc otherwise).

        default_methods : dict, optional
            Per-kind default ``prediction_method_name``, forwarded to
            ``filter_by`` / ``sort_by`` evaluation.  Needed when this
            predictor runs two models that produce the same kind: an
            unqualified reference like ``sort_by=Affinity.value`` is
            then ambiguous and raises, and this is the only way to
            resolve it through the predictor::

                TopiaryPredictor(
                    models=[NetMHCpan, MHCflurry], alleles=[...],
                    sort_by=Affinity.value,
                    default_methods={"pMHC_affinity": "mhcflurry"},
                )

            Accepts the same key spellings as
            :class:`~topiary.ranking.EvalContext`.  There is
            deliberately no ``group_keys`` counterpart: the predictor
            builds its own frame, so the inferred grouping is right by
            construction.  Use :meth:`TopiaryResult.filter_by` /
            :meth:`~TopiaryResult.sort_by`, which do take one, if you
            joined columns on afterwards.

        padding_around_mutation : int, optional
            Residues of translated sequence to retain on each side. By
            default, keep one less than the longest scan length for candidate
            peptides, plus the context needed by the configured scanners.
            A panel with unbounded context retains the full reference translation.
            A positive explicit value controls the entire retained span.

        only_novel_epitopes : bool
            Keep only peptides with known overlap of a fragment's target
            intervals, including mutation and junction targets. Peptides
            with unknown overlap are excluded. This flag does not establish somatic
            origin or absence from the reference proteome.

        raise_on_error : bool or None
            Inherit Varcode collection handling by default. True raises all
            variant annotation errors and False records them as failures.

        mhc_model, mhc_models : legacy aliases for ``models``.

        predict_self_nearest : bool
            Score each ``self_nearest_peptide`` at its row's allele,
            populating ``self_nearest_value`` / ``_score`` /
            ``_percentile_rank``. Requires ``self_proteome``. The self
            peptide is scored without flanking context — see
            :meth:`_maybe_predict_self_nearest`.

        predict_wt : bool
            If True, run the configured MHC model(s) on each populated
            ``wt_peptide`` and attach ``wt_*`` prediction columns before
            filter/sort expressions are evaluated.  Rows without a
            length-compatible wildtype peptide keep NaN ``wt_*`` values.

        name : str, optional
            Human-readable name for this predictor run.  When provided,
            public prediction outputs include ``prediction_run_name`` with
            this value.  This is run/shard provenance only; logical model
            identity remains ``prediction_method_name``.

        cache_miss_handler : callable, optional
            Explicitly allow partial prediction batches. Receives a structured
            failure record for each skipped model/input pair; retain this report
            alongside the result table. The default raises on cache misses.
            Reporting skips the entire sequence for the affected model, never
            substitutes incompatible scores, and warns about partial results.
            Applies to proteins, peptides, fragments and WT/self-nearest passes.
            See :func:`predict_with_cache_miss_report`. Independent of
            ``raise_on_error``, which only controls variant annotation errors.

        protein_x_policy : {"skip", "windows", "allow"}, default "skip"
            Skip whole protein inputs containing X (case insensitive) and warn.
            ``windows`` instead scores original X-free peptide windows whose
            required model flanks are also X-free, preserving coordinates and
            true termini. Unknown model context skips affected X inputs with a
            warning. ``allow`` passes original inputs unchanged to models that
            support X; model errors remain strict. Applies to named proteins,
            fragments and WT scans; exact peptide APIs are unaffected.
        """
        # --- model setup ---
        raw_models = models or mhc_models or (mhc_model and [mhc_model])
        if raw_models is None:
            raise ValueError("Must provide models")
        if not isinstance(raw_models, (list, tuple)):
            raw_models = [raw_models]

        from mhctools import Panel
        from .historical import HistoricalPredictor

        self.models = []
        for m in raw_models:
            if isinstance(m, HistoricalPredictor):
                raise TypeError("HistoricalPredictor is a sparse source; use lookup_occurrences, "
                                "rescore_candidates, or to_result instead of live TopiaryPredictor inference")
            self.models.append(model_from_spec(m, alleles))
        self._model_keys = _unique_model_keys(self.models)
        self._warned_species_targets: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
        self._check_predictor_species(alleles=alleles)

        # Whole-construct/PK models have no scanning window or flanking requirement;
        # epitope-level whole-peptide models contribute their declared scan lengths.
        scanners = [m for m in self.models if callable(getattr(m, "predict_proteins_dataframe", None))]
        self.epitope_lengths = tuple(sorted({
            length for model in (scanners or self.models)
            for length in model_scan_peptide_lengths(model)
        }))
        self.candidate_padding = check_padding_around_mutation(
            given_padding=padding_around_mutation,
            epitope_lengths=self.epitope_lengths,
        )
        # The outermost eligible peptide can end exactly at the edge of
        # the candidate span. Keep its model context outside that span.
        padding = self.candidate_padding
        full_protein = False
        if not padding_around_mutation and self.epitope_lengths:
            for model in scanners:
                lengths = model_scan_peptide_lengths(model)
                if not lengths:
                    continue
                span = max(lengths) - 1 if only_novel_epitopes else self.candidate_padding
                limits = protein_scan_flank_lengths(model)
                if isinstance(model, Panel) and limits is None:
                    full_protein = True
                if limits is not None:
                    padding = max(padding, span + max(limits))

        # An unbounded slice is safe for reference translation, which clips
        # at both termini. Never pass that bound to the RNA assembler.
        self.padding_around_mutation = sys.maxsize if full_protein else padding
        self.rna_protein_sequence_length = 2 * padding + 1 if padding > self.candidate_padding else None

        # --- filter / sort ---
        self.filter_by = as_dsl_node(filter_by) if filter_by is not None else None
        self.sort_by = as_dsl_nodes(sort_by)
        self.sort_direction = sort_direction
        self.default_methods = default_methods

        self.only_novel_epitopes = only_novel_epitopes
        self.raise_on_error = raise_on_error
        if cache_miss_handler is not None and not callable(cache_miss_handler):
            raise TypeError("cache_miss_handler must be callable or None")
        self.cache_miss_handler = cache_miss_handler
        if protein_x_policy not in {"skip", "windows", "allow"}:
            raise ValueError("protein_x_policy must be skip, windows or allow")
        self.protein_x_policy = protein_x_policy
        self.self_proteome = self_proteome
        self.predict_self_nearest = predict_self_nearest
        self.predict_wt = predict_wt
        if name is None:
            self.name = None
        else:
            name = str(name).strip()
            self.name = name or None

    def _check_predictor_species(self, *, alleles=None, species=None):
        """Validate species-specific processing, presentation, and TAP models against host alleles/species."""
        from .class1_processing import _normalize_all_host_species_names, check_predictor_species

        host_species = _normalize_all_host_species_names(species)
        extra_alleles = (
            [alleles]
            if isinstance(alleles, str)
            else list(alleles) if alleles is not None else []
        )
        key = (tuple(extra_alleles), tuple(host_species))
        if key in self._warned_species_targets:
            return
        emitted = check_predictor_species(
            self.models,
            alleles=extra_alleles,
            species=host_species or None,
        )
        if emitted:
            self._warned_species_targets.add(key)

    @property
    def mhc_model(self):
        """Backward-compatible access to the first (or only) model."""
        return self.models[0]

    @property
    def mhc_models(self):
        """Backward-compatible alias for ``models``."""
        return self.models

    @property
    def kind_support(self):
        """Per-model MHC context for each emitted prediction kind.

        Returns a dict mapping ``model_key -> {kind -> {"mhc_dependence",
        "mhc_class"}}``, mirroring ``mhctools.BasePredictor.kind_support()``
        per configured model. ``mhc_dependence`` is one of ``"none"``,
        ``"single_allele"``, ``"haplotype"``; ``mhc_class`` is one of
        ``"none"``, ``"I"``, ``"II"``, ``"both"``. Properties are
        per-(model, kind), not per-kind alone — e.g. MHCflurry reports
        ``pMHC_presentation`` as ``single_allele`` or ``haplotype`` depending
        on its configured ``presentation_allele_mode``.

        Models that don't report it — mhctools predictors older than
        3.13.7, and hand-rolled ones — are omitted rather than raising,
        so a mixed set still reports what is known. Consumers treat a
        missing model as "no metadata" and fall back to reading the rows.
        """
        support = {}
        for key, model in zip(self._model_keys, self.models):
            reported = getattr(model, "kind_support", None)
            if not callable(reported):
                continue
            support[key] = dict(reported())
        return support

    @property
    def supported_kinds(self):
        """Tuple of unique prediction kinds emitted across configured models."""
        seen = []
        seen_set = set()
        for model in self.models:
            for kind in model.supported_kinds:
                if kind not in seen_set:
                    seen_set.add(kind)
                    seen.append(kind)
        return tuple(seen)

    # ------------------------------------------------------------------
    # Prediction entry-points
    # ------------------------------------------------------------------

    def predict_from_named_sequences(self, name_to_sequence_dict):
        """Scan proteins and score every window a model can score.

        Parameters
        ----------
        name_to_sequence_dict : dict (str -> str)
            Mapping of sequence names to amino acid sequences. Proteins with
            X are skipped with a warning by default; ``protein_x_policy="windows"``
            retains only usable X-free windows with their original context.
            Retained names and sequences pass unchanged to each producer.
            An all-excluded batch returns an empty prediction table.

        Returns
        -------
        pandas.DataFrame with columns:
            source_sequence_name, peptide, peptide_offset, peptide_length,
            allele, kind, score, value, affinity, percentile_rank,
            prediction_method_name, predictor_version, n_flank, c_flank.
            If ``name`` was provided at construction time, also includes
            ``prediction_run_name``.
        """
        df = self._predict_raw(name_to_sequence_dict)
        return self._attach_result_attrs(
            self._strip_internal_columns(self._apply_filter(df))
        )

    def predict_from_named_peptides(self, name_to_peptide_dict):
        """
        Score complete peptides as supplied, without sliding windows.

        This is also the entry point for peptide-only predictors such as
        PeptiVerse and PlifePred2. They do not require alleles, and retain
        their own peptide-length/domain validation. Whole-peptide half-life
        is not a prediction for every MHC ligand within that peptide.

        Parameters
        ----------
        name_to_peptide_dict : dict (str -> str)
            Mapping of peptide names to amino acid sequences.

        Returns
        -------
        pandas.DataFrame with columns:
            source_sequence_name, peptide, peptide_offset, peptide_length,
            allele, kind, score, value, affinity, percentile_rank,
            prediction_method_name, predictor_version, n_flank, c_flank.
            If ``name`` was provided at construction time, also includes
            ``prediction_run_name``.
        """
        df = self._predict_raw_peptides(name_to_peptide_dict)
        return self._attach_result_attrs(
            self._strip_internal_columns(self._apply_filter(df))
        )

    def predict_from_peptide_occurrences(self, occurrences, *, use_flanks=True):
        """Predict exact occurrences with their source context, without scanning.

        Parameters
        ----------
        occurrences : pandas.DataFrame or iterable of mappings
            Explicit ``prediction_id``, peptide and optional source coordinates,
            source sequence, flanks and non-prediction annotations. An exact
            source sequence and offset derive missing flanks. Identity is
            unique by ID, peptide, offset and supplied sample keys. See
            :func:`predict_peptide_occurrences` for validation and scope rules.
        use_flanks : bool
            Use supplied flanks. False explicitly requests peptide-only scores,
            while preserving original occurrence context in the output.

        Returns
        -------
        pandas.DataFrame
            Configured-model predictions with all occurrence identities. Empty
            input calls no predictor. Explicit filter/sort settings operate at
            occurrence scope. As for named peptides, ``only_novel_epitopes``
            does not reinterpret the caller's already-selected peptide universe.
            ``predict_wt`` scores only supplied comparators with their supplied
            context; ``cache_miss_handler`` explicitly enables partial results.
        """
        from .peptide_occurrences import predict_peptide_occurrences
        occurrences = pd.DataFrame(occurrences)
        frames = []
        cache_miss_handler = self.cache_miss_handler
        for model, model_key in zip(self.models, self._model_keys):
            handler = None if cache_miss_handler is None else (
                lambda report, key=model_key, fn=cache_miss_handler: fn(dict(report, model_key=key)))
            frames.append(self._attach_model_key(predict_peptide_occurrences(
                occurrences, model, use_flanks=use_flanks, predict_wt=self.predict_wt,
                on_miss=handler), model_key))
        df = concat_frames(frames) if frames else pd.DataFrame()
        keys = ["prediction_id", "peptide", "peptide_offset", "allele"] + [
            column for column in ("sample_name", "candidate_sample") if column in occurrences]
        if "peptide_inference_identity" in df.columns and df["peptide_inference_identity"].map(is_stated).any():
            keys.append("peptide_inference_identity")
        return self._attach_result_attrs(self._strip_internal_columns(
            self._apply_filter(df, group_keys=keys)).reset_index(drop=True))

    def _predict_raw(self, name_to_sequence_dict, *, windows=None):
        """Run models and format output, without applying filter/ranking."""
        protein_entries = []
        epitope_peptide_entries = []
        for idx, (model, model_key) in enumerate(zip(self.models, self._model_keys)):
            if callable(getattr(model, "predict_proteins_dataframe", None)):
                protein_entries.append((idx, model, model_key))
            elif is_whole_peptide_epitope_model(model):
                epitope_peptide_entries.append((idx, model, model_key))
            else:
                raise ValueError(
                    f"{type(model).__name__} scores whole peptides, not protein "
                    "windows. Use predict_from_named_peptides with the complete "
                    "peptides to score."
                )

        direct_scan_lengths: list[int] = []
        if not protein_entries and epitope_peptide_entries:
            length_set: set[int] = set()
            for _idx, model, _model_key in epitope_peptide_entries:
                length_set.update(model_scan_peptide_lengths(model))
            direct_scan_lengths = sorted(length_set)
            if not direct_scan_lengths:
                names = ", ".join(type(m).__name__ for _, m, _ in epitope_peptide_entries)
                raise ValueError(
                    f"Cannot scan protein sequences with whole-peptide epitope "
                    f"model(s) ({names}) without peptide lengths. Set "
                    "default_peptide_lengths on the model or pair it with a "
                    "protein-window model."
                )

        name_to_sequence_dict = filter_protein_sequences(
            name_to_sequence_dict, allow_x=self.protein_x_policy != "skip")
        if not name_to_sequence_dict:
            return from_predictions([])

        results_by_index: dict[int, pd.DataFrame] = {}
        for idx, model, model_key in protein_entries:
            results_by_index[idx] = self._predict_raw_for_model(
                model, name_to_sequence_dict, model_key=model_key, windows=windows
            )

        if epitope_peptide_entries:
            if protein_entries:
                occurrences_df = self._candidate_occurrences_from_frames(
                    [results_by_index[idx] for idx, _, _ in protein_entries]
                )
            else:
                occurrences_df = self._slice_candidate_occurrences(
                    name_to_sequence_dict, direct_scan_lengths, windows=windows
                )
            for idx, model, model_key in epitope_peptide_entries:
                results_by_index[idx] = self._predict_staged_epitopes_for_model(
                    model, occurrences_df, model_key=model_key, stage="protein"
                )

        ordered_dfs = [results_by_index[i] for i in range(len(self.models))]
        if not ordered_dfs:
            return pd.DataFrame()
        return concat_frames(ordered_dfs)

    def _candidate_occurrences_from_frames(self, frames):
        """Extract unique candidate peptide occurrences from protein-window frames."""
        cols = ["source_sequence_name", "peptide_offset", "peptide", "peptide_length"]
        non_empty = [
            f[cols] for f in frames
            if not f.empty and all(c in f.columns for c in cols)
        ]
        if not non_empty:
            return pd.DataFrame(columns=cols)
        occ = pd.concat(non_empty, ignore_index=True).drop_duplicates(subset=cols)
        if self.protein_x_policy == "windows":
            occ = occ[~occ["peptide"].astype(str).str.upper().str.contains("X", regex=False)]
        return occ.reset_index(drop=True)

    def _slice_candidate_occurrences(
        self, name_to_sequence_dict, peptide_lengths, windows=None
    ):
        """Slice sliding peptide windows directly when all models are whole-peptide epitope models."""
        rows = []
        skip_x = self.protein_x_policy == "windows"
        if windows is not None:
            allowed_lengths = set(peptide_lengths)
            seen: set[tuple[Any, int, int]] = set()
            for name, offset, length in windows:
                offset_i = int(offset)
                length_i = int(length)
                key = (name, offset_i, length_i)
                if (
                    key in seen
                    or name not in name_to_sequence_dict
                    or length_i not in allowed_lengths
                ):
                    continue
                seq_str = str(name_to_sequence_dict[name])
                if offset_i < 0 or length_i <= 0 or offset_i + length_i > len(seq_str):
                    continue
                peptide = seq_str[offset_i : offset_i + length_i].upper()
                if skip_x and "X" in peptide:
                    continue
                seen.add(key)
                rows.append({
                    "source_sequence_name": name,
                    "peptide_offset": offset_i,
                    "peptide": peptide,
                    "peptide_length": length_i,
                })
        else:
            for name, sequence in name_to_sequence_dict.items():
                seq_str = str(sequence)
                seq_len = len(seq_str)
                for length in peptide_lengths:
                    if length <= 0 or length > seq_len:
                        continue
                    for offset in range(seq_len - length + 1):
                        peptide = seq_str[offset : offset + length].upper()
                        if skip_x and "X" in peptide:
                            continue
                        rows.append({
                            "source_sequence_name": name,
                            "peptide_offset": offset,
                            "peptide": peptide,
                            "peptide_length": length,
                        })
        if not rows:
            return pd.DataFrame(
                columns=["source_sequence_name", "peptide_offset", "peptide", "peptide_length"]
            )
        return pd.DataFrame(rows)

    def _predict_staged_epitopes_for_model(
        self, model, occurrences_df, model_key=None, stage="protein"
    ):
        """Score staged candidate peptide occurrences with a whole-peptide epitope model."""
        if occurrences_df.empty:
            return from_predictions([])
        accepted_mask = occurrences_df["peptide_length"].map(
            lambda length: model_accepts_peptide_length(model, int(length))
        )
        filtered_occ = occurrences_df.loc[accepted_mask].reset_index(drop=True)
        if filtered_occ.empty:
            return from_predictions([])

        def _predict_batch(peptide_map):
            peptides = list(peptide_map.values())
            if callable(getattr(model, "predict_dataframe", None)):
                model_df = model.predict_dataframe(peptides)
            else:
                model_df = model.predict_peptides_dataframe(peptides)
            if model_df.empty:
                return model_df.copy()
            expanded_df = model_df.drop(
                columns=["source_sequence_name", "offset", "peptide_offset", "peptide_length"],
                errors="ignore",
            ).merge(
                filtered_occ[["source_sequence_name", "peptide_offset", "peptide", "peptide_length"]],
                on="peptide",
                how="inner",
            )
            return self._attach_model_key(
                self._attach_allele_set(
                    self._format_prediction_df(expanded_df), model
                ),
                model_key,
            )

        unique_peptides = filtered_occ["peptide"].drop_duplicates().tolist()
        result = predict_with_cache_miss_report(
            _predict_batch,
            {peptide: peptide for peptide in unique_peptides},
            on_miss=self.cache_miss_handler,
            context=self._cache_miss_context(model, model_key, stage),
        )
        if result.empty:
            empty = from_predictions([])
            for column in result:
                if column not in empty:
                    empty[column] = result[column]
            return empty
        return result

    def _predict_raw_for_model(self, model, name_to_sequence_dict, model_key=None, stage="protein",
                               *, windows=None):
        """Run one model on proteins, preserving source-sequence context."""
        from mhctools import Panel
        from mhctools.base_predictor import BasePredictor
        from .cached import CachedPredictor

        # An overridden protein scanner can have additional semantics (e.g.
        # a panel). Preserve its dispatch and select its rows afterwards.
        native = (
            getattr(model.predict_proteins_dataframe, "__func__", None)
            is BasePredictor.predict_proteins_dataframe
            and getattr(model.predict_proteins, "__func__", None) is BasePredictor.predict_proteins
        )
        selected = native or isinstance(model, (CachedPredictor, Panel)) or callable(
            getattr(model, "protein_input_flank_lengths", None)
        )

        already_normalized = False

        def predict_batch(inputs):
            nonlocal already_normalized
            batch = None
            if selected and windows is not None:
                # Cache retries can cover a subset of the original inputs.
                lengths = model_scan_peptide_lengths(model)
                batch = [w for w in windows if w[0] in inputs and w[2] in lengths]
            if isinstance(model, Panel):
                return predict_panel_proteins(
                    model, inputs, windows=batch, x_free=self.protein_x_policy == "windows")
            if self.protein_x_policy == "windows":
                return predict_x_free_proteins(model, inputs, windows=batch)
            if batch is not None:
                out = predict_protein_windows(model, inputs, batch)
                if not isinstance(model, CachedPredictor):
                    already_normalized = True
                return out
            return predict_protein_batch(model, inputs)

        model_df = predict_with_cache_miss_report(
            predict_batch,
            name_to_sequence_dict,
            on_miss=self.cache_miss_handler,
            context=self._cache_miss_context(model, model_key, stage))
        if isinstance(model, Panel):
            # The panel path already normalized each step with its own
            # inference context and genotype before combining the results.
            return self._attach_model_key(model_df, model_key)
        # predict_protein_windows() already called validate_protein_predictions()
        # (annotate_protein_prediction_context + from_predictions); skip the
        # redundant copy + normalization pass when no fallback merge happened (#982).
        if (
            already_normalized
            and self.cache_miss_handler is None
            and not model_df.empty
            and "peptide_offset" in model_df.columns
            and "offset" not in model_df.columns
            and "predictor_name" not in model_df.columns
        ):
            formatted = model_df
        else:
            from .protein_predictions import annotate_protein_prediction_context
            model_df = annotate_protein_prediction_context(model_df, model)
            formatted = self._format_prediction_df(model_df)
        if windows is not None and not selected and not formatted.empty:
            keys = pd.MultiIndex.from_frame(
                formatted[["source_sequence_name", "peptide_offset", "peptide_length"]])
            formatted = formatted.loc[keys.isin(windows)].reset_index(drop=True)
        return self._attach_model_key(
            self._attach_allele_set(
                formatted, model
            ),
            model_key,
        )

    def _predict_raw_peptides(self, name_to_peptide_dict):
        """Run models on peptides as-is, without sliding-window scanning."""
        dfs = []
        for model, model_key in zip(self.models, self._model_keys):
            model_df = self._predict_raw_peptides_for_model(
                model, name_to_peptide_dict, model_key=model_key
            )
            dfs.append(model_df)
        if not dfs:
            return pd.DataFrame()
        return concat_frames(dfs)

    def _predict_raw_peptides_for_model(
        self, model, name_to_peptide_dict, model_key=None, stage="peptide"
    ):
        """Run one model on peptides as-is, without sliding-window scanning."""
        result = predict_with_cache_miss_report(
            lambda inputs: self._predict_named_peptide_batch(model, inputs, model_key),
            name_to_peptide_dict, on_miss=self.cache_miss_handler,
            context=self._cache_miss_context(model, model_key, stage))
        # All inputs may have been reported as missing. Preserve an empty
        # table schema just as the protein path does, including for CSV output.
        if result.empty:
            empty = from_predictions([])
            for column in result:
                if column not in empty:
                    empty[column] = result[column]
            return empty
        return result

    def _cache_miss_context(self, model, model_key, stage):
        """Provenance for one configured model's prediction pass."""
        return dict(model_key=model_key, prediction_method_name=str(_model_metadata_name(model)),
                    predictor_version=model_version_str(getattr(model, "predictor_version", None)), stage=stage)

    def _predict_named_peptide_batch(self, model, name_to_peptide_dict, model_key):
        """Expand one successful raw peptide batch onto its input names."""
        if not name_to_peptide_dict:
            return pd.DataFrame()

        from mhctools import PeptideInput
        from .serialization import normalize_python_types

        has_peptide_inputs = any(
            isinstance(value, PeptideInput) for value in name_to_peptide_dict.values()
        )
        if not has_peptide_inputs:
            peptide_names_df = pd.DataFrame(
                {
                    "source_sequence_name": list(name_to_peptide_dict.keys()),
                    "peptide": list(name_to_peptide_dict.values()),
                }
            )
            peptide_list = peptide_names_df["peptide"].drop_duplicates().tolist()
            if hasattr(model, "predict_dataframe"):
                model_df = model.predict_dataframe(peptide_list)
            else:
                model_df = model.predict_peptides_dataframe(peptide_list)
            expanded_df = self._expand_named_peptide_predictions(
                model_df, peptide_names_df
            )
            return self._attach_model_key(
                self._attach_allele_set(
                    self._format_prediction_df(expanded_df), model
                ),
                model_key,
            )

        rows = []
        unique_by_key: dict[tuple[str, str], Any] = {}
        for name, item in name_to_peptide_dict.items():
            if isinstance(item, PeptideInput):
                seq = item.sequence
                identity = str(item.inference_identity_sha256)
                input_dict = normalize_python_types(item.to_dict())
                offset = item.source_start
            elif isinstance(item, str):
                seq = item
                identity = ""
                input_dict = None
                offset = 0
            else:
                raise TypeError(
                    "predict_from_named_peptides values must be peptide strings "
                    f"or mhctools.PeptideInput; got {type(item).__name__}"
                )
            rows.append({
                "source_sequence_name": name,
                "peptide": seq,
                "peptide_inference_identity": identity,
                "_requested_item": item,
                "_requested_peptide_input": input_dict,
                "_requested_peptide_offset": offset,
            })
            unique_by_key.setdefault((seq, identity), item)

        peptide_names_df = pd.DataFrame(rows)
        unique_inputs = list(unique_by_key.values())
        if hasattr(model, "predict_dataframe"):
            model_df = model.predict_dataframe(unique_inputs)
        else:
            model_df = model.predict_peptides_dataframe(unique_inputs)
        expanded_df = self._expand_named_peptide_predictions(
            model_df, peptide_names_df
        )
        return self._attach_model_key(
            self._attach_allele_set(
                self._format_prediction_df(expanded_df), model
            ),
            model_key,
        )

    def _attach_model_key(self, df, model_key):
        """Attach the configured-model key used for internal joins."""
        if df.empty or model_key is None:
            return df
        df = df.copy()
        df[_MODEL_KEY_COLUMN] = model_key
        return df

    @staticmethod
    def _attach_allele_set(df, model):
        """Record the genotype a haplotype-mode prediction was scored against.

        MHCflurry's presentation predictor in haplotype mode scores a
        peptide against the sample's whole allele list and reports the
        allele it deconvolved as the likeliest presenter.  mhctools puts
        that one allele in the row, which reads exactly like a
        per-allele prediction — so the frame loses the fact that the
        score is about the set.  Writing ``allele_set`` keeps ``allele``
        readable while making the row say what it is, and keeps saying
        it through a TSV round-trip, where ``kind_support`` cannot
        follow.
        """
        if df.empty or "kind" not in df.columns:
            return df
        from ._predictor_specs import iter_panel_leaf_steps, model_alleles_for_kind
        from mhctools import Panel

        def _stamp_step_dependence(frame, step_model, row_mask):
            support_fn = getattr(step_model, "kind_support", None)
            if not callable(support_fn):
                return frame
            step_support = support_fn()
            if not step_support:
                return frame
            if "prediction_mhc_dependence" not in frame.columns:
                frame["prediction_mhc_dependence"] = pd.Series(
                    pd.NA, index=frame.index, dtype="string"
                )
            else:
                frame["prediction_mhc_dependence"] = frame[
                    "prediction_mhc_dependence"
                ].astype("string")
            for k, meta in step_support.items():
                dep = meta.get("mhc_dependence")
                if not dep:
                    continue
                target_mask = (
                    row_mask
                    & frame["kind"].eq(kind_value(k))
                    & ~stated_values(frame["prediction_mhc_dependence"])
                )
                if target_mask.any():
                    frame.loc[target_mask, "prediction_mhc_dependence"] = str(dep)
            return frame

        if isinstance(model, Panel):
            has_haplotype = False
            step_infos = []
            for step in iter_panel_leaf_steps(model):
                s_fn = getattr(step, "kind_support", None)
                if not callable(s_fn):
                    continue
                s_map = s_fn()
                step_name = getattr(step, "name", None)
                step_infos.append((step, step_name, s_map))
                if any(m.get("mhc_dependence") == "haplotype" for m in s_map.values()):
                    has_haplotype = True
            if not step_infos:
                return df
            df = df.copy()
            has_method_col = "prediction_method_name" in df.columns
            if has_haplotype and ALLELE_SET_COLUMN not in df.columns:
                df[ALLELE_SET_COLUMN] = ""
            for step, step_name, s_map in step_infos:
                if has_method_col and step_name:
                    step_mask = df["prediction_method_name"].astype(str).eq(str(step_name))
                else:
                    step_mask = pd.Series(True, index=df.index)
                df = _stamp_step_dependence(df, step, step_mask)
                for k, meta in s_map.items():
                    if meta.get("mhc_dependence") != "haplotype":
                        continue
                    kv = kind_value(k)
                    aset = format_allele_set(
                        model_alleles_for_kind(step, kv, mhc_dependence="haplotype")
                    )
                    if not aset:
                        continue
                    hap_mask = step_mask & df["kind"].eq(kv)
                    if "prediction_mhc_dependence" in df.columns:
                        hap_mask &= df["prediction_mhc_dependence"].astype(str).eq("haplotype")
                    if hap_mask.any():
                        df.loc[hap_mask, ALLELE_SET_COLUMN] = aset
            return df

        support = getattr(model, "kind_support", None)
        if not callable(support):
            return df
        genotype_kinds = {
            kind_value(kind)
            for kind, meta in support().items()
            if meta.get("mhc_dependence") == "haplotype"
        }
        if not genotype_kinds:
            return df

        allele_set_by_kind = {
            kind: format_allele_set(
                model_alleles_for_kind(model, kind, mhc_dependence="haplotype")
            )
            for kind in genotype_kinds
        }
        allele_set_by_kind = {k: v for k, v in allele_set_by_kind.items() if v}
        if not allele_set_by_kind:
            return df
        df = df.copy()
        df = _stamp_step_dependence(df, model, pd.Series(True, index=df.index))
        if ALLELE_SET_COLUMN not in df.columns:
            df[ALLELE_SET_COLUMN] = ""
        for kind, allele_set in allele_set_by_kind.items():
            df.loc[df["kind"].eq(kind), ALLELE_SET_COLUMN] = allele_set
        return df

    def _strip_internal_columns(self, df):
        """Remove private Topiary plumbing columns from public output."""
        return df.drop(
            columns=[_MODEL_KEY_COLUMN, _WT_OFFSET_COLUMN],
            errors="ignore",
        )

    def _attach_result_attrs(self, df):
        """Attach lightweight metadata to public DataFrame outputs."""
        if self.name is not None:
            df = df.copy()
            df["prediction_run_name"] = self.name

        model_versions = {}
        observed_methods = []
        if "prediction_method_name" in df.columns:
            observed_methods = [
                str(method).strip()
                for method in df["prediction_method_name"].dropna().unique()
                if str(method).strip()
            ]
        if "prediction_method_name" in df.columns and "predictor_version" in df.columns:
            for method, rows in (
                df.dropna(subset=["prediction_method_name"])
                .groupby("prediction_method_name", sort=False)
            ):
                method_str = str(method).strip()
                if not method_str:
                    continue
                for version in rows["predictor_version"]:
                    version_str = model_version_str(version)
                    if version_str:
                        model_versions[method_str] = version_str
                        break

        fallback_versions = _model_metadata_versions(self.models)
        if observed_methods:
            for method in observed_methods:
                if not model_versions.get(method) and fallback_versions.get(method):
                    model_versions[method] = fallback_versions[method]
        elif not model_versions:
            model_versions.update(fallback_versions)

        if model_versions:
            df.attrs["topiary_models"] = model_versions
        return df

    def _expand_named_peptide_predictions(self, model_df, peptide_names_df):
        """Attach the original peptide names to model predictions."""
        if model_df.empty:
            return model_df.copy()

        if "_requested_item" in peptide_names_df.columns:
            from mhctools import PeptideInput
            from .cached import prediction_peptide_input_matches

            model_rows = model_df.to_dict("records")
            by_peptide: dict[str, list[dict[str, Any]]] = {}
            for row in model_rows:
                by_peptide.setdefault(str(row["peptide"]), []).append(row)
            expanded_rows = []
            for req in peptide_names_df.to_dict("records"):
                item = req["_requested_item"]
                candidates = by_peptide.get(req["peptide"], ())
                for matched in candidates:
                    if not prediction_peptide_input_matches(matched, item):
                        continue
                    row = dict(matched)
                    row["source_sequence_name"] = req["source_sequence_name"]
                    if isinstance(item, PeptideInput):
                        row["peptide_input"] = req["_requested_peptide_input"]
                        row["peptide_inference_identity"] = req["peptide_inference_identity"]
                    for offset_column in ("offset", "peptide_offset"):
                        if offset_column in row:
                            row[offset_column] = req["_requested_peptide_offset"]
                    if "offset" not in row and "peptide_offset" not in row:
                        row["peptide_offset"] = req["_requested_peptide_offset"]
                    expanded_rows.append(row)
            if not expanded_rows:
                return model_df.iloc[:0].copy()
            return pd.DataFrame(expanded_rows)

        expanded_df = model_df.drop(
            columns=["source_sequence_name"], errors="ignore"
        ).merge(peptide_names_df, on="peptide", how="inner")

        # The caller supplied each peptide whole and named it, so the
        # peptide starts at 0 of the sequence now named as its source.
        # Both spellings are reset, not just mhctools': a producer that
        # already speaks topiary's vocabulary (a cache loaded from a
        # previous run) carries the offset the peptide had in whatever
        # protein it was originally found in, and leaving that in place
        # reports the peptide as sitting partway through itself.
        for offset_column in ("offset", "peptide_offset"):
            if offset_column in expanded_df.columns:
                expanded_df[offset_column] = 0
        return expanded_df

    def _format_prediction_df(self, df):
        """Normalize mhctools prediction output to Topiary's schema."""
        return _normalize_prediction_frame(df)

    @staticmethod
    def _node_references(node, *, scopes=(), columns=(), prefixes=()):
        """Whether a DSL AST touches any given comparator scope or column."""
        if node is None:
            return False
        stack = [node]
        while stack:
            n = stack.pop()
            if n is None:
                continue
            scope = getattr(n, "scope", "")
            if scope and scope in scopes:
                return True
            col_name = getattr(n, "col_name", None)
            if isinstance(col_name, str):
                if col_name in columns or any(col_name.startswith(p) for p in prefixes):
                    return True
            stack.extend(n.child_nodes())
        return False

    @staticmethod
    def _has_population_node(node):
        """Whether a DSL AST contains a report-wide population transform."""
        if node is None:
            return False
        from .ranking.population import (
            DenseRank,
            OrdinalRank,
            PopulationMaximum,
            PopulationQuantile,
            ZScore,
        )

        pop_types = (ZScore, PopulationQuantile, PopulationMaximum, DenseRank, OrdinalRank)
        stack = [node]
        while stack:
            n = stack.pop()
            if n is None:
                continue
            if isinstance(n, pop_types):
                return True
            stack.extend(n.child_nodes())
        return False

    def _ensure_deferred_self_columns(self, df):
        """Preserve self_nearest_* schema columns when filtering leaves 0 rows."""
        if self.self_proteome is not None and "self_nearest_peptide" not in df.columns:
            empty_nearest = self.self_proteome.nearest([])
            df = df.copy()
            for col in empty_nearest.columns:
                if col != "peptide" and col not in df.columns:
                    df[col] = pd.Series([], index=df.index, dtype=empty_nearest[col].dtype)
        if self.predict_self_nearest:
            missing = [
                col for col in (
                    "self_nearest_value",
                    "self_nearest_score",
                    "self_nearest_percentile_rank",
                )
                if col not in df.columns
            ]
            if missing:
                df = df.copy()
                for col in missing:
                    df[col] = pd.Series([], index=df.index, dtype=float)
        return df

    def _apply_filter(self, df, *, group_keys=None, fragments=None, defer_wt=False):
        """Apply filter and sort, deferring self-nearest / WT work past filter_by when unreferenced (#982)."""
        if df.empty:
            if defer_wt:
                df = self._maybe_predict_wt_peptides(df, fragments=fragments, ensure_empty_schema=True)
            return self._ensure_deferred_self_columns(df)

        filter_needs_self_attach = self._node_references(
            self.filter_by,
            scopes=("self_nearest_",),
            prefixes=("self_nearest_",),
        )
        filter_needs_self_predict = self._node_references(
            self.filter_by,
            scopes=("self_nearest_",),
            columns=(
                "self_nearest_value",
                "self_nearest_score",
                "self_nearest_percentile_rank",
            ),
        )

        if filter_needs_self_attach:
            df = self._maybe_attach_self_nearest(df)
        if filter_needs_self_predict:
            df = self._maybe_predict_self_nearest(df)

        # Forward the allele-mode metadata this predictor already owns:
        # without it, DSL nodes that dispatch on ``mhc_dependence``
        # (``peptide_view``, ``best_*``) fall back to guessing from the
        # rows on exactly the path ``filter_by`` / ``sort_by`` drive.
        kind_support = self.kind_support
        # Likewise ``default_methods``: a predictor running two models
        # that produce the same kind makes every unqualified reference
        # in ``sort_by`` ambiguous, and without this there is no way to
        # resolve it through the predictor.
        default_methods = self.default_methods
        if self.filter_by is not None:
            df = apply_filter(
                df, self.filter_by, kind_support=kind_support,
                default_methods=default_methods, group_keys=group_keys,
            )

        if defer_wt:
            df = self._maybe_predict_wt_peptides(df, fragments=fragments, ensure_empty_schema=True)
        if not filter_needs_self_attach:
            df = (
                self._maybe_attach_self_nearest(df)
                if not df.empty
                else self._ensure_deferred_self_columns(df)
            )
        if not filter_needs_self_predict:
            df = (
                self._maybe_predict_self_nearest(df)
                if not df.empty
                else self._ensure_deferred_self_columns(df)
            )

        if self.sort_by and not df.empty:
            df = apply_sort(
                df, self.sort_by, sort_direction=self.sort_direction,
                kind_support=kind_support, default_methods=default_methods, group_keys=group_keys,
            )
        return df

    def _maybe_attach_self_nearest(self, df):
        """Join ``self_nearest_*`` columns onto ``df`` keyed on peptide.

        No-op when ``self.self_proteome`` is ``None``; otherwise runs a
        single ``nearest()`` call over the unique peptides in ``df`` and
        merges the result back.  Runs before filter/sort so users can
        reference the new columns in ``filter_by`` / ``sort_by``.
        """
        if self.self_proteome is None:
            return df
        unique = df["peptide"].drop_duplicates().tolist()
        nearest = self.self_proteome.nearest(unique)
        return df.merge(nearest, on="peptide", how="left")

    def _mhc_scope_series(self, frame: pd.DataFrame) -> pd.Series:
        """Compute declared MHC scope per row, matching haplotype models by genotype."""
        if frame.empty:
            return pd.Series(dtype=object, index=frame.index)
        support = self.kind_support
        model_keys = (
            frame[_MODEL_KEY_COLUMN].tolist()
            if _MODEL_KEY_COLUMN in frame.columns
            else [None] * len(frame)
        )
        kinds = frame["kind"].tolist() if "kind" in frame.columns else [None] * len(frame)
        alleles = frame["allele"].tolist() if "allele" in frame.columns else [None] * len(frame)
        allele_sets = (
            frame[ALLELE_SET_COLUMN].tolist()
            if ALLELE_SET_COLUMN in frame.columns
            else [None] * len(frame)
        )
        deps_col = (
            frame["prediction_mhc_dependence"].tolist()
            if "prediction_mhc_dependence" in frame.columns
            else [None] * len(frame)
        )
        scopes = []
        scope_cache: dict[tuple[Any, ...], Any] = {}
        for model_key, kind, allele, allele_set, row_dep in zip(
            model_keys, kinds, alleles, allele_sets, deps_col, strict=True
        ):
            cache_key = (
                model_key,
                kind,
                None if pd.isna(allele) else allele,
                None if pd.isna(allele_set) else allele_set,
                None if pd.isna(row_dep) else row_dep,
            )
            if cache_key in scope_cache:
                scopes.append(scope_cache[cache_key])
                continue
            # Prefer row-level prediction_mhc_dependence so mixed-dependence
            # Panels (e.g., haplotype + single_allele for pMHC_presentation)
            # keep each leaf step's true scope (#980).
            if is_stated(row_dep):
                dependence = str(row_dep)
            else:
                declared = support.get(model_key, {}).get(kind, {})
                dependence = declared.get("mhc_dependence")
                if not dependence:
                    dependence = row_mhc_dependence(
                        kind,
                        allele=allele,
                        allele_set=allele_set,
                    )
            resolved = prediction_mhc_scope(
                allele, dependence=dependence, allele_set=allele_set
            )
            scope_cache[cache_key] = resolved
            scopes.append(resolved)
        return pd.Series(scopes, index=frame.index, dtype=object)

    def _maybe_predict_self_nearest(self, df):
        """Score each ``self_nearest_peptide`` at the row's own allele.

        The similarity columns identify one reference peptide; this adds
        a model prediction at the same allele. Neither comparison proves
        tissue presentation, TCR recognition or absence of biological risk.
        Use SelfProteome.binding_evidence for all bounded candidates and origins
        under an explicit measurement selection and coverage contract.

        Runs a second prediction pass, as ``predict_wt`` does, and joins
        each result back to the mutant row it belongs to by allele,
        kind, and predictor identity.

        The self peptide is scored **without flanking context**: it
        comes from the reference proteome, and ``nearest()`` reports its
        gene, transcript and offset but not the residues either side.
        Kinds that read flanks — antigen processing, and presentation
        when its model uses them — are therefore scored on the peptide
        alone. Affinity and stability are unaffected.
        """
        self_columns = (
            "self_nearest_value", "self_nearest_score",
            "self_nearest_percentile_rank",
        )

        def _ensure(out):
            out = out.copy()
            for column in self_columns:
                if column not in out.columns:
                    out[column] = np.nan
            return out

        if not self.predict_self_nearest or df.empty:
            return df
        if "self_nearest_peptide" not in df.columns:
            return _ensure(df)

        predicted = []
        for model, model_key in zip(self.models, self._model_keys):
            candidates = df
            if _MODEL_KEY_COLUMN in df.columns:
                candidates = df[df[_MODEL_KEY_COLUMN].eq(model_key)]
            peptides = sorted({
                str(peptide)
                for peptide in candidates["self_nearest_peptide"].dropna()
                if model_accepts_peptide_length(model, len(str(peptide)))
            })
            if not peptides:
                continue
            raw = self._predict_raw_peptides_for_model(
                model, {peptide: peptide for peptide in peptides}, model_key=model_key, stage="self_nearest")
            if raw.empty:
                continue
            predicted.append(raw)

        if not predicted:
            return _ensure(df)

        self_predictions = pd.concat(predicted, ignore_index=True)
        scope_column = "_topiary_self_mhc_scope"
        df = df.copy()
        df[scope_column] = self._mhc_scope_series(df)
        self_predictions[scope_column] = self._mhc_scope_series(self_predictions)
        self_predictions = self_predictions[self_predictions[scope_column].notna()]
        join_keys = [_MODEL_KEY_COLUMN, scope_column, "kind", "prediction_method_name",
                     "predictor_version"]
        available = [k for k in join_keys if k in self_predictions.columns
                     and k in df.columns]
        joined = self_predictions[
            ["peptide", *available, "value", "score", "percentile_rank"]
        ].rename(columns={
            "peptide": "self_nearest_peptide",
            "value": "self_nearest_value",
            "score": "self_nearest_score",
            "percentile_rank": "self_nearest_percentile_rank",
        }).drop_duplicates(subset=["self_nearest_peptide", *available])

        merged = df.merge(
            joined, on=["self_nearest_peptide", *available], how="left",
        ).drop(columns=[scope_column], errors="ignore")
        return _ensure(merged)

    def _maybe_predict_wt_peptides(self, df, fragments=None, *, ensure_empty_schema=False):
        """Score populated ``wt_peptide`` values and attach ``wt_*``
        columns.

        ``wt_peptide`` itself is derived while building fragment rows.
        This helper performs the optional second prediction pass and
        joins each WT prediction back to the matching mutant row by
        declared MHC scope, peptide length, prediction kind and predictor
        identity. A haplotype's deconvolved presenter is not its scope.
        When a WT peptide and its model-relevant flanking context match the
        mutant sequence identically, primary scores are reused directly (#982).
        """
        if not self.predict_wt or "wt_peptide" not in df.columns:
            return df

        wt_columns = (
            "wt_value", "wt_score", "wt_affinity", "wt_percentile_rank",
            "wt_prediction_method_name", "wt_predictor_version",
        )

        def _ensure_wt_columns(out):
            out = out.copy()
            for col in wt_columns:
                if col not in out.columns:
                    out[col] = np.nan
            return out

        if df.empty:
            return _ensure_wt_columns(df) if ensure_empty_schema else df

        if (
            fragments is None
            or _WT_OFFSET_COLUMN not in df.columns
            or "fragment_id" not in df.columns
        ):
            return _ensure_wt_columns(df)

        predicted_fragment_ids = set(df["fragment_id"])
        fragment_by_id = {
            f.fragment_id: f
            for f in fragments
            if (
                f.fragment_id in predicted_fragment_ids
                and f.effective_baseline is not None
                and len(f.effective_baseline) == len(f.sequence)
            )
        }
        baseline_by_fragment_id = {
            fid: frag.effective_baseline for fid, frag in fragment_by_id.items()
        }

        baseline_by_fragment_id = filter_protein_sequences(
            baseline_by_fragment_id, allow_x=self.protein_x_policy != "skip")

        valid = (
            df["wt_peptide"].notna()
            & df["wt_peptide_length"].notna()
            & df["fragment_id"].notna()
            & df[_WT_OFFSET_COLUMN].notna()
            & df["fragment_id"].isin(baseline_by_fragment_id)
        )
        if not valid.any():
            return _ensure_wt_columns(df)

        from mhctools import Panel
        from .cached import CachedPredictor

        model_by_key = dict(zip(self._model_keys, self.models))
        flank_limits_by_key: dict[Any, tuple[int, int] | None] = {}
        for mkey, model in model_by_key.items():
            try:
                flank_limits_by_key[mkey] = protein_scan_flank_lengths(model)
            except (TypeError, ValueError):
                flank_limits_by_key[mkey] = None

        # Identify rows whose WT peptide AND model-relevant flanking context are
        # identical to the scored mutant occurrence so primary scores can be
        # reused without running redundant WT inference (#982).
        mut_upper_by_fid = {
            fid: str(fragment_by_id[fid].sequence).upper()
            for fid in baseline_by_fragment_id
        }
        base_upper_by_fid = {
            fid: str(seq).upper() for fid, seq in baseline_by_fragment_id.items()
        }

        valid_idx = np.flatnonzero(valid.to_numpy(dtype=bool))
        reuse_positions: list[int] = []
        has_mkey_col = _MODEL_KEY_COLUMN in df.columns
        fids_v = df["fragment_id"].iloc[valid_idx].tolist()
        peps_v = df["peptide"].iloc[valid_idx].tolist()
        wt_peps_v = df["wt_peptide"].iloc[valid_idx].tolist()
        offs_v = df[_WT_OFFSET_COLUMN].iloc[valid_idx].tolist()
        lens_v = df["wt_peptide_length"].iloc[valid_idx].tolist()
        mkeys_v = (
            df[_MODEL_KEY_COLUMN].iloc[valid_idx].tolist()
            if has_mkey_col
            else [self._model_keys[0] if self._model_keys else None] * len(valid_idx)
        )
        for pos, fid, pep, wt_pep, off, ln, mkey in zip(
            valid_idx.tolist(), fids_v, peps_v, wt_peps_v, offs_v, lens_v, mkeys_v
        ):
            if str(pep).upper() != str(wt_pep).upper():
                continue
            limits = flank_limits_by_key.get(mkey)
            if limits == (0, 0):
                reuse_positions.append(pos)
                continue
            mut_seq = mut_upper_by_fid[fid]
            base_seq = base_upper_by_fid[fid]
            if limits is not None:
                n_lim, c_lim = limits
                off_i = int(off)
                end_i = off_i + int(ln)
                lo = max(0, off_i - n_lim)
                hi = min(len(mut_seq), end_i + c_lim)
                if mut_seq[lo:hi] == base_seq[lo:hi]:
                    reuse_positions.append(pos)
            elif mut_seq == base_seq:
                reuse_positions.append(pos)

        reuse_mask = np.zeros(len(df), dtype=bool)
        if reuse_positions:
            reuse_mask[reuse_positions] = True
        need_infer_mask = valid.to_numpy(dtype=bool) & ~reuse_mask

        wt_raw_dfs = []
        if need_infer_mask.any():
            candidate_cols = [
                "fragment_id", _WT_OFFSET_COLUMN, "wt_peptide",
                "wt_peptide_length",
            ]
            if has_mkey_col:
                candidate_cols.insert(0, _MODEL_KEY_COLUMN)
            wt_candidates = df.iloc[np.flatnonzero(need_infer_mask)][candidate_cols].drop_duplicates()
            for model, model_key in zip(self.models, self._model_keys):
                model_candidates = wt_candidates
                if has_mkey_col:
                    model_candidates = model_candidates[
                        model_candidates[_MODEL_KEY_COLUMN].eq(model_key)
                    ]
                accepted_wt = model_candidates["wt_peptide_length"].map(
                    lambda length: model_accepts_peptide_length(model, int(length))
                )
                eligible_wt = model_candidates.loc[accepted_wt]
                if eligible_wt.empty:
                    continue
                if is_whole_peptide_epitope_model(model):
                    wt_occurrences = (
                        eligible_wt[
                            ["fragment_id", _WT_OFFSET_COLUMN, "wt_peptide", "wt_peptide_length"]
                        ]
                        .drop_duplicates()
                        .rename(
                            columns={
                                "fragment_id": "source_sequence_name",
                                _WT_OFFSET_COLUMN: "peptide_offset",
                                "wt_peptide": "peptide",
                                "wt_peptide_length": "peptide_length",
                            }
                        )
                        .reset_index(drop=True)
                    )
                    if self.protein_x_policy == "windows":
                        wt_occurrences = wt_occurrences[
                            ~wt_occurrences["peptide"]
                            .astype(str)
                            .str.upper()
                            .str.contains("X", regex=False)
                        ].reset_index(drop=True)
                    if wt_occurrences.empty:
                        continue
                    model_raw = self._predict_staged_epitopes_for_model(
                        model, wt_occurrences, model_key=model_key, stage="wildtype"
                    )
                else:
                    fragment_ids = eligible_wt["fragment_id"].drop_duplicates()
                    baseline_sequences = {
                        fid: baseline_by_fragment_id[fid]
                        for fid in fragment_ids
                        if fid in baseline_by_fragment_id
                    }
                    if not baseline_sequences:
                        continue
                    windows = None
                    can_select_windows = (
                        self.only_novel_epitopes
                        or self.padding_around_mutation > self.candidate_padding
                        or flank_limits_by_key.get(model_key) is not None
                        or isinstance(model, (CachedPredictor, Panel))
                    )
                    if can_select_windows:
                        columns = ["fragment_id", _WT_OFFSET_COLUMN, "wt_peptide_length"]
                        windows = [
                            (name, int(offset), int(length))
                            for name, offset, length in eligible_wt[columns].itertuples(index=False, name=None)
                        ]
                    model_raw = self._predict_raw_for_model(
                        model, baseline_sequences, model_key=model_key, stage="wildtype", windows=windows
                    )
                if not model_raw.empty:
                    wt_raw_dfs.append(model_raw)

        # predict_wt=True means computed WT predictions are authoritative
        # for the columns this helper writes.
        out = df.drop(
            columns=[col for col in wt_columns if col in df.columns],
            errors="ignore",
        )
        if wt_raw_dfs:
            wt_raw = pd.concat(wt_raw_dfs, ignore_index=True)

            wt_join = wt_raw.rename(
                columns={
                    "source_sequence_name": "fragment_id",
                    "peptide": "wt_peptide",
                    "peptide_offset": _WT_OFFSET_COLUMN,
                    "peptide_length": "wt_peptide_length",
                }
            ).copy()
            wt_join = self._filter_wt_rows_to_baseline_context(
                wt_join, baseline_by_fragment_id
            )
            wt_join["wt_prediction_method_name"] = wt_join.get(
                "prediction_method_name"
            )
            wt_join["wt_predictor_version"] = wt_join.get("predictor_version")

            scope_column = "_topiary_wt_mhc_scope"
            out = out.copy()
            out[scope_column] = self._mhc_scope_series(out)
            wt_join[scope_column] = self._mhc_scope_series(wt_join)
            wt_join = wt_join[wt_join[scope_column].notna()]

            join_cols = [
                _MODEL_KEY_COLUMN, "fragment_id", _WT_OFFSET_COLUMN,
                "wt_peptide", scope_column, "wt_peptide_length", "kind",
                "prediction_method_name", "predictor_version",
            ]
            join_cols = [
                col for col in join_cols if col in out.columns and col in wt_join.columns
            ]

            rename = {}
            for col in wt_join.columns:
                if col in join_cols or col.startswith("wt_"):
                    continue
                rename[col] = f"wt_{col}"
            wt_join = wt_join.rename(columns=rename)
            payload_cols = [col for col in wt_columns if col in wt_join.columns]
            wt_payload = wt_join[join_cols + payload_cols].drop_duplicates()
            duplicates = wt_payload.duplicated(subset=join_cols, keep=False)
            if duplicates.any():
                examples = (
                    wt_payload.loc[duplicates, join_cols]
                    .drop_duplicates()
                    .head()
                    .to_dict("records")
                )
                raise ValueError(
                    "WT predictions are not unique for the configured-model "
                    f"join key; examples: {examples}"
                )
            out = out.merge(
                wt_payload,
                on=join_cols,
                how="left",
                validate="many_to_one",
            ).drop(columns=[scope_column])

        out = _ensure_wt_columns(out)
        if reuse_positions:
            # Copy primary scores directly onto identical-context WT rows (#982).
            src_to_wt = (
                ("value", "wt_value"),
                ("score", "wt_score"),
                ("affinity", "wt_affinity"),
                ("percentile_rank", "wt_percentile_rank"),
                ("prediction_method_name", "wt_prediction_method_name"),
                ("predictor_version", "wt_predictor_version"),
            )
            reuse_idx = out.index[reuse_mask]
            for src_col, dst_col in src_to_wt:
                if src_col not in out.columns:
                    continue
                if out[dst_col].dtype != out[src_col].dtype and (
                    pd.api.types.is_string_dtype(out[src_col].dtype)
                    or out[src_col].dtype == object
                ):
                    out[dst_col] = out[dst_col].astype(object)
                out.loc[reuse_idx, dst_col] = out.loc[reuse_idx, src_col].to_numpy()
        return out

    def _filter_wt_rows_to_baseline_context(self, wt_join, baseline_by_fragment_id):
        """Keep cached/context rows compatible with the WT baseline flank."""
        if wt_join.empty or not {"n_flank", "c_flank"}.intersection(wt_join.columns):
            return wt_join

        base_upper_map = {
            fid: str(seq).upper() for fid, seq in baseline_by_fragment_id.items()
        }
        n = len(wt_join)
        fids = wt_join["fragment_id"].tolist() if "fragment_id" in wt_join.columns else [None] * n
        starts = wt_join[_WT_OFFSET_COLUMN].tolist()
        lengths = wt_join["wt_peptide_length"].tolist()
        has_n = "n_flank" in wt_join.columns
        has_c = "c_flank" in wt_join.columns
        n_flanks = wt_join["n_flank"].tolist() if has_n else [None] * n
        c_flanks = wt_join["c_flank"].tolist() if has_c else [None] * n
        supplied_col = (
            wt_join["prediction_flanks_supplied"].tolist()
            if "prediction_flanks_supplied" in wt_join.columns
            else [False] * n
        )
        n_lim_col = (
            wt_join["prediction_n_flank_limit"].tolist()
            if "prediction_n_flank_limit" in wt_join.columns
            else [None] * n
        )
        c_lim_col = (
            wt_join["prediction_c_flank_limit"].tolist()
            if "prediction_c_flank_limit" in wt_join.columns
            else [None] * n
        )

        keep = np.zeros(n, dtype=bool)
        for i in range(n):
            baseline_upper = base_upper_map.get(fids[i])
            if baseline_upper is None:
                continue
            try:
                start = int(starts[i])
                length = int(lengths[i])
            except (TypeError, ValueError):
                continue
            end = start + length
            raw_supplied = supplied_col[i]
            flanks_supplied = (
                bool(raw_supplied)
                if isinstance(raw_supplied, (bool, np.bool_))
                else False
            )
            if has_n:
                nf_val = n_flanks[i]
                if nf_val is not None and not (pd.api.types.is_scalar(nf_val) and pd.isna(nf_val)):
                    n_flank = str(nf_val).upper()
                    if n_flank:
                        if not baseline_upper[:start].endswith(n_flank):
                            continue
                    elif flanks_supplied and start > 0:
                        n_lim = n_lim_col[i]
                        if n_lim is None or pd.isna(n_lim) or int(n_lim) > 0:
                            continue
            if has_c:
                cf_val = c_flanks[i]
                if cf_val is not None and not (pd.api.types.is_scalar(cf_val) and pd.isna(cf_val)):
                    c_flank = str(cf_val).upper()
                    if c_flank:
                        if not baseline_upper[end:].startswith(c_flank):
                            continue
                    elif flanks_supplied and end < len(baseline_upper):
                        c_lim = c_lim_col[i]
                        if c_lim is None or pd.isna(c_lim) or int(c_lim) > 0:
                            continue
            keep[i] = True
        return wt_join.iloc[np.flatnonzero(keep)]

    def _finalize_rows(self, df, fragments=None):
        """Apply filter / sort, drop rows without known target overlap when
        ``only_novel_epitopes`` is set, and reset the index.  Shared
        tail for every ProteinFragment-producing entry point."""
        if df.empty:
            return self._attach_result_attrs(df)
        has_pop = self._has_population_node(self.filter_by) or any(
            self._has_population_node(node) for node in (self.sort_by or ())
        )
        if self.only_novel_epitopes and not has_pop:
            df = df[df["overlaps_target"].eq(True)]
        filter_needs_wt = self._node_references(
            self.filter_by,
            scopes=("wt_",),
            columns=(
                "wt_value",
                "wt_score",
                "wt_affinity",
                "wt_percentile_rank",
                "wt_prediction_method_name",
                "wt_predictor_version",
            ),
        )
        if filter_needs_wt or self.filter_by is None:
            df = self._maybe_predict_wt_peptides(df, fragments=fragments, ensure_empty_schema=True)
            df = self._apply_filter(df)
        else:
            df = self._apply_filter(df, fragments=fragments, defer_wt=True)
        if self.only_novel_epitopes and has_pop:
            df = df[df["overlaps_target"].eq(True)]
        df = self._strip_internal_columns(df)
        return self._attach_result_attrs(df.reset_index(drop=True))

    def predict_from_fragments(self, fragments, expression_data=None):
        """Predict MHC binding for peptides derived from a collection of
        :class:`ProteinFragment`.

        Each fragment's ``sequence`` is scanned with the configured
        models' sliding windows.  Fragment-level metadata
        (``source_type``, ``variant``, ``effect``, ``effect_type``,
        ``gene``, ``gene_id``, ``transcript_id``,
        ``gene_expression``, ``transcript_expression``, and every
        annotation key) is propagated onto each prediction row.
        ``fragment_id`` is threaded through so downstream code
        (vaxrank, vaccine-window selection) can group peptides back to
        their source fragment.

        Additional computed columns on the output:
        - ``overlaps_target`` (bool / NaN) — whether the peptide
          overlaps any interval in ``fragment.target_intervals``.
          NaN when ``target_intervals is None``.
        - ``contains_mutant_residues`` (bool / NaN) — backwards-compat
          alias: True iff the fragment's ``source_type`` starts with
          ``variant`` and the peptide overlaps a target interval.
        - ``wt_peptide`` / ``wt_peptide_length`` — derived by slicing
          ``fragment.effective_baseline`` at the mutant peptide's
          offset (germline precedence, falls back to reference).
          Only populated when the baseline is the same length as the
          mutant sequence (substitution-compatible); indels and
          frameshifts yield ``None`` until coordinate remapping lands.
          ``None`` / NaN when no baseline is present.

        WT model predictions (``wt_value``, ``wt_score``, etc.) are
        populated when ``TopiaryPredictor(predict_wt=True)``.  Rows
        without a length-compatible WT peptide keep NaN WT prediction
        values.

        Repeated fragment IDs must describe identical records; conflicting
        sequence, evidence or metadata raises before prediction. See
        :func:`unique_fragments`. Distinct observations need distinct IDs,
        even when their amino-acid sequences match:
        :func:`fragments_for_sample` gives them one, and a fragment's
        ``annotations["sample_name"]`` fills the ``sample_name`` column.
        """
        fragments = unique_fragments(fragments)
        df = self._build_fragment_rows(fragments)
        if expression_data and not df.empty:
            df = _attach_expression_data(df, expression_data)
        return self._finalize_rows(df, fragments=fragments)

    def fragment_windows(self, fragments):
        """Select eligible peptide positions in the original fragment coordinates.

        Parameters
        ----------
        fragments : iterable of ProteinFragment
            Validated records. Repeated samples of one candidate share a scan.

        Returns
        -------
        list of tuple
            Unique (fragment ID, offset, length) triples in scan order. Empty
            input or no eligible positions gives an empty list. Reference
            translation and RNA assembly can retain extra residues solely for model context.
            Novel-only scans require a known target overlap.
        """
        windows = []
        for name, fragment in {f.fragment_id: f for f in fragments}.items():
            start, end = 0, len(fragment.sequence)
            if self.padding_around_mutation > self.candidate_padding:
                ann = fragment.annotations
                if _SUBSEQ_OFFSET_KEY in ann:
                    origin = ann[_SUBSEQ_OFFSET_KEY]
                    start = max(0, ann[_MUTATION_START_KEY] - origin - self.candidate_padding)
                    end = min(end, ann[_MUTATION_END_KEY] - origin + self.candidate_padding)
                elif fragment.source_type == "variant:rna_assembled" and fragment.target_intervals:
                    # Isovar reports the observed span in assembly coordinates.
                    start = max(0, min(a for a, _ in fragment.target_intervals) - self.candidate_padding)
                    end = min(end, max(b for _, b in fragment.target_intervals) + self.candidate_padding)
            for length in self.epitope_lengths:
                for offset in range(start, end - length + 1):
                    if not self.only_novel_epitopes or fragment.peptide_overlaps_target(offset, length):
                        windows.append((name, offset, length))
        return windows

    def _build_fragment_rows(self, fragments):
        """Run models on *fragments* and overlay all fragment-derived
        columns before applying user filters or sorting.

        *fragments* must already be validated by :func:`unique_fragments`,
        so each ``fragment_id`` names one candidate sequence; every public
        entry point ensures it. Each candidate is scanned once and its rows
        are copied once per record (per sample observing it).
        Callers that need backward-compat post-processing (e.g. the
        legacy variant path rebasing ``peptide_offset`` to absolute
        protein coords) can intercept here and filter afterwards.
        """
        if not fragments:
            return pd.DataFrame()

        # Viral fragments record pathogen species in annotations["species"], not host species.
        host_species = [
            f.annotations["species"]
            for f in fragments
            if f.annotations.get("species")
            and not str(f.source_type or "").startswith("viral")
        ]
        if host_species:
            self._check_predictor_species(species=host_species)

        name_to_seq = {f.fragment_id: f.sequence for f in fragments}
        windows = None
        if self.epitope_lengths and (
            self.only_novel_epitopes or (
                self.padding_around_mutation > self.candidate_padding
                and any(_SUBSEQ_OFFSET_KEY in f.annotations or f.source_type == "variant:rna_assembled"
                        for f in fragments)
            )
        ):
            windows = self.fragment_windows(fragments)
        # An empty target selection still has the fragment output schema.
        df = self._predict_raw(name_to_seq, windows=windows)

        df = df.rename(columns={"source_sequence_name": "fragment_id"})
        # Keep source_sequence_name populated for any code path that
        # still looks at it; fragment_id is the canonical group key.
        df["source_sequence_name"] = df["fragment_id"]
        df = df.merge(pd.DataFrame({
            "fragment_id": [f.fragment_id for f in fragments],
            _RECORD_COLUMN: range(len(fragments)),
        }), on="fragment_id", how="left")
        rec_idx = df[_RECORD_COLUMN].to_numpy(dtype=np.intp, copy=False)
        n_rows = len(df)
        present_idx = np.unique(rec_idx) if n_rows > 0 else np.empty(0, dtype=np.intp)

        def _gather_fragment_values(values_per_fragment, *, only_if_stated=False):
            if n_rows == 0:
                if only_if_stated:
                    return None
                return pd.Series([], index=df.index, dtype=object)
            if only_if_stated:
                present_series = pd.Series([values_per_fragment[i] for i in present_idx])
                if not bool(present_series.notna().any()):
                    return None
            # Build via a small per-fragment Series so list/dict/tuple values
            # never trigger NumPy 2D coercion and scalar dtypes stay native.
            frag_series = pd.Series(values_per_fragment)
            return frag_series.take(rec_idx).set_axis(df.index)

        # Identity and provenance: always written, because downstream
        # code below indexes them and because "which variant is this"
        # has an answer even when it is None.
        for attr in (
            "source_type", "variant", "effect", "effect_type",
            "gene", "gene_id", "transcript_id", "transcript_name",
        ):
            df[attr] = _gather_fragment_values([getattr(f, attr, None) for f in fragments])

        # Expression, for the same reason the read counts below are
        # here: a consumer filtering or weighting on it reads the
        # prediction frame, not the fragment. Written only where some
        # fragment stated one — an all-null gene_expression column says
        # the run measured no expression anywhere, which is not the same
        # as expression never having been supplied, and it is the second
        # that makes `gene_expression > 1` a filter that silently empties
        # the frame instead of raising.
        for attr in ("gene_expression", "transcript_expression"):
            values = _gather_fragment_values(
                [getattr(f, attr, None) for f in fragments],
                only_if_stated=True,
            )
            if values is not None:
                df[attr] = values
            prov_values = _gather_fragment_values(
                [f.provenance_of(attr) for f in fragments],
                only_if_stated=True,
            )
            if prov_values is not None:
                df[f"{attr}_provenance"] = prov_values

        # RNA evidence, in whichever units the source reported. Each
        # column says what it holds; attach_rna_evidence_columns then
        # adds the n_rna_* columns a threshold should be written
        # against, preferring fragments where both exist.
        from .evidence import attach_rna_evidence_columns
        for attr in (
            "n_rna_overlapping_reads", "n_rna_alt_reads", "n_rna_ref_reads",
            "n_rna_other_reads",
            "n_rna_alt_reads_supporting_protein_sequence",
            "n_rna_overlapping_fragments", "n_rna_alt_fragments", "n_rna_ref_fragments",
            "n_rna_other_fragments",
            "n_rna_alt_fragments_supporting_protein_sequence",
        ):
            values = _gather_fragment_values(
                [getattr(f, attr, None) for f in fragments],
                only_if_stated=True,
            )
            if values is not None:
                df[attr] = values
        df = attach_rna_evidence_columns(df)

        if n_rows == 0:
            df["overlaps_target"] = pd.Series([], index=df.index, dtype=object)
            df["contains_mutant_residues"] = pd.Series([], index=df.index, dtype=object)
            df["wt_peptide"] = pd.Series([], index=df.index, dtype=object)
            df["wt_peptide_length"] = pd.array([], dtype="Int64")
            df[_WT_OFFSET_COLUMN] = pd.Series([], index=df.index, dtype=object)
        else:
            offsets = df["peptide_offset"].to_numpy(dtype=np.int64, copy=False)
            lengths = df["peptide_length"].to_numpy(dtype=np.int64, copy=False)
            ends_minus_1 = offsets + lengths - 1

            frag_intervals = [f.target_intervals for f in fragments]
            max_intervals = max((len(ivs) for ivs in frag_intervals if ivs is not None), default=0)
            if all(ivs is None for ivs in frag_intervals):
                df["overlaps_target"] = pd.Series([None] * n_rows, index=df.index, dtype=object)
            elif max_intervals <= 1:
                has_target = np.array([ivs is not None for ivs in frag_intervals], dtype=bool)
                has_nonempty = np.array([bool(ivs) for ivs in frag_intervals], dtype=bool)
                iv_start = np.array(
                    [ivs[0][0] if ivs else 0 for ivs in frag_intervals], dtype=np.int64,
                )
                iv_end = np.array(
                    [ivs[0][1] if ivs else 0 for ivs in frag_intervals], dtype=np.int64,
                )
                row_has_target = has_target[rec_idx]
                row_hits = (
                    has_nonempty[rec_idx]
                    & (offsets < iv_end[rec_idx])
                    & (ends_minus_1 >= iv_start[rec_idx])
                )
                if bool(row_has_target.all()):
                    df["overlaps_target"] = row_hits
                else:
                    overlaps_obj = row_hits.astype(object)
                    overlaps_obj[~row_has_target] = None
                    df["overlaps_target"] = overlaps_obj
            else:
                overlaps_list = [
                    None
                    if (ivs := frag_intervals[i]) is None
                    else any(off < end and end_m1 >= start for start, end in ivs)
                    for i, off, end_m1 in zip(
                        rec_idx.tolist(), offsets.tolist(), ends_minus_1.tolist()
                    )
                ]
                df["overlaps_target"] = pd.Series(overlaps_list, index=df.index)

            # contains_mutant_residues is a narrowed view of overlaps_target:
            # True/False only for variant-derived fragments, None otherwise.
            frag_is_variant = np.array(
                [str(f.source_type or "").startswith("variant") for f in fragments],
                dtype=bool,
            )
            df["contains_mutant_residues"] = df["overlaps_target"].where(
                frag_is_variant[rec_idx], other=None,
            )

            # A direct WT counterpart requires 1:1 mutant/baseline coordinates.
            # Length-changing edits deliberately have no WT; nearest-self
            # comparison is represented separately.
            frag_baselines = [
                f.effective_baseline
                if f.effective_baseline is not None and len(f.effective_baseline) == len(f.sequence)
                else None
                for f in fragments
            ]
            if all(b is None for b in frag_baselines):
                df["wt_peptide"] = pd.Series([None] * n_rows, index=df.index, dtype=object)
                df["wt_peptide_length"] = pd.array([None] * n_rows, dtype="Int64")
            else:
                frag_base_lens = [len(b) if b is not None else -1 for b in frag_baselines]
                wt_peptides: list[str | None] = []
                wt_lengths: list[int | None] = []
                append_pep = wt_peptides.append
                append_len = wt_lengths.append
                for i, off, ln in zip(rec_idx.tolist(), offsets.tolist(), lengths.tolist()):
                    base = frag_baselines[i]
                    if base is not None and off + ln <= frag_base_lens[i]:
                        pep = base[off : off + ln]
                        append_pep(pep)
                        append_len(len(pep))
                    else:
                        append_pep(None)
                        append_len(None)
                df["wt_peptide"] = pd.Series(wt_peptides, index=df.index)
                # Int64, not float64: a frameshift row has no WT peptide, and one
                # missing value used to turn every length into 9.0 (#326).
                df["wt_peptide_length"] = pd.array(wt_lengths, dtype="Int64")
            df[_WT_OFFSET_COLUMN] = df["peptide_offset"].where(
                df["wt_peptide"].notna(), other=None,
            )

        # The fragment says which observation a row is; a model's own
        # sample_name (a cache built from another run's output has one)
        # must never label it. Unlabelled stays mhctools' blank.
        df["sample_name"] = _gather_fragment_values([f.sample_name or "" for f in fragments])

        all_annotation_keys = set()
        for f in fragments:
            all_annotation_keys.update(f.annotations.keys())
        # Keys order by their text, so a non-string key cannot break sorting.
        for key in sorted(all_annotation_keys, key=str):
            # Underscore-prefixed keys are reserved for internal plumbing
            # (e.g. the variant path stashes subsequence/mutation offsets
            # here before rebasing); never surface them as output columns.
            if str(key).startswith("_"):
                continue
            if key in df.columns:
                continue
            df[key] = _gather_fragment_values([f.annotations.get(key) for f in fragments])

        df = df.drop(columns=[_RECORD_COLUMN])
        return self._strip_internal_columns(df) if df.empty else df

    def predict_from_sequences(self, sequences):
        """
        Predict MHC ligands for sub-sequences of each input sequence.

        Parameters
        ----------
        sequences : list of str
        """
        sequence_dict = {seq: seq for seq in sequences}
        df = self.predict_from_named_sequences(sequence_dict)
        return df.rename(columns={"source_sequence_name": "source_sequence"})

    def predict_from_mutation_effects(
        self, effects, expression_data=None, *, all_isoforms: bool = False, variant_report=None,
    ):
        """Given a Varcode.EffectCollection of predicted protein effects,
        return predicted epitopes around each mutation.

        Parameters
        ----------
        effects : Varcode.EffectCollection

        expression_data : dict, optional
            From expression_data_from_args(). Keys: 'gene', 'transcript',
            'variant', each mapping to list of (name, id_col, DataFrame).

        all_isoforms : bool, default False
            When True, score every distinct coding isoform protein window
            for each variant (deduplicated by mutant window) instead of
            selecting a single top transcript per variant.

        Returns
        -------
        pandas.DataFrame
        """
        effective_transcript_expr = (
            _transcript_expression_dict_from_data(expression_data)
            if expression_data
            else None
        )

        effect_species = [
            genome.species
            for effect in effects
            for genome in (
                getattr(getattr(effect, "variant", None), "genome", None),
                getattr(getattr(effect, "transcript", None), "genome", None),
            )
            if genome is not None and getattr(genome, "species", None) is not None
        ]
        if effect_species:
            self._check_predictor_species(species=effect_species)

        from .io_isovar import fragments_from_effects

        fragments = fragments_from_effects(
            effects,
            self.padding_around_mutation,
            transcript_expression=effective_transcript_expr,
            all_isoforms=all_isoforms,
            variant_report=variant_report,
        )

        if not fragments:
            logging.warning("No candidates for MHC binding prediction")
            return pd.DataFrame()

        # Build raw rows first so the legacy post-processing (peptide_offset
        # rebase + mutation_start/end_in_peptide + expression join) can
        # run before user filter / sort / only_novel_epitopes evaluate.
        fragments = unique_fragments(fragments)
        df = self._build_fragment_rows(fragments)
        logging.info(
            "MHC predictor returned %d peptide binding predictions" % (len(df))
        )
        if df.empty:
            return df

        df = _add_legacy_mutation_columns(df, fragments)
        if expression_data:
            df = _attach_expression_data(df, expression_data)
        return self._finalize_rows(df, fragments=fragments)

    def predict_from_variants(
        self,
        variants,
        expression_data=None,
        additional_effects=None,
        *,
        germline=None,
        phase_resolver=None,
        annotate_noncanonical_coding: bool = False,
        cryptic_splice_policy=None,
        all_isoforms: bool = False,
        variant_report=None,
        output_effects_json=None,
    ):
        """
        Predict epitopes from a Variant collection, filtering options, and
        optional gene and transcript expression data.

        Parameters
        ----------
        variants : varcode.VariantCollection

        variant_report : topiary.VariantReport, optional
            Capture DNA effects and fragment IDs for every genomic input
            before peptide scoring and filtering.

        output_effects_json : path, optional
            Archive the complete Varcode effects for the genomic input
            before selection. Excludes separately supplied additional effects.

        expression_data : dict, optional
            From expression_data_from_args(). Keys: 'gene', 'transcript',
            'variant', each mapping to list of (name, id_col, DataFrame).

        additional_effects : varcode.EffectCollection, optional
            Explicit protein changes to predict alongside the genomic
            variants. These effects have no genomic coordinate, then share
            the ordinary effect filtering, model execution, row filtering and
            sorting. Output column ``mutation_input`` identifies their rows as
            ``"protein_change"`` rather than ``"genomic_variant"``.

        germline : varcode.GermlineContext, optional
            Optional patient-germline context forwarded to Varcode so
            somatic effects are computed against the patient's germline
            baseline and carried as ``ProteinFragment.germline_sequence``.

        phase_resolver : object, optional
            Optional Varcode phase resolver (e.g. ``VCFPhaseResolver`` or
            ``MolecularPhaseResolver``). For calls from independent VCFs,
            supply a resolver built from a jointly phased file to establish
            their relative phase. When supplied, cis in-codon SNVs
            are collapsed with ``varcode.combine_cis_snvs`` and joint
            cis-haplotype effects are predicted instead of duplicate
            unphased per-variant fragments.

        annotate_noncanonical_coding : bool, default False
            When True, configure Varcode's ``DNAEffectAnnotator`` with
            ``annotate_noncanonical_coding=True`` so complete-CDS noncanonical
            transcripts (e.g. NMD, IG/TR, polymorphic pseudogene) receive full
            coding consequences.

        cryptic_splice_policy : varcode.CrypticSplicePolicy, optional
            Optional Varcode splice policy (e.g. ``CrypticSplicePolicy(min_splice_delta=0.2)``)
            enabling cryptic splice outcomes (including VCF ``INFO/SpliceAI``
            annotations composed with cis phasing).

        all_isoforms : bool, default False
            When True, score every distinct coding isoform protein window
            for each variant (deduplicated by mutant window) instead of
            selecting a single top transcript per variant.

        Returns
        -------
        pandas.DataFrame
        """
        from .io_isovar import _effects_for

        variant_species = [
            genome.species
            for variant in variants
            for genome in (getattr(variant, "genome", None),)
            if genome is not None and getattr(genome, "species", None) is not None
        ]
        if variant_species:
            self._check_predictor_species(species=variant_species)

        if variant_report is not None:
            variants = variant_report.start(
                variants, phase_resolver=phase_resolver, germline=germline,
                cryptic_splice_policy=cryptic_splice_policy,
                annotate_noncanonical_coding=annotate_noncanonical_coding,
                peptide_lengths=self.epitope_lengths,
            )
        effects = _effects_for(
            variants,
            raise_on_error=self.raise_on_error,
            output_effects_json=output_effects_json,
            germline=germline,
            phase_resolver=phase_resolver,
            annotate_noncanonical_coding=annotate_noncanonical_coding,
            cryptic_splice_policy=cryptic_splice_policy,
        )
        if additional_effects is not None:
            effects = effects.clone_with_new_elements(
                [*effects, *additional_effects]
            )

        return self.predict_from_mutation_effects(
            effects=effects,
            expression_data=expression_data,
            all_isoforms=all_isoforms,
            variant_report=variant_report,
        )


def describe_prediction_models(predictor):
    """Describe the configured models of a :class:`TopiaryPredictor`.

    Parameters
    ----------
    predictor : TopiaryPredictor
        Configured predictor whose model facts should be reported. Models are
        not loaded, called for predictions, or otherwise changed.

    Returns
    -------
    list of dict
        One JSON-compatible record per configured model, in configuration
        order. ``model_key`` remains unique when logical method names repeat.
        Each record reports the configured class, stated method/version,
        alleles, peptide-length domain, flank use and per-kind MHC scope.
        Undeclared optional facts are ``None``; an explicitly empty allele or
        length list remains empty.

    Notes
    -----
    This is an inventory of facts Topiary uses, not reconstructable model
    configuration or observed prediction coverage. Arbitrary constructor
    settings, cache contents, stage enablement, endpoint choice, thresholds
    and selection policy remain explicit consumer configuration. Invalid
    declared lengths or kind metadata raise instead of producing a misleading
    summary.
    """
    if not isinstance(predictor, TopiaryPredictor):
        raise TypeError("predictor must be a TopiaryPredictor")

    return [
        _describe_model_record(model_key, model)
        for model_key, model in zip(predictor._model_keys, predictor.models)
    ]
