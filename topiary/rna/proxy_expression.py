"""Whole-gene patient bulk RNA and OncoRef cancer-type cohort proxy expression.

Provides a unified gene-level lookup interface and fragment attachment helpers
for DNA-only and hybrid target workflows:

- :class:`BulkGeneExpressionLookup` / :func:`load_bulk_gene_expression` —
  wraps :func:`~topiary.rna.load_gene_expression` for patient bulk RNA tables
  (Salmon, Kallisto, piscem, oarfish, RSEM, StringTie GTF, Cufflinks, TSV/CSV),
  tagging attached values as ``"measured"`` (`patient_bulk_rna`).
- :class:`CohortProxyExpressionLookup` / :func:`load_cohort_proxy_expression` —
  loads OncoRef human cancer-type reference cohorts (e.g. TCGA / Treehouse
  median clean TPM for ``SKCM``, ``BRCA``, ``SARC_OS``), tagging attached
  values as ``"approximated"`` (`oncoref_cohort_proxy`).
- :func:`attach_expression_to_fragments` — attaches whole-gene expression and
  structured provenance onto :class:`~topiary.ProteinFragment` records without
  ever fabricating variant-level RNA read or fragment counts.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
import csv
import dataclasses
import math
from pathlib import Path
from typing import Optional

import pandas as pd
from pyensembl import normalize_ensembl_id, normalize_species_name

from ..dependencies import require_dependency
from ..protein_fragment import APPROXIMATED, MEASURED, ProteinFragment
from .gene_expression import GeneExpressionTable, load_gene_expression

HUMAN_TAXON_ID = 9606
PATIENT_BULK_RNA_SOURCE = "patient_bulk_rna"
ONCOREF_COHORT_PROXY_SOURCE = "oncoref_cohort_proxy"

_MISSING_TEXT_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})
_EXPRESSION_ANNOTATION_KEYS = (
    "gene_expression_source",
    "gene_expression_unit",
    "gene_expression_matched_by",
    "gene_expression_cohort",
    "gene_expression_cancer_code",
    "gene_expression_cohort_n_samples",
    "gene_expression_q1_tpm",
    "gene_expression_q3_tpm",
    "gene_expression_data_version",
)


def _optional_float(value) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _optional_int(value) -> Optional[int]:
    parsed = _optional_float(value)
    return int(round(parsed)) if parsed is not None else None


def _clean_text_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    cleaned = str(value).strip()
    if cleaned.lower() in _MISSING_TEXT_TOKENS:
        return ""
    return cleaned


def _normalize_gene_id(gene_id: Optional[str]) -> str:
    """Normalize an Ensembl gene ID while preserving GENCODE ``_PAR_Y`` suffixes."""
    if not gene_id or not isinstance(gene_id, str):
        return ""
    cleaned = _clean_text_cell(gene_id).upper()
    if not cleaned:
        return ""
    if cleaned.startswith("ENS"):
        return normalize_ensembl_id(cleaned, preserve_par_y=True).upper()
    return cleaned


def _normalize_symbol(symbol: Optional[str]) -> str:
    if not symbol or not isinstance(symbol, str):
        return ""
    return _clean_text_cell(symbol).upper()


def validate_human_host_for_cohort_expression(
    *,
    species: Optional[str] = "human",
    host_taxon_id: Optional[int] = None,
    cancer_type: str = "",
) -> None:
    """Reject non-human hosts when human OncoRef cohort proxy expression is requested.

    Parameters
    ----------
    species : str, optional
        Host species name (default ``"human"``).
    host_taxon_id : int, optional
        NCBI taxonomy ID for the host organism (human is ``9606``).
    cancer_type : str, optional
        Requested cancer type label for error messages.

    Raises
    ------
    ValueError
        If ``species`` is not human or ``host_taxon_id`` is not ``9606``.
    """
    label = f"cancer_type={cancer_type!r}" if cancer_type else "OncoRef cohort proxy expression"
    if species is not None:
        normalized = normalize_species_name(species)
        if normalized != "homo_sapiens":
            raise ValueError(
                f"{label} uses human OncoRef cancer cohorts (NCBI taxon {HUMAN_TAXON_ID}), "
                f"which cannot be applied to species={species!r}."
            )
    if host_taxon_id is not None and int(host_taxon_id) != HUMAN_TAXON_ID:
        raise ValueError(
            f"{label} uses human OncoRef cancer cohorts (NCBI taxon {HUMAN_TAXON_ID}), "
            f"which cannot be applied to host taxon {host_taxon_id}."
        )


@dataclasses.dataclass(frozen=True)
class GeneExpressionLookupEntry:
    """Whole-gene expression value and provenance for a single gene lookup.

    Parameters
    ----------
    tpm : float
        Non-negative linear TPM (or nTPM) expression value.
    source : str
        ``"patient_bulk_rna"`` for observed patient bulk RNA-seq or
        ``"oncoref_cohort_proxy"`` for OncoRef cancer-type reference cohorts.
    provenance : str
        :class:`~topiary.ProteinFragment` provenance tag: ``"measured"`` for
        patient bulk RNA or ``"approximated"`` for cohort proxy expression.
    unit : str, optional
        Expression unit or normalization label (e.g. ``"tpm"``, ``"ntpm"``,
        ``"tpm_clean"``).
    cancer_code : str, optional
        Canonical OncoRef cancer code (e.g. ``"SKCM"``) for cohort proxy
        entries; ``None`` for patient bulk RNA.
    q1_tpm : float, optional
        Cohort first-quartile TPM when available.
    q3_tpm : float, optional
        Cohort third-quartile TPM when available.
    n_samples : int, optional
        Number of samples contributing to this estimate (``1`` for patient
        bulk RNA; cohort sample count for OncoRef cohorts).
    source_cohort : str, optional
        Cohort identifier or patient expression filename.
    data_version : str, optional
        Upstream OncoRef data version when available.
    matched_by : str, optional
        Identifier kind that matched (``"ensembl_gene_id"``, ``"gene_id"``, or
        ``"symbol"``).
    """

    tpm: float
    source: str
    provenance: str
    unit: str = "tpm"
    cancer_code: Optional[str] = None
    q1_tpm: Optional[float] = None
    q3_tpm: Optional[float] = None
    n_samples: Optional[int] = None
    source_cohort: str = ""
    data_version: str = ""
    matched_by: str = ""


class CohortProxyExpressionLookup:
    """Whole-gene median TPM lookup for a single OncoRef human cancer cohort.

    Cohort reference expression (e.g. TCGA / Treehouse median clean TPM for
    ``SKCM``) provides a cancer-type prior when patient tumor RNA-seq is
    unavailable. Attached values are always tagged ``"approximated"``
    (``source="oncoref_cohort_proxy"``) and never populate variant RNA read
    counts.

    Parameters
    ----------
    cancer_type : str
        Canonical OncoRef cancer code (e.g. ``"SKCM"``, ``"BRCA"``,
        ``"SARC_OS"``) or common-name alias (e.g. ``"melanoma"``,
        ``"breast"``, ``"osteosarcoma"``).
    species : str, optional
        Host species name (default ``"human"``; non-human raises ``ValueError``).
    host_taxon_id : int, optional
        Host NCBI taxon ID (must be ``9606`` if provided).
    """

    source = ONCOREF_COHORT_PROXY_SOURCE
    provenance = APPROXIMATED

    def __init__(
        self,
        cancer_type: str,
        *,
        species: Optional[str] = "human",
        host_taxon_id: Optional[int] = None,
    ):
        if not isinstance(cancer_type, str) or not cancer_type.strip():
            raise ValueError("cancer_type must be a non-empty OncoRef cancer code or name.")
        self.requested_cancer_type = cancer_type.strip()
        validate_human_host_for_cohort_expression(
            species=species,
            host_taxon_id=host_taxon_id,
            cancer_type=self.requested_cancer_type,
        )

        oncoref = require_dependency(
            "oncoref",
            feature="cancer-type cohort proxy expression",
            required_callables=("resolve_cancer_type", "cancer_reference_expression"),
        )
        self.cancer_code = str(oncoref.resolve_cancer_type(self.requested_cancer_type))
        df = oncoref.cancer_reference_expression(self.cancer_code)
        if df is None or df.empty:
            raise ValueError(
                f"OncoRef has no whole-gene reference expression cohort for cancer type "
                f"{self.cancer_code!r} (requested as {self.requested_cancer_type!r})."
            )

        meta: dict = {}
        if hasattr(oncoref, "cancer_reference_expression_source_metadata"):
            try:
                meta = oncoref.cancer_reference_expression_source_metadata(self.cancer_code) or {}
            except Exception:
                meta = {}

        def _first_non_null(col_name: str) -> str:
            if col_name not in df.columns:
                return ""
            non_null = df[col_name].dropna()
            return str(non_null.iloc[0]) if not non_null.empty else ""

        self.source_cohort = str(meta.get("source_cohort") or _first_non_null("source_cohort"))
        self.source_project = str(meta.get("source_project") or _first_non_null("source_project"))
        self.n_reference_samples = _optional_int(
            meta.get("n_reference_samples")
            if meta.get("n_reference_samples") is not None
            else (_first_non_null("n_samples") or None)
        )
        self.data_version = _first_non_null("data_version")
        self.oncoref_version = str(getattr(oncoref, "__version__", "") or "")
        self.unit = _first_non_null("normalization") or "tpm_clean"
        self.source_label = self._build_source_label()

        self._by_gene_id: dict[str, GeneExpressionLookupEntry] = {}
        self._by_symbol: dict[str, GeneExpressionLookupEntry] = {}
        gene_row_by_key: dict[tuple[str, str], float] = {}

        has_gene_id = "Ensembl_Gene_ID" in df.columns
        has_symbol = "Symbol" in df.columns
        has_q1 = "q1" in df.columns
        has_q3 = "q3" in df.columns
        has_n = "n_samples" in df.columns
        has_norm = "normalization" in df.columns
        has_cohort = "source_cohort" in df.columns
        has_ver = "data_version" in df.columns

        for row in df.itertuples(index=False):
            tpm = _optional_float(getattr(row, "expression", None))
            if tpm is None:
                continue
            tpm = max(0.0, tpm)
            q1 = _optional_float(getattr(row, "q1", None)) if has_q1 else None
            q3 = _optional_float(getattr(row, "q3", None)) if has_q3 else None
            n_samples = (
                _optional_int(getattr(row, "n_samples", None))
                if has_n
                else self.n_reference_samples
            )
            norm = (
                str(getattr(row, "normalization", "") or "tpm_clean")
                if has_norm
                else "tpm_clean"
            )
            cohort = (
                str(getattr(row, "source_cohort", "") or self.source_cohort)
                if has_cohort
                else self.source_cohort
            )
            ver = (
                str(getattr(row, "data_version", "") or self.data_version)
                if has_ver
                else self.data_version
            )

            gene_id = (
                _normalize_gene_id(getattr(row, "Ensembl_Gene_ID", None))
                if has_gene_id
                else ""
            )
            symbol = (
                _normalize_symbol(getattr(row, "Symbol", None))
                if has_symbol
                else ""
            )
            if not gene_id and not symbol:
                continue

            row_key = (gene_id, symbol)
            if row_key not in gene_row_by_key or tpm > gene_row_by_key[row_key]:
                gene_row_by_key[row_key] = tpm

            if gene_id:
                existing = self._by_gene_id.get(gene_id)
                if existing is None or tpm > existing.tpm:
                    self._by_gene_id[gene_id] = GeneExpressionLookupEntry(
                        tpm=tpm,
                        source=ONCOREF_COHORT_PROXY_SOURCE,
                        provenance=APPROXIMATED,
                        unit=norm,
                        cancer_code=self.cancer_code,
                        q1_tpm=q1,
                        q3_tpm=q3,
                        n_samples=n_samples,
                        source_cohort=cohort,
                        data_version=ver,
                        matched_by="ensembl_gene_id",
                    )
            if symbol:
                existing = self._by_symbol.get(symbol)
                if existing is None or tpm > existing.tpm:
                    self._by_symbol[symbol] = GeneExpressionLookupEntry(
                        tpm=tpm,
                        source=ONCOREF_COHORT_PROXY_SOURCE,
                        provenance=APPROXIMATED,
                        unit=norm,
                        cancer_code=self.cancer_code,
                        q1_tpm=q1,
                        q3_tpm=q3,
                        n_samples=n_samples,
                        source_cohort=cohort,
                        data_version=ver,
                        matched_by="symbol",
                    )

        self._gene_rows = [
            (gid, sym, val) for (gid, sym), val in sorted(gene_row_by_key.items())
        ]
        if not self._by_gene_id and not self._by_symbol:
            raise ValueError(
                f"OncoRef cohort {self.cancer_code!r} contained no finite expression values."
            )

    def _build_source_label(self) -> str:
        parts = ["OncoRef"]
        if self.source_project:
            parts.append(self.source_project)
        elif self.source_cohort:
            parts.append(self.source_cohort)
        if self.n_reference_samples:
            parts.append(f"n={self.n_reference_samples}")
        return " · ".join(parts)

    def iter_gene_rows(self) -> list[tuple[str, str, float]]:
        """Return sorted ``(gene_id, gene_symbol, tpm)`` tuples in this cohort."""
        return list(self._gene_rows)

    def lookup(
        self,
        *,
        gene_id: Optional[str] = None,
        gene_name: Optional[str] = None,
    ) -> Optional[GeneExpressionLookupEntry]:
        """Look up whole-gene cohort median TPM by Ensembl gene ID, then symbol."""
        norm_id = _normalize_gene_id(gene_id)
        if norm_id and norm_id in self._by_gene_id:
            return self._by_gene_id[norm_id]
        norm_sym = _normalize_symbol(gene_name)
        if norm_sym and norm_sym in self._by_symbol:
            return self._by_symbol[norm_sym]
        return None

    def to_gene_expression_table(self) -> GeneExpressionTable:
        """Convert this cohort lookup into a canonical :class:`GeneExpressionTable`."""
        df = pd.DataFrame(self._gene_rows, columns=["gene_id", "gene_symbol", "value"])
        df["gene_id"] = df["gene_id"].astype("str")
        df["gene_symbol"] = df["gene_symbol"].astype("str")
        df["value"] = df["value"].astype("float64")
        return GeneExpressionTable(
            df=df,
            unit="tpm",
            source_format=f"oncoref:{self.cancer_code}",
            rolled_up_from_transcripts=False,
            id_column="Ensembl_Gene_ID",
            value_column="expression",
        )


class BulkGeneExpressionLookup:
    """Whole-gene patient bulk-RNA expression lookup backed by :func:`load_gene_expression`.

    Exposes the same ``.lookup(gene_id=..., gene_name=...)`` interface as
    :class:`CohortProxyExpressionLookup`, tagging matched values as
    ``"measured"`` (``source="patient_bulk_rna"``) without fabricating
    variant-level alt RNA read counts.

    Parameters
    ----------
    path : str or Path
        Gene-level or transcript-level expression file (Salmon, Kallisto,
        piscem, oarfish, RSEM, StringTie GTF, Cufflinks, or TSV/CSV, plain or
        compressed with ``.gz`` / ``.bz2`` / ``.xz``).
    id_column : str, optional
        Override identifier column name.
    value_column : str, optional
        Override expression value column name.
    sample : str, optional
        Explicit sample identifier to select from a long-format multi-sample
        table. Tables with multiple distinct samples raise ``ValueError``
        unless ``sample`` is supplied.
    sample_column : str, optional
        Explicit sample identifier column name.
    genome : pyensembl.Genome, optional
        Reference genome for mapping transcript IDs during roll-up.
    require_unit : str, collection of str, or None, optional
        Accepted expression units (default ``("tpm", "ntpm")``).
    require_transcript_rollup : bool, optional
        When ``True``, reject gene-level tables and require transcript roll-up.
    allow_unmapped : bool, optional
        When ``True``, drop unmapped transcripts during roll-up instead of
        raising ``ValueError``.
    """

    source = PATIENT_BULK_RNA_SOURCE
    provenance = MEASURED

    def __init__(
        self,
        path: str | Path,
        *,
        id_column: Optional[str] = None,
        value_column: Optional[str] = None,
        sample: Optional[str] = None,
        sample_column: Optional[str] = None,
        genome=None,
        require_unit: Optional[str | Collection[str]] = ("tpm", "ntpm"),
        require_transcript_rollup: bool = False,
        allow_unmapped: bool = False,
    ):
        table_path = Path(path)
        if not table_path.is_file():
            raise FileNotFoundError(f"Gene expression file not found: {table_path}")

        table = load_gene_expression(
            table_path,
            require_unit=require_unit,
            id_column=id_column,
            value_column=value_column,
            sample=sample,
            sample_column=sample_column,
            genome=genome,
            allow_unmapped=allow_unmapped,
            require_transcript_rollup=require_transcript_rollup,
        )
        self._init_from_table(table, source_name=table_path.name, path=str(table_path))

    @classmethod
    def from_table(
        cls,
        table: GeneExpressionTable,
        *,
        source_name: str = "",
    ) -> BulkGeneExpressionLookup:
        """Build a lookup from an already-loaded :class:`GeneExpressionTable`."""
        if not isinstance(table, GeneExpressionTable):
            raise TypeError(
                f"Expected GeneExpressionTable, got {type(table).__name__}."
            )
        obj = cls.__new__(cls)
        obj._init_from_table(
            table,
            source_name=source_name or table.source_format or "gene_expression_table",
            path="",
        )
        return obj

    def _init_from_table(
        self,
        table: GeneExpressionTable,
        *,
        source_name: str,
        path: str,
    ) -> None:
        if table.df.empty:
            raise ValueError(
                f"Patient bulk-RNA gene expression table {source_name!r} contains no rows."
            )

        self.table = table
        self.path = path
        self.id_column = table.id_column
        self.value_column = table.value_column
        self.source_format = table.source_format
        self.unit = table.unit or "tpm"
        self.normalization = (
            "nTPM"
            if self.unit == "ntpm"
            or self.value_column.strip().lower() in ("ntpm", "n_tpm", "normalized_tpm")
            else self.unit.upper()
            if self.unit in ("tpm", "fpkm", "rpkm", "cpm")
            else self.unit
        )
        self.source_cohort = source_name
        self.n_reference_samples = 1
        self.rolled_up_from_transcripts = table.rolled_up_from_transcripts
        self.unmapped_transcript_count = table.unmapped_transcript_count
        self.unmapped_tpm_mass = table.unmapped_tpm_mass
        self.source_label = (
            f"Patient bulk RNA ({source_name}; transcript->gene TPM)"
            if table.rolled_up_from_transcripts
            else f"Patient bulk RNA ({source_name})"
        )

        self._by_gene_id: dict[str, GeneExpressionLookupEntry] = {}
        self._by_symbol: dict[str, GeneExpressionLookupEntry] = {}
        gene_row_by_key: dict[tuple[str, str], float] = {}

        for row in table.df.itertuples(index=False):
            val = _optional_float(getattr(row, "value", None))
            if val is None or val < 0.0:
                continue
            norm_gid = _normalize_gene_id(_clean_text_cell(getattr(row, "gene_id", "")))
            norm_sym = _normalize_symbol(_clean_text_cell(getattr(row, "gene_symbol", "")))
            if not norm_gid and not norm_sym:
                continue

            row_key = (norm_gid, norm_sym)
            if row_key not in gene_row_by_key or val > gene_row_by_key[row_key]:
                gene_row_by_key[row_key] = val

            if norm_gid:
                existing_id = self._by_gene_id.get(norm_gid)
                if existing_id is None or val > existing_id.tpm:
                    self._by_gene_id[norm_gid] = GeneExpressionLookupEntry(
                        tpm=val,
                        source=PATIENT_BULK_RNA_SOURCE,
                        provenance=MEASURED,
                        unit=self.unit,
                        cancer_code=None,
                        n_samples=1,
                        source_cohort=self.source_cohort,
                        matched_by="gene_id",
                    )
            symbol_key = norm_sym or (
                norm_gid if norm_gid and not norm_gid.startswith("ENS") else ""
            )
            if symbol_key:
                existing_sym = self._by_symbol.get(symbol_key)
                if existing_sym is None or val > existing_sym.tpm:
                    self._by_symbol[symbol_key] = GeneExpressionLookupEntry(
                        tpm=val,
                        source=PATIENT_BULK_RNA_SOURCE,
                        provenance=MEASURED,
                        unit=self.unit,
                        cancer_code=None,
                        n_samples=1,
                        source_cohort=self.source_cohort,
                        matched_by="symbol",
                    )

        self._gene_rows = [
            (gid, sym, val) for (gid, sym), val in sorted(gene_row_by_key.items())
        ]
        if not self._by_gene_id and not self._by_symbol:
            raise ValueError(
                f"Patient bulk-RNA gene expression table {source_name!r} contained no "
                f"finite non-negative expression values."
            )

    def iter_gene_rows(self) -> list[tuple[str, str, float]]:
        """Return sorted ``(gene_id, gene_symbol, value)`` tuples indexed by this lookup."""
        return list(self._gene_rows)

    def lookup(
        self,
        *,
        gene_id: Optional[str] = None,
        gene_name: Optional[str] = None,
    ) -> Optional[GeneExpressionLookupEntry]:
        """Look up patient bulk-RNA whole-gene expression by gene ID, then symbol."""
        norm_id = _normalize_gene_id(gene_id)
        if norm_id and norm_id in self._by_gene_id:
            return self._by_gene_id[norm_id]
        norm_sym = _normalize_symbol(gene_name)
        if norm_sym and norm_sym in self._by_symbol:
            return self._by_symbol[norm_sym]
        return None


def load_cohort_proxy_expression(
    cancer_type: str,
    *,
    species: Optional[str] = "human",
    host_taxon_id: Optional[int] = None,
) -> CohortProxyExpressionLookup:
    """Load OncoRef whole-gene cancer-type cohort surrogate expression.

    Parameters
    ----------
    cancer_type : str
        Canonical OncoRef cancer code (e.g. ``"SKCM"``, ``"BRCA"``, ``"SARC_OS"``)
        or alias (e.g. ``"melanoma"``, ``"osteosarcoma"``).
    species : str, optional
        Host species name (default ``"human"``; non-human raises ``ValueError``).
    host_taxon_id : int, optional
        Host NCBI taxon ID (must be ``9606`` if provided).

    Returns
    -------
    CohortProxyExpressionLookup
        Indexed cohort lookup whose entries carry ``provenance="approximated"``
        and ``source="oncoref_cohort_proxy"``.
    """
    return CohortProxyExpressionLookup(
        cancer_type,
        species=species,
        host_taxon_id=host_taxon_id,
    )


def load_bulk_gene_expression(
    path: str | Path,
    *,
    id_column: Optional[str] = None,
    value_column: Optional[str] = None,
    sample: Optional[str] = None,
    sample_column: Optional[str] = None,
    genome=None,
    require_unit: Optional[str | Collection[str]] = ("tpm", "ntpm"),
    require_transcript_rollup: bool = False,
    allow_unmapped: bool = False,
) -> BulkGeneExpressionLookup:
    """Load a patient bulk-RNA gene expression table into a lookup object.

    Delegates parsing, unit enforcement, ``_PAR_Y`` preservation, and additive
    transcript-to-gene TPM roll-up to :func:`~topiary.rna.load_gene_expression`.

    Returns
    -------
    BulkGeneExpressionLookup
        Indexed patient bulk-RNA lookup whose entries carry
        ``provenance="measured"`` and ``source="patient_bulk_rna"``.
    """
    return BulkGeneExpressionLookup(
        path,
        id_column=id_column,
        value_column=value_column,
        sample=sample,
        sample_column=sample_column,
        genome=genome,
        require_unit=require_unit,
        require_transcript_rollup=require_transcript_rollup,
        allow_unmapped=allow_unmapped,
    )


def rollup_transcript_tpm_to_gene(
    input_path: str | Path,
    output_path: str | Path,
    *,
    genome=None,
    id_column: Optional[str] = None,
    value_column: Optional[str] = None,
    sample: Optional[str] = None,
    sample_column: Optional[str] = None,
    allow_unmapped: bool = False,
) -> Path:
    """Roll up a transcript-level TPM table to a ``gene_id\\tgene_symbol\\ttpm`` TSV.

    Parameters
    ----------
    input_path : str or Path
        Input transcript-level expression table (Salmon, Kallisto, piscem,
        oarfish, RSEM isoforms, StringTie GTF, or generic transcript TSV/CSV).
    output_path : str or Path
        Destination TSV path.
    genome : pyensembl.Genome, optional
        Reference genome used to map bare Ensembl transcript IDs to genes.
    id_column, value_column : str, optional
        Optional column overrides.
    sample, sample_column : str, optional
        Optional sample selection for multi-sample long-format tables.
    allow_unmapped : bool, optional
        When ``False`` (default), fail loudly if any transcript cannot be mapped.

    Returns
    -------
    Path
        Path to the written gene-level TPM TSV.
    """
    lookup = BulkGeneExpressionLookup(
        input_path,
        id_column=id_column,
        value_column=value_column,
        sample=sample,
        sample_column=sample_column,
        genome=genome,
        require_transcript_rollup=True,
        allow_unmapped=allow_unmapped,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["gene_id", "gene_symbol", "tpm"])
        for gene_id, symbol, tpm in lookup.iter_gene_rows():
            writer.writerow([gene_id, symbol, f"{tpm:.6f}"])
    return out


class _MappingGeneExpressionLookup:
    """Adapter turning a plain ``gene_id/symbol -> tpm`` mapping into a lookup."""

    source = PATIENT_BULK_RNA_SOURCE
    provenance = MEASURED

    def __init__(self, values: Mapping[str, float]):
        self._by_gene_id: dict[str, GeneExpressionLookupEntry] = {}
        self._by_symbol: dict[str, GeneExpressionLookupEntry] = {}
        for raw_key, raw_val in values.items():
            val = _optional_float(raw_val)
            if val is None or val < 0.0:
                continue
            key_text = _clean_text_cell(raw_key)
            if not key_text:
                continue
            norm_gid = _normalize_gene_id(key_text)
            if norm_gid.startswith("ENS"):
                existing = self._by_gene_id.get(norm_gid)
                if existing is None or val > existing.tpm:
                    self._by_gene_id[norm_gid] = GeneExpressionLookupEntry(
                        tpm=val,
                        source=PATIENT_BULK_RNA_SOURCE,
                        provenance=MEASURED,
                        unit="tpm",
                        n_samples=1,
                        matched_by="gene_id",
                    )
            else:
                norm_sym = _normalize_symbol(key_text)
                existing_sym = self._by_symbol.get(norm_sym)
                if existing_sym is None or val > existing_sym.tpm:
                    self._by_symbol[norm_sym] = GeneExpressionLookupEntry(
                        tpm=val,
                        source=PATIENT_BULK_RNA_SOURCE,
                        provenance=MEASURED,
                        unit="tpm",
                        n_samples=1,
                        matched_by="symbol",
                    )

    def lookup(
        self,
        *,
        gene_id: Optional[str] = None,
        gene_name: Optional[str] = None,
    ) -> Optional[GeneExpressionLookupEntry]:
        norm_id = _normalize_gene_id(gene_id)
        if norm_id and norm_id in self._by_gene_id:
            return self._by_gene_id[norm_id]
        if norm_id and norm_id in self._by_symbol:
            return dataclasses.replace(self._by_symbol[norm_id], matched_by="gene_id")
        norm_sym = _normalize_symbol(gene_name)
        if norm_sym and norm_sym in self._by_symbol:
            return self._by_symbol[norm_sym]
        return None


def coerce_gene_expression_lookup(expression):
    """Normalize supported expression objects into a ``.lookup(...)`` instance.

    Accepts :class:`CohortProxyExpressionLookup`,
    :class:`BulkGeneExpressionLookup`, :class:`GeneExpressionTable`, or a plain
    ``Mapping[str, float]`` (gene ID or symbol -> TPM).
    """
    if isinstance(
        expression,
        (CohortProxyExpressionLookup, BulkGeneExpressionLookup, _MappingGeneExpressionLookup),
    ):
        return expression
    if isinstance(expression, GeneExpressionTable):
        return BulkGeneExpressionLookup.from_table(expression)
    if isinstance(expression, Mapping):
        return _MappingGeneExpressionLookup(expression)
    raise TypeError(
        "expression must be a CohortProxyExpressionLookup, BulkGeneExpressionLookup, "
        f"GeneExpressionTable, or mapping of gene -> TPM; got {type(expression).__name__}."
    )


def _lookup_fragment_expression(
    lookup,
    fragment: ProteinFragment,
) -> Optional[GeneExpressionLookupEntry]:
    """Look up whole-gene expression for a fragment, checking fusion partners in 5' -> 3' order."""
    annotations = fragment.annotations
    partner_keys = (
        ("fusion_gene_id1", "fusion_gene1"),
        ("fusion_gene_id2", "fusion_gene2"),
    )
    if any(annotations.get(key) for pair in partner_keys for key in pair):
        entry = lookup.lookup(gene_id=None, gene_name=fragment.gene)
        if entry is not None:
            return entry
        for id_key, name_key in partner_keys:
            partner_id = annotations.get(id_key)
            partner_name = annotations.get(name_key)
            if partner_id or partner_name:
                entry = lookup.lookup(gene_id=partner_id, gene_name=partner_name)
                if entry is not None:
                    return entry
        if fragment.gene_id:
            return lookup.lookup(gene_id=fragment.gene_id, gene_name=None)
        return None
    return lookup.lookup(gene_id=fragment.gene_id, gene_name=fragment.gene)


def attach_expression_to_fragments(
    fragments: Iterable[ProteinFragment],
    expression,
    *,
    overwrite: bool = False,
) -> list[ProteinFragment]:
    """Attach whole-gene bulk or cohort-proxy expression onto :class:`ProteinFragment`s.

    Returns a new list of :class:`~topiary.ProteinFragment` records without
    mutating inputs. Never fabricates or modifies variant-level RNA read or
    fragment counts (``n_rna_alt_reads``, ``n_rna_alt_fragments``, etc.).

    - For patient bulk RNA (:class:`BulkGeneExpressionLookup`,
      :class:`GeneExpressionTable`, or a plain mapping), sets
      ``field_provenance["gene_expression"] = "measured"`` and
      ``annotations["gene_expression_source"] = "patient_bulk_rna"``.
    - For OncoRef cancer-type cohort proxy expression
      (:class:`CohortProxyExpressionLookup`), sets
      ``field_provenance["gene_expression"] = "approximated"`` and
      ``annotations["gene_expression_source"] = "oncoref_cohort_proxy"`` along
      with cohort provenance metadata (``gene_expression_cancer_code``,
      ``gene_expression_cohort``, ``gene_expression_cohort_n_samples``,
      ``gene_expression_q1_tpm``, ``gene_expression_q3_tpm``).

    Parameters
    ----------
    fragments : iterable of ProteinFragment
        Input fragments (typically DNA-only, fusion, or CTA fragments).
    expression : CohortProxyExpressionLookup, BulkGeneExpressionLookup, GeneExpressionTable, or Mapping
        Whole-gene expression source to join by ``(fragment.gene_id, fragment.gene)``
        (or by 5' then 3' fusion partner genes when ``fusion_gene*`` annotations
        are present).
    overwrite : bool, optional
        If ``False`` (default), fragments that already carry a non-null
        ``gene_expression`` value are returned unchanged so existing patient
        measurements are never silently overwritten by cohort priors.

    Returns
    -------
    list of ProteinFragment
        Fragments with expression and provenance attached where matched.
    """
    lookup = coerce_gene_expression_lookup(expression)
    out: list[ProteinFragment] = []
    for fragment in fragments:
        if not isinstance(fragment, ProteinFragment):
            raise TypeError(
                f"Expected ProteinFragment elements, got {type(fragment).__name__}."
            )
        if fragment.gene_expression is not None and not overwrite:
            out.append(fragment)
            continue
        entry = _lookup_fragment_expression(lookup, fragment)
        if entry is None:
            out.append(fragment)
            continue

        new_provenance = dict(fragment.field_provenance)
        new_provenance["gene_expression"] = entry.provenance

        new_annotations = {
            k: v
            for k, v in fragment.annotations.items()
            if k not in _EXPRESSION_ANNOTATION_KEYS
        }
        new_annotations["gene_expression_source"] = entry.source
        new_annotations["gene_expression_unit"] = entry.unit
        if entry.matched_by:
            new_annotations["gene_expression_matched_by"] = entry.matched_by
        if entry.source_cohort:
            new_annotations["gene_expression_cohort"] = entry.source_cohort
        if entry.cancer_code:
            new_annotations["gene_expression_cancer_code"] = entry.cancer_code
        if entry.source == ONCOREF_COHORT_PROXY_SOURCE and entry.n_samples is not None:
            new_annotations["gene_expression_cohort_n_samples"] = entry.n_samples
        if entry.q1_tpm is not None:
            new_annotations["gene_expression_q1_tpm"] = entry.q1_tpm
        if entry.q3_tpm is not None:
            new_annotations["gene_expression_q3_tpm"] = entry.q3_tpm
        if entry.data_version:
            new_annotations["gene_expression_data_version"] = entry.data_version

        out.append(
            dataclasses.replace(
                fragment,
                gene_expression=entry.tpm,
                field_provenance=new_provenance,
                annotations=new_annotations,
            )
        )
    return out
