"""Audit genomic inputs independently of translation and peptide scoring."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from varcode import DEFAULT_ONLY_PASSING

from .protein_fragment import format_variant_label, variant_coordinate_annotations
from .serialization import normalize_python_types


def variant_call_record(variant, collection=None):
    """Describe an input allele without losing its original representation.

    Parameters
    ----------
    variant : varcode.Variant
        A small or structural variant.
    collection : varcode.VariantCollection, optional
        Source of record IDs, ALT indices, genotype and caller metadata.

    Returns
    -------
    dict
        Original and trimmed coordinates, available breakpoint positions
        and breakend orientations, and separate source observations.
    """
    sources = []
    for source, records in getattr(collection, "source_to_metadata_dict", {}).items():
        metadata = records.get(variant)
        if metadata is not None:
            sources.append(dict(source=str(source), metadata=normalize_python_types(metadata)))
    return dict(
        variant=format_variant_label(variant),
        **variant_coordinate_annotations(variant),
        variant_original_contig=variant.original_contig,
        variant_end=variant.end,
        sv_type=getattr(variant, "sv_type", None),
        mate_contig=getattr(variant, "mate_contig", None),
        mate_start=getattr(variant, "mate_start", None),
        mate_orientation=getattr(variant, "mate_orientation", None),
        alt_assembly=getattr(variant, "alt_assembly", None),
        ci_start=getattr(variant, "ci_start", None),
        ci_end=getattr(variant, "ci_end", None),
        sources=sources,
    )


def _members(effect):
    """Trace a joint haplotype or collapsed substitution to its input calls."""
    variants = getattr(effect, "variants", None) or (effect.variant,)
    return tuple(
        source for variant in variants if variant is not None
        for source in (getattr(variant, "source_variants", None) or (variant,))
    )


def _write_table(path, rows, columns):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, separators=(",", ":"), allow_nan=False)
                if isinstance(value, (dict, list, tuple)) else value
                for key, value in row.items()
            })


class VariantReport:
    """Collect one run's variant outcomes without retaining protein or effect objects.

    Pass a fresh report as ``variant_report`` to ``fragments_from_variants`` or
    ``TopiaryPredictor.predict_from_variants``. Inspect ``rows()`` after the call.
    Only ``exon_rows()`` requests detailed exon annotation.

    Parameters
    ----------
    sample_name : str, optional
        Sample label for the run. Must agree with any label on the fragments.
    normal_dna : varcode.GermlineContext, optional
        Include local allele comparisons against these normal calls. This
        annotation is independent of the germline baseline for translation.
    sequence_provider : callable, optional
        Reference lookup passed to ``compare_normal_dna``.
    compare_transcript_products : bool, default False
        Include a separate Varcode transcript-model comparison against
        annotated gene isoforms and each hypothesis's paired baseline.
        This extra analysis leaves fragment selection unchanged.
    assess_initiation : bool, default False
        Assess competing starts on paired DNA products and observed RNA.
        Report each path and attach shared conclusions to its fragments.
    initiation_scorers : iterable of orfdata.models.SiteScorer, optional
        Reuse additional models across the run. Implies assess_initiation.
    patient_germline : varcode.GermlineContext, optional
        Original normal calls for the patient transcript copies, independent
        of overlap exclusions in the translation baseline. Defaults to the
        workflow's germline context, then to ``normal_dna`` when available.
    peptide_lengths : iterable of int, optional
        Override the workflow's peptide lengths for the comparison alone.
        Pass an empty iterable to skip peptide windows.
    """

    columns = (
        "input_index", "sample_name", "variant", "variant_reference_name",
        "variant_contig", "variant_start", "variant_end", "variant_ref", "variant_alt",
        "variant_original_contig", "variant_original_start", "variant_original_ref", "variant_original_alt",
        "sv_type", "mate_contig", "mate_start", "mate_orientation", "alt_assembly",
        "ci_start", "ci_end", "sources", "dna_effects", "dna_reasons",
        "rna_status", "rna_outcomes", "fragment_count", "fragment_ids", "fragment_sources",
    )
    exon_columns = (
        "input_index", "sample_name", "transcript_id", "gene_id", "contig", "strand",
        "start", "end", "locus_kind", "upstream_exon", "downstream_exon",
        "overlapping_exons", "exonic_intervals", "intronic_intervals", "distance_to_nearest_exon",
    )

    def __init__(self, sample_name=None, *, normal_dna=None, sequence_provider=None,
                 compare_transcript_products=False, patient_germline=None, peptide_lengths=None,
                 assess_initiation=False, initiation_scorers=()):
        if sequence_provider is not None and normal_dna is None:
            raise ValueError("sequence_provider requires normal_dna.")
        self.sample_name = sample_name
        self.normal_dna = normal_dna
        self.sequence_provider = sequence_provider
        self.compare_transcript_products = compare_transcript_products
        self.initiation_scorers = tuple(initiation_scorers)
        self.assess_initiation = assess_initiation or bool(self.initiation_scorers)
        self._initiation = defaultdict(list)
        if patient_germline is not None and not compare_transcript_products:
            raise ValueError("patient_germline requires compare_transcript_products.")
        self.patient_germline = patient_germline
        self.peptide_lengths = peptide_lengths
        self._transcript_products = defaultdict(list)
        self._orf_outcomes = defaultdict(list)
        self._dna_orfs = False
        self._orf_inputs = defaultdict(set)
        self._product_options = {}
        self._phase_resolver = None
        self._inputs: list[tuple[Any, Any]] | None = None
        self._rna_requested = False
        self.rna_context_source = None
        self._effects = defaultdict(Counter)
        self._reasons = defaultdict(set)
        self._rna = defaultdict(list)
        self._products = defaultdict(dict)

    def start(self, variants, *, sample_name=None, rna=False, phase_resolver=None,
              germline=None, cryptic_splice_policy=None, annotate_noncanonical_coding=False,
              peptide_lengths=(9,)):
        """Register inputs before selection and return a reusable variant iterable."""
        from varcode import load_vcf

        if self._inputs is not None:
            raise ValueError("Use a fresh VariantReport for each run.")
        if sample_name is not None:
            if self.sample_name is not None and self.sample_name != sample_name:
                raise ValueError("Variant report and fragment sample names disagree.")
            self.sample_name = sample_name
        vcf_path = variants if isinstance(variants, (str, Path)) else None
        if vcf_path is not None:
            variants = load_vcf(str(vcf_path), parse_structural_variants=True)
        elif variants is None:
            variants = ()
        elif not hasattr(variants, "source_to_metadata_dict"):
            variants = tuple(variants)
        self._inputs = [(v, variants) for v in variants]
        self._rna_requested = rna
        self._phase_resolver = phase_resolver
        if self.compare_transcript_products:
            patient = self.patient_germline
            if patient is None:
                patient = germline if germline is not None else self.normal_dna
            self._product_options = dict(
                germline=germline, patient_germline=patient, phase_resolver=phase_resolver,
                peptide_lengths=tuple(peptide_lengths if self.peptide_lengths is None else self.peptide_lengths),
                cryptic_splice_policy=cryptic_splice_policy,
                annotate_noncanonical_coding=annotate_noncanonical_coding,
            )
        if vcf_path is not None:
            self.retain_source_records(vcf=[vcf_path])
        return variants

    def retain_source_records(self, *, vcf=(), maf=(), genome=None, only_passing=DEFAULT_ONLY_PASSING, phase_sample=None):
        """Expand the CLI's union back to the contributing source records.

        Parameters
        ----------
        vcf, maf : iterable of paths
            Original call files. Varcode loads them with duplicate retention.
            Each source allele points to the same evaluated variant as in
            the ordinary CLI union, so repeated records never repeat scoring.
        genome : optional
            Same reference as the input VCF reader.
        only_passing : bool
            Apply the same VCF filter as input loading.
        phase_sample : str, optional
            Resolve tumor phase from the original VCF records for matched-normal
            comparison. Omit when using a separate source of phase evidence.
        """
        from varcode import load_maf, load_vcf, VCFPhaseResolver

        if self._inputs is None:
            raise ValueError("Register genomic variants first.")
        by_call = defaultdict(list)
        vcf_calls = []
        for path in vcf:
            calls = load_vcf(
                path, genome=genome, parse_structural_variants=True,
                only_passing=only_passing, distinct=False,
            )
            vcf_calls.append(calls)
            for v in calls:
                by_call[v].append((v, calls))
        if self.normal_dna is not None and phase_sample and any(len(rows) > 1 for rows in by_call.values()):
            # The prediction union keeps only the first genotype for a
            # repeated allele. The report needs each record's own genotype.
            first, *others = vcf_calls
            phased = first.union(*others) if others else first
            self._phase_resolver = VCFPhaseResolver(phased, sample=phase_sample)
        for path in maf:
            calls = load_maf(path, distinct=False)
            for v in calls:
                by_call[v].append((v, calls))
        self._inputs = [
            record for v, source in self._inputs
            for record in by_call.get(v, [(v, source)])
        ]

    def add_structural_inputs(self, inputs, *, genome, profile):
        """Retain calls even when Isovar cannot identify a reconstruction target."""
        from isovar import SVSourceRecord, load_sv_source_records, read_sv_source
        from isovar.file_identity import file_sha256
        from varcode import ContigResolver, StructuralVariant

        if self._inputs is None:
            raise ValueError("Register genomic variants first.")
        if isinstance(inputs, (str, Path, SVSourceRecord, StructuralVariant)):
            inputs = [inputs]
        elif not hasattr(inputs, "source_to_metadata_dict"):
            inputs = tuple(inputs)
        resolver = None
        for item in inputs:
            if isinstance(item, (str, Path)):
                if genome is None:
                    raise ValueError("SV file input requires an annotation genome.")
                records = read_sv_source(
                    item, sha256=file_sha256(item), profile=profile,
                    reference_name=getattr(genome, "reference_name", genome),
                )
                # Isovar can recover INS/TRA/CNV breakpoints from INFO
                # even when the strict source reader leaves them unset.
                recovered = {}
                if profile == "standard" and any(r.variant is None for r in records):
                    resolved, genome = load_sv_source_records(item, genome=genome)
                    recovered = {r.line_number: r for r in resolved}
            elif isinstance(item, SVSourceRecord):
                records, recovered = (item,), {}
            else:
                self._inputs.append((item, inputs))
                continue
            for original in records:
                record = recovered.get(original.line_number, original)
                variant = record.variant
                if variant is not None and hasattr(genome, "contigs"):
                    if resolver is None:
                        resolver = ContigResolver(genome.contigs(), reference_name=genome.reference_name)
                    variant = record.for_annotation(genome, resolver)
                self._inputs.append((variant, original))
        return inputs

    def record_effects(self, effects):
        """Count all DNA annotations and return optional assessments by effect identity."""
        from .initiation import dna_initiation_assessments
        from .varcode_evidence import compare_effect_products

        assessed = {}
        source = "reference_fallback" if self._rna_requested else "reference"
        for effect in effects:
            products = []
            if self.compare_transcript_products:
                products = [dict(record, source=source)
                            for record in compare_effect_products(effect, **self._product_options)]
            if self.assess_initiation:
                assessed[id(effect)] = [
                    dict(record, source=source)
                    for record in dna_initiation_assessments(effect, extra_scorers=self.initiation_scorers)
                ]
            for variant in _members(effect):
                if self.assess_initiation:
                    self._initiation[variant].extend(assessed[id(effect)])
                if products:
                    self._transcript_products[variant].extend(products)
                self._effects[variant][type(effect).__name__] += 1
                reason = getattr(effect, "reason", None) or getattr(effect, "error", None)
                if reason:
                    self._reasons[variant].add(str(reason))
        return assessed

    def start_catalog(self, variants, *, sample_name=None):
        """Register a standalone catalog run or extend an existing DNA report."""
        if self._inputs is None:
            variants = self.start(variants, sample_name=sample_name)
        if not self._dna_orfs:
            from varcode import allele_key

            # A restored ORF refers to an archived genome snapshot. Map
            # its allele back to each matching call on the live reference.
            for variant, _ in self._inputs or ():
                if variant is not None:
                    self._orf_inputs[allele_key(variant)].add(variant)
            self._dna_orfs = True
        return variants

    def start_orf_annotations(self, annotations):
        """Register calls from standalone annotations, reusing existing report inputs."""
        if self._inputs is None:
            annotations = tuple(annotations)
            self.start_catalog(dict.fromkeys(v for ann in annotations for v in _members(ann)))
        elif not self._dna_orfs:
            self.start_catalog(())
        return annotations

    def record_orf_annotation(self, annotation, records, fragments, *, assessments=()):
        """Attach all outcomes and emitted fragments to each contributing input."""
        from varcode import allele_key

        for member in _members(annotation):
            inputs = self._orf_inputs.get(allele_key(member))
            if not inputs:
                raise ValueError(f"ORF allele {member} is absent from the report inputs.")
            for variant in (member,) if member in inputs else inputs:
                if assessments:
                    self._initiation[variant].extend(assessments)
                for record in records:
                    self.record_orf(variant, record)
                self.record_fragments(variant, fragments)

    def record_orf(self, variant, record):
        """Keep a catalog consequence even if it yields no altered protein."""
        self._orf_outcomes[variant].append(record)

    def record_fragments(self, variant, fragments):
        """Link emitted fragment IDs to an input allele without pooling support."""
        for fragment in fragments:
            self._products[variant][fragment.fragment_id] = fragment.source_type

    def record_group(self, group, fragments):
        """Link each component of a phased effect to the same emitted products."""
        for variant in {v for effect in group for v in _members(effect)}:
            self.record_fragments(variant, fragments)

    def record_rna(self, result, outcome):
        """Keep the complete Isovar outcome and return optional RNA assessments."""
        if self.rna_context_source is not None:
            outcome["rna_context_source"] = self.rna_context_source
        stage = getattr(result, "predicted_effect_stage", None)
        if stage is not None:
            outcome.setdefault("predicted_effect_stage", stage)
        # Keep the RNA prediction distinct from full reference fallback.
        reason = getattr(result.predicted_effect, "reason", None)
        if reason:
            outcome["predicted_effect_reason"] = str(reason)
        index = len(self._rna[result.variant])
        assessments = []
        if self.assess_initiation:
            from .io_isovar import rna_initiation_assessments

            assessments = [
                dict(r, rna_outcome_index=index)
                for r in rna_initiation_assessments(result, extra_scorers=self.initiation_scorers)
            ]
            self._initiation[result.variant].extend(assessments)
        if self.compare_transcript_products and result.predicted_effect is not None:
            from .varcode_evidence import compare_effect_products

            self._transcript_products[result.variant].extend(
                dict(record, source="isovar_predicted_effect", rna_outcome_index=index)
                for record in compare_effect_products(result.predicted_effect, **self._product_options)
            )
        self._rna[result.variant].append(outcome)
        return assessments

    def rows(self):
        """Yield input outcomes in order, including calls with no fragment.

        Returns
        -------
        iterator of dict
            The one-based input index links exon details within a run. RNA
            outcomes retain individual filters and counts, even for rejected
            proteins. If RNA was requested but a structural call gives Isovar
            no target to assess, ``rna_status`` is ``no_reconstruction_target``
            and ``rna_outcomes`` is empty. Fragment IDs join to the optional
            fragment export.
        """
        if self._inputs is None:
            raise ValueError("Supply this report to a variant workflow first.")
        from .normal_dna import (
            compare_normal_dna,
            DEFAULT_COMPARISON_FLANK,
            DEFAULT_MAX_BASES,
            DEFAULT_MAX_CANDIDATES,
        )

        tumor = defaultdict(list)
        if self.normal_dna is not None:
            for v, _ in self._inputs:
                if v is not None:
                    tumor[v.contig].append(v)
            for calls in tumor.values():
                calls.sort(key=lambda v: v.start)
        for index, (variant, collection) in enumerate(self._inputs, 1):
            call = variant_call_record(variant, collection) if variant is not None else {"sources": []}
            if hasattr(collection, "record_id"):
                call["sources"].append(collection.to_dict())
            if self.compare_transcript_products:
                call["transcript_products"] = self._transcript_products.get(variant, [])
            if self.assess_initiation:
                call["initiation_assessments"] = self._initiation.get(variant, [])
            if self._dna_orfs:
                call["orf_outcomes"] = self._orf_outcomes.get(variant, [])
            if self.normal_dna is not None:
                neighbors: Any = ()
                if variant is not None and variant.end - variant.start + 1 <= DEFAULT_MAX_BASES:
                    flank = DEFAULT_COMPARISON_FLANK
                    window_bp = self.normal_dna.metadata.get("window_bp")
                    if window_bp is not None:
                        flank = min(flank, window_bp)
                    nearby = self.normal_dna.variants_in_window(
                        variant.contig, max(1, variant.start - flank), variant.end + flank,
                    )
                    if 0 < len(nearby) <= DEFAULT_MAX_CANDIDATES:
                        enclosing = [
                            n for n in nearby
                            if n.start <= variant.start and variant.end <= n.end and n.end > n.start
                        ]
                        if enclosing:
                            calls = tumor[variant.contig]
                            lo = bisect_left(calls, min(n.start for n in enclosing), key=lambda v: v.start)
                            hi = bisect_right(calls, max(n.end for n in enclosing), key=lambda v: v.start)
                            neighbors = (calls[j] for j in range(lo, hi))
                comparison = compare_normal_dna(
                    variant, self.normal_dna, sequence_provider=self.sequence_provider,
                    tumor_neighbors=neighbors, phase_resolver=self._phase_resolver,
                )
                call.update(normal_dna_status=comparison["status"], normal_dna=comparison)
            outcomes = self._rna.get(variant, [])
            statuses = {r["status"] for r in outcomes}
            status = "missing_result" if self._rna_requested else "not_run"
            if statuses:
                status = next(iter(statuses)) if len(statuses) == 1 else "multiple"
            if not outcomes and self._rna_requested:
                if variant is None:
                    status = "unresolved_source"
                elif getattr(variant, "is_structural", False):
                    from isovar.sv_source_preparation import resolve_sv_adjacencies

                    info = next((s["metadata"]["info"] for s in call["sources"]
                                 if s.get("metadata", {}).get("info")), None)
                    if not resolve_sv_adjacencies(variant, vcf_info=info).is_actionable:
                        status = "no_reconstruction_target"
            products = self._products.get(variant, {})
            yield dict(
                input_index=index, sample_name=self.sample_name, **call,
                dna_effects=dict(self._effects.get(variant, {})),
                dna_reasons=sorted(self._reasons.get(variant, ())),
                rna_status=status, rna_outcomes=outcomes,
                fragment_count=len(products), fragment_ids=list(products),
                fragment_sources=list(products.values()),
            )

    def exon_rows(self):
        """Yield reference exon and intron locations for one input at a time.

        Returns
        -------
        iterator of dict
            Zero or more transcript loci per input. Exon order follows
            transcription. Coordinates are one-based and inclusive. A
            reported interval or single breakend does not establish a
            genomic adjacency or an RNA splice junction.
        """
        if self._inputs is None:
            raise ValueError("Supply this report to a variant workflow first.")
        for index, (variant, _) in enumerate(self._inputs, 1):
            if variant is None:
                continue
            for locus in variant.exon_contexts():
                tx = locus.transcript
                yield dict(
                    input_index=index, sample_name=self.sample_name,
                    transcript_id=tx.id, gene_id=tx.gene_id, contig=tx.contig, strand=tx.strand,
                    start=locus.start, end=locus.end, locus_kind=locus.locus_kind,
                    upstream_exon=getattr(locus.upstream_exon, "id", None),
                    downstream_exon=getattr(locus.downstream_exon, "id", None),
                    overlapping_exons=[exon.id for exon in locus.overlapping_exons],
                    exonic_intervals=locus.exonic_intervals, intronic_intervals=locus.intronic_intervals,
                    distance_to_nearest_exon=locus.distance_to_nearest_exon,
                )

    def write(self, path, *, exon_path=None):
        """Stream a tab-separated report with nested values encoded as JSON.

        Both tables finish writing and close before either destination is
        replaced. A row or compression error leaves existing files intact.
        Each final replacement is atomic on its own filesystem.

        Parameters
        ----------
        path : str or Path
            Variant table. A .gz suffix selects gzip compression.
        exon_path : str or Path, optional
            Separate transcript-locus table. Omit to skip exon annotation.
        """
        if self._inputs is None:
            raise ValueError("Supply this report to a variant workflow first.")
        if exon_path is not None:
            a, b = (Path(p).expanduser().resolve() for p in (path, exon_path))
            if a == b or (a.exists() and b.exists() and a.samefile(b)):
                raise ValueError("Variant and exon outputs require different paths.")
        columns = self.columns
        if self.normal_dna is not None:
            columns += ("normal_dna_status", "normal_dna")
        if self.compare_transcript_products:
            columns += ("transcript_products",)
        if self.assess_initiation:
            columns += ("initiation_assessments",)
        if self._dna_orfs:
            columns += ("orf_outcomes",)
        tables = [(path, self.rows(), columns)]
        if exon_path is not None:
            tables.append((exon_path, self.exon_rows(), self.exon_columns))
        with ExitStack() as stack:
            pending = []
            for name, rows, fields in tables:
                requested = Path(name).expanduser()
                destination = requested.resolve()
                if destination.exists() and not destination.is_file():
                    raise ValueError(f"Expected a regular output file at {requested}.")
                # Keep the requested filename for gzip selection and its header.
                directory = stack.enter_context(TemporaryDirectory(
                    dir=destination.parent, prefix=".topiary-",
                ))
                staged = Path(directory) / requested.name
                _write_table(staged, rows, fields)
                if destination.exists():
                    staged.chmod(destination.stat().st_mode & 0o777)
                pending.append((staged, destination))
            for staged, destination in pending:
                staged.replace(destination)
