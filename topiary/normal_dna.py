"""Bounded, annotation-only comparisons of tumor and matched-normal alleles."""

from __future__ import annotations

from numbers import Integral
from os import PathLike

from .variant_report import variant_call_record

DEFAULT_COMPARISON_FLANK = 100
DEFAULT_MAX_CANDIDATES = 64
DEFAULT_MAX_BASES = 10_000


def load_normal_dna_calls(
    paths, *, near_variants, sample=None, window_bp=DEFAULT_COMPARISON_FLANK, only_passing=True,
):
    """Index original matched-normal VCF calls for a local DNA comparison.

    Parameters
    ----------
    paths : path or iterable of paths
        Normal VCF inputs. Repeated records, structural alleles and calls
        without a carried alternate remain available for review.
    near_variants : iterable of varcode.Variant
        Tumor loci defining the query regions and genome. Empty input
        returns an empty context without opening a VCF.
    sample : str, optional
        Name of the normal sample. A sole sample is inferred. Multiple
        samples without a selection leave the comparison unassessed.
    window_bp : int, default 100
        Bases to include on either side of each locus.
    only_passing : bool, default True
        Restrict the audit to records passing VCF filters.

    Returns
    -------
    varcode.GermlineContext
        A sparse index for ``compare_normal_dna``. For annotation, build a
        separate baseline with Varcode's ``from_germline_vcf``, which
        selects carried alleles before applying the overlap policy.
    """
    from varcode import Completeness, GermlineContext, load_vcf

    variants = tuple(near_variants)
    if not variants:
        return GermlineContext.empty()
    paths = [paths] if isinstance(paths, (str, PathLike)) else list(paths)
    if not paths:
        raise ValueError("Expected at least one matched-normal VCF path")
    collections = [
        load_vcf(path, genome=variants[0].genome, near_variants=variants, window_bp=window_bp,
                 only_passing=only_passing, parse_structural_variants=True, distinct=False)
        for path in paths
    ]
    calls = collections[0] if len(collections) == 1 else collections[0].union(*collections[1:])
    if sample is not None and calls.samples and sample not in calls.samples:
        raise ValueError(f"Unknown normal sample {sample!r}. Available samples {calls.samples}")
    return GermlineContext.from_variants(
        calls, completeness=Completeness.SPARSE,
        metadata={"sample": sample, "window_bp": window_bp, "source_paths": tuple(map(str, paths))},
    )


def compare_normal_dna(
    variant, germline, *, sequence_provider=None, flank=DEFAULT_COMPARISON_FLANK,
    max_bases=DEFAULT_MAX_BASES, max_candidates=DEFAULT_MAX_CANDIDATES,
    tumor_neighbors=(), phase_resolver=None,
):
    """Compare one nominated allele with local matched-normal DNA calls.

    Parameters
    ----------
    variant : varcode.Variant
        One tumor allele, including a structural allele.
    germline : varcode.GermlineContext
        Indexed normal calls on the same assembly. Use ``load_normal_dna_calls``
        to retain calls before genotype selection and overlap exclusion.
        A sites-only file describes alleles without establishing their
        presence in any individual.
    sequence_provider : callable, optional
        Forward reference DNA for (contig, start, end), one-based inclusive.
        Defaults to Varcode's reference lookup on the supplied genomes.
    flank : int, default 100
        Bases on each side for finding shifted representations. Query scope
        is also limited by the records actually loaded into the context.
    max_bases : int, default 10000
        Upper bound on a common reference interval or inserted sequence.
    max_candidates : int, default 64
        Maximum local records per side and comparisons per nomination.
    tumor_neighbors : iterable of varcode.Variant, optional
        Other local tumor edits to consider within a longer normal allele.
    phase_resolver : varcode.VCFPhaseResolver, optional
        Tumor copy evidence. Multiple edits are only replayed together when
        the resolver places them on the same chromosome copy.

    Returns
    -------
    dict
        Status, reason, normal calls and pairwise results. Each comparison
        lists zero-based indices into the original normal calls. Repeated
        observations on the same copy retain all their indices but contribute
        the identical edit once. An equivalent pair spells the same forward
        DNA over its common interval. A difference applies only to the
        tested pairs. Unresolved comparisons and unassessed searches do
        not establish absence. No input is filtered or rewritten.
    """
    from varcode import VCFPhaseResolver, compare_variant_sequences
    from varcode.germline import detect_germline_overlap

    for name, limit, minimum in (
        ("flank", flank, 0), ("max_bases", max_bases, 1), ("max_candidates", max_candidates, 1),
    ):
        if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    if germline.metadata.get("window_bp") is not None:
        flank = min(flank, germline.metadata["window_bp"])
    result = dict(
        status="unassessed", reason=None, sample=germline.sample, calls=[], comparisons=[],
        flank=flank, max_bases=max_bases, max_candidates=max_candidates,
    )
    if variant is None:
        return dict(result, reason="unresolved_input")
    if (variant.end - variant.start + 1 > max_bases
            or len(variant.alt) > max_bases
            or len(getattr(variant, "alt_assembly", None) or "") > max_bases):
        return dict(result, reason="span_limit")
    nearby = germline.variants_in_window(
        variant.contig, max(1, variant.start - flank), variant.end + flank,
    )
    result["candidate_count"] = len(nearby)
    if not nearby:
        return dict(result, reason="no_local_calls")
    if len(nearby) > max_candidates:
        return dict(result, reason="candidate_limit")

    calls = [variant_call_record(v, germline.variants) for v in nearby]
    result["calls"] = calls
    resolver = None
    if germline.sample is not None:
        resolver = VCFPhaseResolver(germline.variants, sample=germline.sample)
        copies = resolver.cis_groups(nearby, min_group_size=1)
        carried = {id(v) for group in copies for v in group}
        selected = [i for i, v in enumerate(nearby) if id(v) in carried]
        if not selected:
            return dict(result, reason="no_called_alternate")
    elif any(s["metadata"].get("sample_info") for call in calls for s in call["sources"]):
        return dict(result, reason="ambiguous_normal_sample")
    else:
        selected = list(range(len(nearby)))

    # Test compound alleles in both directions. Only edits inside the
    # opposite allele can participate. A phased neighbor outside that
    # interval must not change the candidate being compared.
    uncertain_phase = False

    def components(allele, records, phase):
        nonlocal uncertain_phase
        local = [v for v in records if allele.start <= v.start and v.end <= allele.end]
        if len({v.start for v in local}) < 2:
            return
        if not hasattr(phase, "cis_groups"):
            uncertain_phase = True
            return
        if any(phase.in_cis(a, b) is None
               for i, a in enumerate(local) for b in local[i + 1:] if a.start != b.start):
            uncertain_phase = True
        # Group source records before collapsing edits. Equal alleles can
        # have different genotypes or occupy different chromosome copies.
        for group in phase.cis_groups(local):
            edits = []
            for record in group:
                # Normalized equality alone can hide distinct original REF
                # fields or structural annotations that Varcode must check.
                if not any(record == v and record.to_dict() == v.to_dict() for v in edits):
                    edits.append(record)
            if len(edits) > 1:
                yield group, tuple(edits)

    pairs: list[tuple[tuple, tuple, tuple[int, ...]]] = [
        ((variant,), (nearby[i],), (i,)) for i in selected
    ]
    indices_by_id = {id(nearby[i]): i for i in selected}
    # Varcode scopes phase sets to the VCF that supplies the genotypes.
    # This also preserves homozygous calls that need no relative phasing.
    for group, edits in components(variant, [nearby[i] for i in selected], resolver):
        pairs.append(((variant,), edits, tuple(indices_by_id[id(v)] for v in group)))

    enclosing = [i for i in selected if nearby[i].start <= variant.start
                 and variant.end <= nearby[i].end and nearby[i].end > nearby[i].start]
    if enclosing:
        enclosing_alleles = [nearby[i] for i in enclosing]
        neighbors = [variant]
        for other in tumor_neighbors:
            if (
                other is not None
                and other is not variant
                and other.contig == variant.contig
                and any(
                    allele.start <= other.start and other.end <= allele.end
                    for allele in enclosing_alleles
                )
            ):
                neighbors.append(other)
                if len(neighbors) > max_candidates:
                    return dict(result, reason="candidate_limit")
        for i in enclosing:
            for group, edits in components(nearby[i], neighbors, phase_resolver):
                if any(v is variant for v in group):
                    pairs.append((edits, (nearby[i],), (i,)))
    if len(pairs) > max_candidates:
        return dict(result, reason="comparison_limit")

    results = []
    for tumor, edits, indices in pairs:
        pair = (*tumor, *edits)
        low = min(min(v.start, v.original_start) for v in pair)
        high = max(max(v.end, v.original_start + len(v.original_ref) - 1) for v in pair)
        if high - low + 1 > max_bases or any(
            len(v.alt) > max_bases or len(getattr(v, "alt_assembly", None) or "") > max_bases
            for v in pair
        ):
            results.append(dict(normal_indices=list(indices), status="unassessed", reason="span_limit"))
            continue
        comparison = compare_variant_sequences(tumor, edits, sequence_provider=sequence_provider)
        results.append(dict(
            normal_indices=list(indices),
            tumor_group=[variant_call_record(v) for v in tumor] if len(tumor) > 1 else None,
            exact_overlap=len(tumor) == len(edits) == 1 and detect_germline_overlap(variant, edits),
            status=comparison.status, reason=comparison.reason,
            contig=comparison.contig, start=comparison.start, end=comparison.end,
        ))
    result["comparisons"] = results
    states = {row["status"] for row in results}
    if "equivalent" in states:
        return dict(result, status="equivalent")
    if "unassessed" in states:
        return dict(result, reason="span_limit")
    if "unresolved" in states:
        reason = next(r["reason"] for r in results if r["status"] == "unresolved")
        return dict(result, status="unresolved", reason=reason)
    if uncertain_phase:
        return dict(result, status="unresolved", reason="phase_unknown")
    return dict(result, status="different")
