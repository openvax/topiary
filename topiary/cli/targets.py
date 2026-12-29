"""Unified CLI flags and execution helpers for RNA, DNA, hybrid expression, and external reports."""

from __future__ import annotations

from argparse import Action
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isovar.cli import add_nc_orf_catalog_arg, add_reconstruction_args, reconstruction_kwargs_from_args

from ..defaults import DEFAULT_MIN_RNA_ALT_READS, DEFAULT_REFERENCE_FALLBACK
from . import add_reference_fallback_args

if TYPE_CHECKING:
    import pandas as pd


class SingleControlPath(Action):
    """Reject repeated controls without importing Isovar during CLI startup."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"Specify {option_string} once.")
        setattr(namespace, self.dest, values)


def _collapse_isovar_reconstruction_groups(arg_parser):
    """Collapse Isovar's three low-level reconstruction groups into one tidy group (#973)."""
    before = len(arg_parser._action_groups)
    add_reconstruction_args(arg_parser)
    added_groups = arg_parser._action_groups[before:]
    if len(added_groups) <= 1:
        return added_groups[0] if added_groups else None

    combined = arg_parser.add_argument_group(
        title="RNA Assembly (Isovar, --bam only)",
        description="cDNA assembly, reading-frame matching, and protein-support tuning when --bam is passed",
    )
    for sub in added_groups:
        combined._group_actions.extend(sub._group_actions)
        arg_parser._action_groups.remove(sub)
    return combined


def add_rna_and_external_args(arg_parser):
    """Add RNA BAM/CRAM, Isovar JSON, fusion, and external epitope-report flags."""
    group = arg_parser.add_argument_group(
        title="RNA, Fusions & External Reports",
        description="Tumor/normal RNA BAMs, Isovar candidates, RNA fusions, and LENS/pVACseq/Exacto ingestion",
    )
    group.add_argument(
        "--bam",
        default=None,
        help="Tumor RNA BAM/CRAM alignment for Isovar ORF assembly alongside genomic variants (--vcf / --maf / --variant, including SV VCFs).",
    )
    group.add_argument(
        "--normal-bam", action=SingleControlPath, metavar="PATH",
        help="Indexed matched-normal RNA BAM or CRAM. Requires --bam and genomic variants. "
             "Report separate control counts without filtering tumor candidates.",
    )
    group.add_argument(
        "--normal-cram-reference", action=SingleControlPath, metavar="FASTA",
        help="Reference FASTA for decoding the control alignment supplied with --normal-bam.",
    )
    group.add_argument(
        "--cram-reference",
        default=None,
        help="Reference genome FASTA for decoding CRAM alignments passed to --bam (when REF_PATH / @SQ UR headers do not resolve locally).",
    )
    add_reference_fallback_args(group)
    group.add_argument(
        "--min-flank-aa",
        default=None,
        type=int,
        help="Extend verified matching flanks of truncated Isovar RNA fragments from predicted_effect up to this many amino acids per side (requires --bam, e.g. 14).",
    )
    group.add_argument(
        "--input-isovar",
        action="append",
        default=[],
        help="Unified Isovar RNACandidateSet JSON/JSON.gz (or per-family Isovar JSON) file (repeatable).",
    )
    group.add_argument(
        "--isovar-kinds",
        default=None,
        nargs="+",
        choices=("variant", "ncorf", "sv", "fusion", "viral", "antigen_isoform"),
        help="Subset of Isovar candidate kinds to retain from --input-isovar.",
    )
    group.add_argument(
        "--isovar-passing-only",
        action="store_true",
        default=False,
        help="Keep only candidates passing Isovar filters when loading --input-isovar.",
    )
    group.add_argument(
        "--isovar-representatives-only",
        action="store_true",
        default=False,
        help="Keep only representative protein hypotheses when loading --input-isovar.",
    )
    group.add_argument(
        "--fusions",
        action="append",
        default=[],
        help="RNA fusion caller table (Arriba, STAR-Fusion, generic/pVACfuse/INTEGRATE TSV) or Isovar fusion JSON (format auto-detected; repeatable; may run standalone or alongside variants/--input-isovar).",
    )
    group.add_argument(
        "--min-fusion-reads",
        default=None,
        type=int,
        help="Minimum support for --fusions, using fragments when available and otherwise reads.",
    )
    group.add_argument(
        "--fusion-padding",
        default=None,
        type=int,
        help="Optional amino-acid flank padding around the fusion junction for --fusions.",
    )
    group.add_argument(
        "--external-input",
        action="append",
        default=[],
        help="External epitope report (LENS, pVACseq, Exacto, or Topiary TSV; format auto-detected from headers; repeatable).",
    )
    group.add_argument(
        "--external-policy",
        default=None,
        choices=("keep", "augment", "rescore"),
        help="Scoring policy for --external-input: 'keep' historical scores (default), 'augment' with additional predictors, or 'rescore' freshly.",
    )
    group.add_argument(
        "--sample-name",
        default=None,
        help="Sample label attached to emitted ProteinFragments and prediction rows.",
    )
    _collapse_isovar_reconstruction_groups(arg_parser)
    return group


def add_variant_audit_args(arg_parser):
    """Add single-pass variant accounting, transcript comparison, and translation initiation flags (#973)."""
    group = arg_parser.add_argument_group(
        title="Variant Audit & Translation Initiation",
        description=(
            "Per-variant accounting, intermediate exports, isoform/germline comparison, "
            "and competing translation initiation site (TIS) assessment without changing peptide selection"
        ),
    )
    group.add_argument(
        "--output-variants",
        help="Write one outcome per genomic input to TSV[.gz], including untranslated calls. "
             "When --germline-vcf is also supplied, automatically compares each call against "
             "matched-normal DNA. Can run without an MHC predictor.",
    )
    group.add_argument(
        "--output-variant-exons",
        help="Write reference exon contexts to a separate TSV[.gz]. Requires --output-variants.",
    )
    group.add_argument(
        "--output-effects-json",
        help="Write the complete Varcode DNA annotation before transcript selection "
             "on DNA-only or --bam RNA runs. Requires genomic variants.",
    )
    group.add_argument(
        "--output-fragments",
        default=None,
        help="Write constructed ProteinFragment records to this TSV path (can run standalone without --predictor).",
    )
    group.add_argument(
        "--output-isovar-dir",
        metavar="DIR",
        help="Save native Isovar results, protein hypotheses and candidate files in a new directory "
             "before fragment filtering. Requires --bam and genomic variants.",
    )
    group.add_argument(
        "--compare-transcript-products", action="store_true",
        help="Compare predicted cDNA, proteins, and peptide windows against all annotated WT isoforms "
             "of the gene (and patient germline copies with --germline-vcf) in --output-variants. "
             "Runs an additional Varcode transcript model without changing fragment selection.",
    )
    group.add_argument(
        "--translation-initiation",
        nargs="?",
        const="noderer",
        default=None,
        choices=("noderer", "titer"),
        metavar="{noderer,titer}",
        help="Evaluate competing translation initiation sites (TIS) on predicted DNA transcript products "
             "and observed RNA paths via ORFdata, adding evidence without changing protein selection. "
             "Defaults to 'noderer' (Noderer 2014 AUG context + Kozak + scanning-flux competition); "
             "pass 'titer' to also attach experimental TITER context scores (requires topiary[titer] "
             "and local ORFdata weights or ORFDATA_TITER_WEIGHTS_DIR).",
    )
    return group


def add_target_space_args(arg_parser):
    """Add unified target-ORF, RNA, external-report, and variant-audit flags (standalone helper)."""
    add_rna_and_external_args(arg_parser)
    extra = arg_parser.add_argument_group(
        title="Variant Translation & Surrogate Expression",
        description="ncORF catalog, multi-isoform emission, and cohort surrogate expression",
    )
    add_nc_orf_catalog_arg(
        extra, default=None,
        help_text="Catalog path for DNA or RNA ncORF translation. With --bam, omit to inherit "
                  "Isovar annotation, pass bundled to emit candidates or none to disable.",
    )
    extra.add_argument(
        "--all-isoforms",
        action="store_true",
        default=False,
        help=(
            "Emit one fragment per distinct coding isoform protein window "
            "(deduplicated by mutant sequence/window) in DNA-only or "
            "--reference-fallback mode instead of selecting a single top transcript per variant."
        ),
    )
    extra.add_argument(
        "--cancer-type",
        default=None,
        help="Human OncoRef cancer code or alias (e.g. SKCM, melanoma, SARC_OS) for cohort surrogate expression (approximated).",
    )
    return add_variant_audit_args(arg_parser)


def has_target_space_input(args) -> bool:
    """Return True if any unified target-space input flag was supplied."""
    return any([
        getattr(args, "input_isovar", None),
        getattr(args, "external_input", None),
        getattr(args, "fusions", None),
    ])


def uses_unified_target_pipeline(args) -> bool:
    """Return True if the request should route through the ProteinFragment target pipeline."""
    return any([
        getattr(args, "input_isovar", None),
        getattr(args, "external_input", None),
        getattr(args, "fusions", None),
        getattr(args, "bam", None),
        getattr(args, "nc_orf_catalog", None),
        getattr(args, "cancer_type", None),
        getattr(args, "output_fragments", None),
        getattr(args, "reference_fallback", None),
        getattr(args, "min_flank_aa", None) is not None,
        bool(getattr(args, "cta", False) and getattr(args, "gene_expression", None)),
    ])


def target_output_requested(args) -> bool:
    """Whether the run can produce a requested target file before MHC prediction."""
    return any(getattr(args, name, None) for name in (
        "output_fragments", "output_variants", "output_isovar_dir", "output_effects_json",
    ))


def mhc_source_optional(args) -> bool:
    """Return True when --mhc-predictor / cache flags are legitimately omitted."""
    policy = getattr(args, "external_policy", None) or "keep"
    if getattr(args, "external_input", None):
        if policy in ("augment", "rescore"):
            return False
        return True
    return target_output_requested(args)


def initiation_requested(args) -> bool:
    """Whether translation initiation site (TIS) assessment was requested."""
    return bool(getattr(args, "translation_initiation", None))


def validate_target_space_args(args) -> None:
    """Validate flag combinations for unified target-space CLI options."""
    genomic_input = any(getattr(args, key, None) for key in ("vcf", "maf", "variant", "json_variants"))
    if getattr(args, "compare_transcript_products", False) and not getattr(args, "output_variants", None):
        raise ValueError("--compare-transcript-products requires --output-variants.")
    if getattr(args, "output_variant_exons", None) and not getattr(args, "output_variants", None):
        raise ValueError("--output-variant-exons requires --output-variants.")
    if getattr(args, "output_variants", None) or initiation_requested(args):
        if not genomic_input:
            option = (
                "--output-variants"
                if getattr(args, "output_variants", None)
                else "--translation-initiation"
            )
            raise ValueError(f"{option} requires genomic variants.")
    if getattr(args, "output_effects_json", None) is not None:
        if not genomic_input:
            raise ValueError("--output-effects-json requires genomic variants.")
    if getattr(args, "output_isovar_dir", None) is not None:
        if not getattr(args, "bam", None) or not genomic_input:
            raise ValueError("--output-isovar-dir requires --bam and genomic variants.")
        destination = Path(args.output_isovar_dir).expanduser()
        if destination.exists() or not destination.parent.is_dir() or args.output_isovar_dir == "-":
            raise ValueError("--output-isovar-dir requires a new directory in an existing parent.")
    if getattr(args, "isovar_kinds", None) and not getattr(args, "input_isovar", None):
        raise ValueError("--isovar-kinds requires --input-isovar.")
    if getattr(args, "isovar_passing_only", False) and not getattr(args, "input_isovar", None):
        raise ValueError("--isovar-passing-only requires --input-isovar.")
    if getattr(args, "isovar_representatives_only", False) and not getattr(args, "input_isovar", None):
        raise ValueError("--isovar-representatives-only requires --input-isovar.")
    if getattr(args, "external_policy", None) and not getattr(args, "external_input", None):
        raise ValueError("--external-policy requires --external-input.")
    if getattr(args, "min_fusion_reads", None) is not None and not getattr(args, "fusions", None):
        raise ValueError("--min-fusion-reads requires --fusions.")
    if getattr(args, "fusion_padding", None) is not None and not getattr(args, "fusions", None):
        raise ValueError("--fusion-padding requires --fusions.")
    if not getattr(args, "bam", None) and reconstruction_kwargs_from_args(args):
        raise ValueError("RNA reconstruction options require --bam.")
    if getattr(args, "cram_reference", None) and not getattr(args, "bam", None):
        raise ValueError("--cram-reference requires --bam.")
    if getattr(args, "normal_cram_reference", None) and not getattr(args, "normal_bam", None):
        raise ValueError("--normal-cram-reference requires --normal-bam.")
    if getattr(args, "normal_bam", None):
        if not getattr(args, "bam", None):
            raise ValueError("--normal-bam requires --bam.")
        if not genomic_input:
            raise ValueError("--normal-bam requires genomic variants.")
    if getattr(args, "reference_fallback", None) and not getattr(args, "bam", None):
        raise ValueError("--reference-fallback requires --bam.")
    if getattr(args, "min_rna_alt_reads", None) is not None and not getattr(
        args, "reference_fallback", None
    ):
        raise ValueError("--min-rna-alt-reads requires --reference-fallback.")
    if getattr(args, "min_flank_aa", None) is not None and not getattr(args, "bam", None):
        raise ValueError("--min-flank-aa requires --bam.")
    if (
        getattr(args, "all_isoforms", False)
        and getattr(args, "bam", None)
        and (getattr(args, "reference_fallback", None) or DEFAULT_REFERENCE_FALLBACK) == "never"
    ):
        raise ValueError(
            "--all-isoforms with --bam requires --reference-fallback rna_alt or always."
        )
    if getattr(args, "input_isovar", None) and getattr(args, "external_input", None):
        raise ValueError("Pass either --input-isovar or --external-input, not both.")
    if getattr(args, "external_input", None) and getattr(args, "fusions", None):
        raise ValueError("--external-input cannot be combined with --fusions.")
    cancer_type = getattr(args, "cancer_type", None)
    if cancer_type and (getattr(args, "species", None) is not None or getattr(args, "genome", None)):
        from ..rna.proxy_expression import validate_human_host_for_cohort_expression

        for sp in resolve_cli_host_species(args):
            validate_human_host_for_cohort_expression(species=sp, cancer_type=cancer_type)
    if getattr(args, "input_isovar", None) or getattr(args, "external_input", None):
        source_flag = "--input-isovar" if getattr(args, "input_isovar", None) else "--external-input"
        conflicts = [
            flag
            for attr, flag in (
                ("vcf", "--vcf"),
                ("maf", "--maf"),
                ("variant", "--variant"),
                ("json_variants", "--json-variants"),
                ("protein_change", "--protein-change"),
                ("bam", "--bam"),
                ("cram_reference", "--cram-reference"),
                ("nc_orf_catalog", "--nc-orf-catalog"),
                ("all_isoforms", "--all-isoforms"),
            )
            if getattr(args, attr, None)
        ]
        if conflicts:
            raise ValueError(
                f"{source_flag} cannot be combined with: {', '.join(conflicts)}."
            )


def resolve_cli_host_species(
    args,
    *,
    variants: Any = None,
    protein_change_effects: Any = None,
    fragments: list | None = None,
    host_species_inputs: list[Any] | None = None,
) -> list[str]:
    """Resolve host species names from CLI flags, loaded variants/effects/fragments, or ``--genome`` (#879).

    Returns a deduplicated list of species names (falling back to ``["human"]``
    only when no host species or genome is specified anywhere).
    """
    from .protein_changes import genome_from_args

    raw_species: list[Any] = []
    if host_species_inputs:
        raw_species.extend(host_species_inputs)
    if getattr(args, "species", None) is not None:
        raw_species.append(args.species)
    if variants is not None:
        for variant in variants:
            sp = getattr(getattr(variant, "genome", None), "species", None)
            if sp is not None:
                raw_species.append(sp)
    if protein_change_effects is not None:
        for effect in protein_change_effects:
            sp = getattr(getattr(getattr(effect, "transcript", None), "genome", None), "species", None)
            if sp is not None:
                raw_species.append(sp)
    if fragments:
        for frag in fragments:
            if str(getattr(frag, "source_type", "") or "").startswith("viral"):
                continue
            sp = getattr(frag, "annotations", {}).get("species")
            if sp is not None:
                raw_species.append(sp)
    if not raw_species and getattr(args, "genome", None):
        sp = getattr(genome_from_args(args), "species", None)
        if sp is not None:
            raw_species.append(sp)

    names: list[str] = []
    seen: set[str] = set()
    for item in raw_species:
        name = getattr(item, "latin_name", None) or str(item)
        cleaned = name.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            names.append(cleaned)
    return names or ["human"]


def _attach_cli_hybrid_expression(
    fragments: list,
    args,
    *,
    host_species: list[str] | None = None,
) -> list:
    """Attach optional --gene-expression (measured) and --cancer-type (approximated)."""
    from ..rna.expression_loader import parse_expression_spec
    from ..rna.proxy_expression import (
        attach_expression_to_fragments,
        load_bulk_gene_expression,
        load_cohort_proxy_expression,
    )

    for spec in getattr(args, "gene_expression", None) or ():
        _, filepath, id_col, val_col = parse_expression_spec(spec)
        bulk_lookup = load_bulk_gene_expression(
            filepath,
            id_column=id_col,
            value_column=val_col,
        )
        fragments = attach_expression_to_fragments(fragments, bulk_lookup)

    cancer_type = getattr(args, "cancer_type", None)
    if cancer_type:
        species_list = host_species or resolve_cli_host_species(args, fragments=fragments)
        cohort_lookup = None
        for sp in species_list:
            cohort_lookup = load_cohort_proxy_expression(cancer_type, species=sp)
        # Preserve any already-attached measured patient bulk expression (overwrite=False).
        if cohort_lookup is not None:
            fragments = attach_expression_to_fragments(fragments, cohort_lookup, overwrite=False)

    return fragments


def _maybe_write_fragments(fragments: list, args) -> None:
    out_path = getattr(args, "output_fragments", None)
    if not out_path:
        return
    import sys

    from ..io_protein_fragment import write_fragments

    print(
        f"Saving {out_path} ({len(fragments)} fragment{'' if len(fragments) == 1 else 's'})...",
        file=sys.stderr,
    )
    write_fragments(fragments, Path(out_path))


def _sync_fragment_expression_columns(df: pd.DataFrame, fragments: list) -> pd.DataFrame:
    """Propagate hybrid expression metadata from updated fragments onto carried rows."""
    if df.empty or "fragment_id" not in df.columns or not fragments:
        return df
    expr_by_fid = {}
    prov_by_fid = {}
    for frag in fragments:
        if frag.gene_expression is not None:
            expr_by_fid[frag.fragment_id] = frag.gene_expression
        prov = frag.provenance_of("gene_expression")
        if prov is not None:
            prov_by_fid[frag.fragment_id] = prov
    if not expr_by_fid and not prov_by_fid:
        return df
    out = df.copy()
    if expr_by_fid:
        mapped_expr = out["fragment_id"].map(expr_by_fid)
        if "gene_expression" in out.columns:
            out["gene_expression"] = out["gene_expression"].where(
                out["gene_expression"].notna(), mapped_expr
            )
        else:
            out["gene_expression"] = mapped_expr
    if prov_by_fid:
        mapped_prov = out["fragment_id"].map(prov_by_fid)
        if "gene_expression_provenance" in out.columns:
            out["gene_expression_provenance"] = out["gene_expression_provenance"].where(
                out["gene_expression_provenance"].notna(), mapped_prov
            )
        else:
            out["gene_expression_provenance"] = mapped_prov
    return out


def run_unified_target_pipeline(
    args,
    *,
    predictor: Any,
    filter_by: Any,
    sort_by: Any,
    sort_direction: str,
    variants: Any = None,
    protein_change_effects: Any = None,
    variant_ctx: dict[str, Any] | None = None,
    direct_input: dict[str, str] | None = None,
    is_peptides: bool | None = None,
    expression_data: dict[str, list] | None = None,
    host_species_inputs: list[Any] | None = None,
) -> pd.DataFrame:
    """Execute unified fragment-based CLI modes (Isovar, DNA, hybrid expression, external)."""
    import pandas as pd

    from .._predictor_frames import _attach_expression_data, _transcript_expression_dict_from_data
    from ..external_sources import ExternalSource, evaluate_external_source, load_external_source
    from ..io_isovar import (
        DEFAULT_CLASS1_EPITOPE_LENGTHS, fragments_from_effects, fragments_from_isovar,
        fragments_from_variants,
    )
    from ..ranking import apply_filter, apply_sort
    from ..sources import cta_fragments, fragments_from_named_sequences
    from .args import CommandLineError
    from .references import (
        cta_filter_options,
        require_cta_species,
        require_release,
        source_options,
    )

    non_gene_expr = None
    transcript_expr_dict = None
    if expression_data:
        tx_entries = expression_data.get("transcript", [])
        var_entries = expression_data.get("variant", [])
        if predictor is None and var_entries:
            raise CommandLineError(
                "--variant-expression requires an MHC predictor (no prediction table is "
                "produced in fragments-only mode)."
            )
        if tx_entries:
            transcript_expr_dict = _transcript_expression_dict_from_data(expression_data)
        if tx_entries or var_entries:
            non_gene_expr = {"gene": [], "transcript": tx_entries, "variant": var_entries}

    sample_name = getattr(args, "sample_name", None)
    external_paths = getattr(args, "external_input", None) or []
    if isinstance(external_paths, (str, Path)):
        external_paths = [external_paths]
    if external_paths:
        from ..wide import concat_frames

        policy = getattr(args, "external_policy", None) or "keep"
        all_updated_fragments: list = []
        result_frames: list[pd.DataFrame] = []
        for external_path in external_paths:
            ext_src = load_external_source(
                external_path,
                sample_name=sample_name,
            )
            resolved_species = resolve_cli_host_species(
                args,
                fragments=ext_src.fragments,
                host_species_inputs=host_species_inputs,
            )
            updated_fragments = _attach_cli_hybrid_expression(
                ext_src.fragments, args, host_species=resolved_species,
            )
            all_updated_fragments.extend(updated_fragments)
            if updated_fragments != ext_src.fragments:
                ext_src = ExternalSource(
                    format=ext_src.format,
                    fragments=updated_fragments,
                    predictions=ext_src.predictions,
                    source_label=ext_src.source_label,
                    path=ext_src.path,
                )
            result = evaluate_external_source(
                ext_src,
                predictor=predictor if policy != "keep" else None,
                policy=policy,
            )
            synced = _sync_fragment_expression_columns(result.df, updated_fragments)
            if not synced.empty:
                result_frames.append(synced)
        _maybe_write_fragments(all_updated_fragments, args)
        df = concat_frames(result_frames) if result_frames else pd.DataFrame()
        if non_gene_expr and not df.empty:
            df = _attach_expression_data(df, non_gene_expr)
        if filter_by is not None and not df.empty:
            df = apply_filter(df, filter_by)
        if sort_by and not df.empty:
            df = apply_sort(df, sort_by, sort_direction=sort_direction)
        return df

    isovar_paths = getattr(args, "input_isovar", None) or []
    if isinstance(isovar_paths, (str, Path)):
        isovar_paths = [isovar_paths]
    fusion_paths = getattr(args, "fusions", None) or []
    if isinstance(fusion_paths, (str, Path)):
        fusion_paths = [fusion_paths]
    fragments: list = []
    if isovar_paths:
        for isovar_path in isovar_paths:
            fragments.extend(
                fragments_from_isovar(
                    isovar_path,
                    kinds=getattr(args, "isovar_kinds", None),
                    require_passing_filters=bool(getattr(args, "isovar_passing_only", False)),
                    only_representatives=bool(getattr(args, "isovar_representatives_only", False)),
                    sample_name=sample_name,
                )
            )
    elif getattr(args, "cta", False):
        options = source_options(args)
        require_cta_species(options, "--cta")
        require_release(options, "--ensembl-release")
        cta_kwargs = {
            "release": options["release"],
            "sample_name": sample_name,
            **cta_filter_options(args),
        }
        if options["species"] != "homo_sapiens":
            cta_kwargs["species"] = options["species"]
        fragments.extend(cta_fragments(**cta_kwargs))
    elif direct_input is not None:
        if is_peptides:
            raise ValueError(
                "--output-fragments / hybrid expression requires protein sequences, not --peptide-csv / --peptide-fasta."
            )
        fragments.extend(
            fragments_from_named_sequences(
                direct_input,
                source_type="fasta" if getattr(args, "fasta", None) else "direct",
                species=getattr(args, "species", None),
                sample_name=sample_name,
            )
        )
    else:
        lengths = getattr(predictor, "epitope_lengths", ()) or DEFAULT_CLASS1_EPITOPE_LENGTHS
        padding = getattr(predictor, "padding_around_mutation", getattr(args, "padding_around_mutation", None))
        if protein_change_effects is not None:
            from ..protein_fragment import fragments_for_sample

            effect_frags = fragments_from_effects(
                protein_change_effects,
                padding_around_mutation=int(padding) if padding is not None else max(lengths) - 1,
                transcript_expression=transcript_expr_dict,
                all_isoforms=bool(getattr(args, "all_isoforms", False)),
            )
            if sample_name is not None:
                effect_frags = fragments_for_sample(effect_frags, sample_name)
            fragments.extend(effect_frags)
        bam_path = getattr(args, "bam", None)
        cram_ref = getattr(args, "cram_reference", None)
        nc_catalog = getattr(args, "nc_orf_catalog", None)
        if variants is not None:
            ctx = dict(variant_ctx or {})
            for name in ("normal_bam", "normal_cram_reference"):
                if getattr(args, name, None) is not None:
                    ctx[name] = getattr(args, name)
            if bam_path:
                from isovar import PROTEIN_SEQUENCE_LENGTH, ProteinSequenceCreator
                from isovar.cli import nc_orf_catalog_from_args

                if getattr(args, "output_isovar_dir", None):
                    ctx["output_isovar_dir"] = args.output_isovar_dir
                options = reconstruction_kwargs_from_args(args)
                assembly_length = getattr(predictor, "rna_protein_sequence_length", None)
                # Models that need extra flanks may expand the implicit target.
                # Explicit RNA lengths and peptide objectives always win.
                context_source = "isovar_default"
                if "protein_context_peptide_length" in options or "protein_sequence_length" in options:
                    context_source = "explicit"
                elif assembly_length is not None and assembly_length > PROTEIN_SEQUENCE_LENGTH:
                    options["protein_sequence_length"] = assembly_length
                    context_source = "model_flanks"
                if ctx.get("variant_report") is not None:
                    ctx["variant_report"].rna_context_source = context_source
                if options:
                    ctx["protein_sequence_creator"] = ProteinSequenceCreator(**options)
                if nc_catalog is not None and nc_orf_catalog_from_args(args) is None:
                    # None means inherit in fragments_from_variants, False disables.
                    nc_catalog = False
            fragments.extend(
                fragments_from_variants(
                    variants,
                    alignment_file=bam_path,
                    reference_filename=cram_ref,
                    epitope_lengths=lengths,
                    padding_around_mutation=padding,
                    sample_name=sample_name,
                    transcript_expression=transcript_expr_dict,
                    nc_orf_catalog=nc_catalog,
                    include_nc_orf_candidates=bool(nc_catalog),
                    reference_fallback=getattr(args, "reference_fallback", None) or DEFAULT_REFERENCE_FALLBACK,
                    min_rna_alt_reads=(
                        int(args.min_rna_alt_reads)
                        if getattr(args, "min_rna_alt_reads", None) is not None
                        else DEFAULT_MIN_RNA_ALT_READS
                    ),
                    min_flank_aa=getattr(args, "min_flank_aa", None),
                    all_isoforms=bool(getattr(args, "all_isoforms", False)),
                    **ctx,
                )
            )

    if fusion_paths:
        from ..io_fusion import fragments_from_fusions

        for fusions_path in fusion_paths:
            fragments.extend(
                fragments_from_fusions(
                    fusions_path,
                    sample_name=sample_name,
                    min_supporting_reads=getattr(args, "min_fusion_reads", None),
                    padding_around_junction=getattr(args, "fusion_padding", None),
                )
            )

    resolved_species = resolve_cli_host_species(
        args,
        variants=variants,
        protein_change_effects=protein_change_effects,
        fragments=fragments,
        host_species_inputs=host_species_inputs,
    )
    fragments = _attach_cli_hybrid_expression(fragments, args, host_species=resolved_species)
    _maybe_write_fragments(fragments, args)

    if predictor is None:
        return pd.DataFrame()
    return predictor.predict_from_fragments(fragments, expression_data=non_gene_expr)
