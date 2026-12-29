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

"""
Common commandline arguments used by scripts
"""

import argparse
from importlib import import_module
import logging
import math
from pathlib import Path
import re
from typing import Any

from isovar.cli import add_nc_orf_catalog_arg
from mhctools.cli import add_mhc_args, mhc_alleles_from_args, predictors_from_args as mhctools_predictors_from_args
from varcode import DEFAULT_GERMLINE_OVERLAP
from varcode.cli import add_variant_args, collection_raise_on_error_from_args, variant_collection_from_args

from ..defaults import DEFAULT_CLASS1_EPITOPE_LENGTHS

from .. import __version__
from .cached_predictor import (
    add_cached_predictor_args,
    cached_predictor_from_args,
    cached_predictor_in_use,
)
from .filtering import add_filter_args
from .help import HelpArgumentParser
from .rna import (
    add_expression_args,
    expression_data_from_args,
)
from .sequence import add_sequence_args
from .errors import add_error_args
from .outputs import add_output_args, validate_output_column_args
from .targets import (
    add_rna_and_external_args,
    add_variant_audit_args,
    has_target_space_input,
    mhc_source_optional,
    run_unified_target_pipeline,
    uses_unified_target_pipeline,
    validate_target_space_args,
)
from .references import (
    cta_filter_options,
    exclusion_options,
    has_builtin_exclusions,
    require_cta_species,
    require_release,
    source_options,
    validate_cta_options,
    validate_source_options,
)
from .protein_changes import (
    add_protein_change_args,
    genome_from_args,
    protein_change_effects_from_args,
)

LAZY_RUNTIME_IMPORTS = {
    "_class_of_allele": ("..alleles", "_class_of_allele"),
    "exclude_by": ("..inputs", "exclude_by"),
    "read_fasta": ("..inputs", "read_fasta"),
    "read_peptide_csv": ("..inputs", "read_peptide_csv"),
    "read_peptide_fasta": ("..inputs", "read_peptide_fasta"),
    "read_sequence_csv": ("..inputs", "read_sequence_csv"),
    "slice_regions": ("..inputs", "slice_regions"),
    "cta_sequences": ("..sources", "cta_sequences"),
    "ensembl_proteome": ("..sources", "ensembl_proteome"),
    "non_cta_sequences": ("..sources", "non_cta_sequences"),
    "sequences_from_gene_names": ("..sources", "sequences_from_gene_names"),
    "sequences_from_gene_ids": ("..sources", "sequences_from_gene_ids"),
    "sequences_from_transcript_ids": ("..sources", "sequences_from_transcript_ids"),
    "tissue_expressed_sequences": ("..sources", "tissue_expressed_sequences"),
    "SelfProteome": ("..self_proteome", "SelfProteome"),
    "TopiaryPredictor": ("..predictor", "TopiaryPredictor"),
    "Affinity": ("..ranking", "Affinity"),
    "BoolOp": ("..ranking", "BoolOp"),
    "KindAccessor": ("..ranking", "KindAccessor"),
    "Presentation": ("..ranking", "Presentation"),
    "kind_matches": ("..ranking", "kind_matches"),
    "parse": ("..ranking", "parse"),
    "resolve_qualified_kind": ("..ranking", "resolve_qualified_kind"),
}


def resolve_runtime_symbol(name):
    """Return a lazily imported runtime symbol, honoring module attribute overrides.

    Parameters
    ----------
    name : str
        Symbol name defined in :data:`LAZY_RUNTIME_IMPORTS`.

    Returns
    -------
    object
        Resolved attribute from the corresponding Topiary submodule (or any
        override patched onto ``topiary.cli.args``).
    """
    if name in globals():
        return globals()[name]
    if name in LAZY_RUNTIME_IMPORTS:
        module_name, attr_name = LAZY_RUNTIME_IMPORTS[name]
        module = import_module(module_name, package=__package__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __getattr__(name):
    """PEP 562: defer heavy runtime imports until execution or explicit access."""
    return resolve_runtime_symbol(name)


def __dir__():
    """Include lazily imported runtime symbols in interactive discovery."""
    return sorted(set(globals()) | set(LAZY_RUNTIME_IMPORTS))


def _add_direct_input_args(arg_parser):
    input_group = arg_parser.add_argument_group(
        title="Direct Inputs",
        description="Direct peptide, protein, gene, and CTA sequence inputs (bypass variant pipeline)",
    )
    input_group.add_argument(
        "--peptide-csv",
        default=None,
        help="CSV with 'peptide' column (optional: 'name'). "
             "Each peptide is scored as-is (no sliding window).",
    )
    input_group.add_argument(
        "--sequence-csv",
        default=None,
        help="CSV with 'sequence' column (optional: 'name'). "
             "Full-length proteins scanned with a sliding window.",
    )
    input_group.add_argument(
        "--fasta",
        default=None,
        help="FASTA of full-length protein sequences scanned with a "
             "sliding window. (For pre-defined peptide lists, use "
             "--peptide-fasta instead.)",
    )
    input_group.add_argument(
        "--peptide-fasta",
        default=None,
        help="FASTA where each entry is a single peptide scored as-is "
             "(no sliding window). (For full-length proteins, use "
             "--fasta instead.)",
    )
    input_group.add_argument(
        "--regions",
        default=None,
        nargs="+",
        help="Restrict prediction to regions of named protein sequences. "
             "Only applies to sequence inputs (--fasta, --sequence-csv, "
             "--gene-names, etc.), not peptide inputs. Sequences not "
             "listed are scanned in full. "
             "Format: NAME:START-END (0-indexed, half-open: START is "
             "included, END is excluded). "
             "E.g. --regions spike:319-541 nucleocapsid:0-50",
    )

    gene_selection_help = (
        "Prefers complete protein-coding translations, then standard amino acids, then length."
    )
    input_group.add_argument(
        "--gene-names",
        default=None,
        nargs="*",
        help="Gene names to predict (e.g. BRAF TP53 EGFR). " + gene_selection_help,
    )
    input_group.add_argument(
        "--gene-ids",
        default=None,
        nargs="*",
        help="Ensembl gene IDs to predict. " + gene_selection_help,
    )
    input_group.add_argument(
        "--transcript-ids",
        default=None,
        nargs="*",
        help="Ensembl transcript IDs to predict.",
    )
    input_group.add_argument(
        "--ensembl-proteome",
        default=False,
        action="store_true",
        help="Predict across Ensembl protein sequences in-process "
             "(for large multi-model / multi-allele sweeps, use 'topiary predict-proteome').",
    )
    input_group.add_argument(
        "--cta",
        default=False,
        action="store_true",
        help="Predict across CTA (cancer-testis antigen) proteins. "
             "Requires oncoref. " + gene_selection_help,
    )
    input_group.add_argument(
        "--cta-group",
        default=None,
        help="OncoRef candidate antigen group for --cta, --exclude-non-cta, "
             "and --nearest-self-ensembl (default: CTA). Accepts candidate sets "
             "such as CTA, CA, RA, CA|RA, sex-restricted sets (CTA-M, CTA-F, "
             "CTA-E, CTA-MF, CTA-P, RA-*), and origin codes (CTA-G, CTA-Dev, "
             "CTA-Pl, CTA-O, or composites like CTA-G+Dev).",
    )
    input_group.add_argument(
        "--cta-origin",
        default=None,
        help="OncoRef coarse biological-origin filter for --cta, "
             "--exclude-non-cta, and --nearest-self-ensembl (e.g. germline, "
             "embryo_fetal, placenta, sex_organ, or an exact composite code "
             "like CTA-Dev+Pl).",
    )
    input_group.add_argument(
        "--cta-exclude-origin",
        default=None,
        help="OncoRef coarse biological-origin exclusion (e.g. sex_organ or "
             "CTA-O).",
    )
    input_group.add_argument(
        "--cta-sex",
        choices=["male", "female"],
        default=None,
        help="Protect adult male or female reproductive and resting mammary "
             "organs via OncoRef host-context filtering.",
    )
    input_group.add_argument(
        "--cta-ectopic-only",
        default=False,
        action="store_true",
        help="Keep only OncoRef targets with confirmed ectopic tumor activation.",
    )
    input_group.add_argument(
        "--cta-replicated-only",
        default=False,
        action="store_true",
        help="Keep only OncoRef targets supported by at least 2 independent "
             "patients or tumor samples.",
    )
    input_group.add_argument(
        "--cta-mode",
        choices=["all", "loose", "standard", "strict"],
        default=None,
        help="OncoRef target-filter stringency preset (default: all).",
    )
    return input_group


def _add_self_proteome_args(arg_parser):
    group = arg_parser.add_argument_group(
        title="Self-Proteome Exclusion & Nearest-Self",
        description="Hard reference-proteome peptide exclusion and non-destructive nearest-self annotation (self_nearest_* columns)",
    )
    group.add_argument(
        "--exclude-fasta",
        default=None,
        nargs="*",
        help="FASTA file(s) of reference sequences to exclude against. "
             "Predicted peptides matching the reference are removed.",
    )
    group.add_argument(
        "--exclude-mode",
        choices=["substring", "exact"],
        default="substring",
        help="How to match against the exclusion set. "
             "'substring' (default): exclude if any reference k-mer "
             "appears inside the predicted peptide (e.g. an 8-mer from "
             "heart tissue inside a 9-mer CTA peptide → excluded). "
             "'exact': exclude only if the entire predicted peptide "
             "matches a reference k-mer at the same length.",
    )
    group.add_argument(
        "--exclude-ensembl",
        default=False,
        action="store_true",
        help="Exclude peptides found in the Ensembl proteome "
             "(default: the source species/release; human GRCh38 for unannotated inputs).",
    )
    group.add_argument(
        "--exclude-non-cta",
        default=False,
        action="store_true",
        help="Exclude peptides from non-CTA (cancer-testis antigen) proteins. "
             "Requires oncoref.",
    )
    group.add_argument(
        "--exclude-tissues",
        default=None,
        nargs="*",
        help="Exclude peptides from genes expressed in these tissues "
             "(e.g. heart_muscle lung brain). Human only. Requires pirlygenes.",
    )
    group.add_argument(
        "--exclude-species",
        help="Species for built-in exclusions, independent of antigen origin and MHC. "
             "Explicitly selecting it starts a separate reference context; pair it "
             "with --exclude-ensembl-release (required for non-human species).",
    )
    group.add_argument(
        "--exclude-ensembl-release", type=int,
        help="Ensembl release for built-in exclusions. Defaults to the source release "
             "unless --exclude-species selects an independent reference context.",
    )
    group.add_argument(
        "--nearest-self-oncoref",
        nargs="?",
        const="",
        default=None,
        metavar="BUNDLE",
        help="Annotate self_nearest_* columns using SelfProteome.from_oncoref_bundle(). "
             "Omit BUNDLE to use the packaged/cached default oncoref bundle, or pass "
             "a bundle path/ref.",
    )
    group.add_argument(
        "--nearest-self-fasta",
        default=None,
        nargs="+",
        metavar="FASTA",
        help="Annotate self_nearest_* columns against one or more reference protein FASTA files.",
    )
    group.add_argument(
        "--nearest-self-ensembl",
        default=False,
        action="store_true",
        help="Annotate self_nearest_* columns against the Ensembl non-CTA proteome "
             "(uses input/source species and release).",
    )
    group.add_argument(
        "--predict-self-nearest",
        default=False,
        action="store_true",
        help="Score each self_nearest_peptide at its row's allele to populate "
             "self_nearest_value/score/percentile_rank. Requires a --nearest-self-* source.",
    )
    return group


def _add_reference_and_translation_args(
    arg_parser,
    *,
    include_species: bool = True,
    include_variant_context: bool = True,
    include_protein_changes: bool = True,
    include_sequence_options: bool = True,
    include_target_translation: bool = True,
):
    group = arg_parser.add_argument_group(
        title="Reference, Phasing & Variant Translation",
        description="Species/release pinning, cis phasing, ncORF/splice/isoform translation, and mutation padding",
    )
    if include_species:
        group.add_argument(
            "--species",
            help="Species of the antigen sequence source, independent of MHC alleles "
                 "(default: human for direct inputs, actual annotation for variants). "
                 "Non-human built-in sources require --ensembl-release. For variants, "
                 "an explicit value must match their annotations.",
        )
        group.add_argument(
            "--ensembl-release",
            default=None,
            type=int,
            help=(
                "Source Ensembl release number. For variant inputs, an explicit value "
                "must match their annotations. Without it, direct human inputs use the release the "
                "installed pyensembl exposes as ensembl_grch38, whose data must "
                "already be installed; pass one to pin an analysis."
            ),
        )
    if include_protein_changes:
        add_protein_change_args(arg_parser, group=group)
    if include_variant_context:
        group.add_argument(
            "--phase-sample",
            default=None,
            help="Sample name in the input --vcf (or --phase-vcf) used to build "
                 "varcode.VCFPhaseResolver for cis-haplotype phasing.",
        )
        group.add_argument(
            "--phase-vcf",
            default=None,
            help="Optional separate phased VCF file for varcode.VCFPhaseResolver "
                 "(defaults to the somatic --vcf; requires --phase-sample).",
        )
        group.add_argument(
            "--annotate-noncanonical-coding",
            default=False,
            action="store_true",
            help="Enable complete-CDS coding consequence annotation for noncanonical "
                 "biotypes (e.g. NMD, IG/TR, polymorphic pseudogene) via varcode.",
        )
        group.add_argument(
            "--cryptic-splice",
            default=False,
            action="store_true",
            help="Enable cryptic splice-site prediction (including VCF INFO/SpliceAI "
                 "annotations composed with cis phasing) via varcode.CrypticSplicePolicy.",
        )
        group.add_argument(
            "--cryptic-splice-min-delta",
            type=float,
            default=None,
            help="Minimum SpliceAI delta score for --cryptic-splice (0..1, default "
                 "0.2 when --cryptic-splice is set; implies --cryptic-splice).",
        )
    if include_target_translation:
        add_nc_orf_catalog_arg(
            group, default=None,
            help_text="Catalog path for DNA or RNA ncORF translation. With --bam, omit to inherit "
                      "Isovar annotation, pass bundled to emit candidates or none to disable.",
        )
        group.add_argument(
            "--all-isoforms",
            action="store_true",
            default=False,
            help=(
                "Emit one fragment per distinct coding isoform protein window "
                "(deduplicated by mutant sequence/window) in DNA-only or "
                "--reference-fallback mode instead of selecting a single top transcript per variant."
            ),
        )
    if include_sequence_options:
        add_sequence_args(arg_parser, group=group)
    return group


class CommandLineError(ValueError):
    """The command line itself is malformed: flags missing or in conflict.

    argparse cannot express these checks, but they are the same kind of
    mistake it reports, so ``main`` reports them the same way: with the
    usage block and exit status 2. Everything else it catches (a missing
    file, an allele a predictor rejects, an unwritable output) exits 1
    without the usage block (#310). A ``ValueError`` subclass, so code
    calling these validators directly sees no change.
    """


MHC_SOURCE_ERROR = (
    "Must supply either --mhc-predictor (live predictor) or "
    "--mhc-cache-file / --mhc-cache-directory (cached predictions). "
    "Both are missing."
)

INPUT_SOURCE_ERROR = (
    "No input specified. Use one of: "
    "--peptide-csv, --sequence-csv, --fasta, --peptide-fasta, "
    "--gene-names, --gene-ids, --transcript-ids, --cta, "
    "--ensembl-proteome, --vcf, --maf, --variant, --json-variants, "
    "--protein-change"
)


_TOPIARY_EXTRA_CLI_PREDICTORS = frozenset({"mouse-class1-processing"})


def _extend_topiary_predictor_action(arg_parser):
    """Register Topiary composite predictors, condense the --predictor help wall, and hide deprecated upstream shims (#973)."""
    from argparse import ArgumentTypeError

    for action in arg_parser._actions:
        if any(opt in action.option_strings for opt in ("--mhc-epitope-lengths", "--mixmhcpred-python")):
            action.help = argparse.SUPPRESS
            continue
        if action.dest != "mhc_predictor":
            continue
        base_type = action.type
        base_completer = getattr(action, "completer", None)

        def _parse_with_topiary_predictors(value, _base=base_type):
            tokens = [s.strip().lower() for s in str(value).split(",") if s.strip()]
            if not tokens:
                return _base(value) if callable(_base) else []
            out = []
            for tok in tokens:
                if tok in _TOPIARY_EXTRA_CLI_PREDICTORS:
                    out.append(tok)
                elif callable(_base):
                    try:
                        out.extend(_base(tok))
                    except ArgumentTypeError as err:
                        raise ArgumentTypeError(
                            f"{err}, {', '.join(sorted(_TOPIARY_EXTRA_CLI_PREDICTORS))}"
                        ) from err
                else:
                    out.append(tok)
            return out

        action.type = _parse_with_topiary_predictors
        all_names: list[str] = []
        if isinstance(action.help, str) and "Available:" in action.help:
            prefix, avail = action.help.rsplit("Available:", 1)
            all_names = sorted(
                {s.strip() for s in avail.split(",") if s.strip()} | set(_TOPIARY_EXTRA_CLI_PREDICTORS)
            )
            common_candidates = (
                "mhcflurry", "mhcprime", "netmhcpan42", "bigmhc", "caphla",
                "hlapollo", "mixmhcpred", "netmhciipan43", "hlaiipred",
                "class1-presentation", "class1-processing", "pepsickle",
                "deeptap", "eramer", "weirdo", "random",
            )
            common_names = [name for name in common_candidates if name in all_names]
            action.help = (
                f"{prefix.strip()} Common: {', '.join(common_names)}. "
                f"Run 'topiary list-predictors' for all {len(all_names)} predictors."
            )
        setattr(action, "_all_predictors", tuple(all_names))
        if callable(base_completer):
            def _complete_with_topiary_predictors(prefix="", _base_c=base_completer, **kwargs):
                base_hits = list(_base_c(prefix=prefix, **kwargs))
                extra_hits = [
                    name for name in sorted(_TOPIARY_EXTRA_CLI_PREDICTORS)
                    if name.startswith(prefix)
                ]
                return sorted(set(base_hits) | set(extra_hits))

            setattr(action, "completer", _complete_with_topiary_predictors)


def _suppress_duplicate_varcode_flags(arg_parser):
    """Hide varcode's --skip-errors in --help since Topiary exposes --skip-variant-errors (still accepted if passed)."""
    for action in arg_parser._actions:
        if "--skip-errors" in action.option_strings:
            action.help = argparse.SUPPRESS


def available_cli_predictors(parser=None) -> tuple[str, ...]:
    """Return every predictor name accepted by ``--predictor`` without importing heavy ML libraries."""
    p = parser if parser is not None else arg_parser
    for action in p._actions:
        if action.dest == "mhc_predictor":
            cached = getattr(action, "_all_predictors", None)
            if cached:
                return tuple(cached)
    return ()


def format_predictor_catalog(names: tuple[str, ...] | list[str]) -> str:
    """Format available predictors into biologist-readable categories for ``topiary list-predictors``."""
    groups: dict[str, list[str]] = {
        "MHC Class I": [],
        "MHC Class II": [],
        "Antigen Processing & Composites": [],
        "Immunogenicity, Foreignness & PK": [],
        "Legacy & Version Aliases": [],
    }
    processing_set = {
        "class1-processing", "mouse-class1-processing", "mhcflurry-processing",
        "pepsickle", "deeptap", "eramer", "tap-smm", "tap-smm-human", "tap-smm-mouse",
        "netcleave", "netcleave-i", "netcleave-ii", "netchop",
    }
    immuno_pk_set = {
        "bigmhc-im", "calis", "cavaco", "deepimmuno", "prime", "tlimmuno2",
        "weirdo", "peptiverse", "peptiverse-cpp", "plifepred2", "random",
    }
    class2_active = {
        "netmhciipan43", "netmhciipan43-ba", "netmhciipan43-el",
        "hlaiipred", "mixmhc2pred", "prepibind", "prepibind-ms",
        "prepibind-ic50-500", "prepibind-ic50-1000",
    }
    class1_active = {
        "mhcflurry", "mhcflurry-affinity", "mhcprime", "class1-presentation",
        "netmhcpan42", "netmhcpan42-ba", "netmhcpan42-el", "netmhcstabpan",
        "bigmhc", "bigmhc-el", "caphla", "caphla-ba", "caphla-el",
        "hlapollo", "mixmhcpred",
    }
    for name in sorted(set(names)):
        if name in processing_set:
            groups["Antigen Processing & Composites"].append(name)
        elif name in immuno_pk_set:
            groups["Immunogenicity, Foreignness & PK"].append(name)
        elif name in class2_active:
            groups["MHC Class II"].append(name)
        elif name in class1_active:
            groups["MHC Class I"].append(name)
        else:
            groups["Legacy & Version Aliases"].append(name)

    lines = [f"Available Topiary predictors ({len(set(names))} total):"]
    for heading, items in groups.items():
        if items:
            lines.append(f"\n{heading} ({len(items)}):")
            lines.append("  " + ", ".join(items))
    return "\n".join(lines)


def _parse_proteasome_regime_or_weight(raw: str) -> tuple[str | None, float | None]:
    """Parse ``--proteasome-regime`` accepting a regime name or float weight in [0, 1]."""
    cleaned = str(raw).strip().lower()
    if cleaned in ("constitutive", "mixed", "immunoproteasome"):
        return cleaned, None
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --proteasome-regime {raw!r}; expected 'constitutive', 'mixed', "
            "'immunoproteasome', or a numeric weight in [0, 1]."
        ) from exc
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(
            f"--proteasome-regime numeric weight must be finite and in [0, 1], got {raw!r}."
        )
    return None, val


def _add_class1_processing_args(arg_parser):
    group = arg_parser.add_argument_group(
        title="Class I Processing Composite",
        description="Configure --predictor class1-processing (human) or mouse-class1-processing (murine)",
    )
    group.add_argument(
        "--class1-processing-mode",
        choices=["default", "mechanistic"],
        default=None,
        help=(
            "Recipe for --predictor class1-processing: 'default' (MHCflurry processing 0.6 + "
            "DeepTAP 0.4) or 'mechanistic' (human Pepsickle C-terminal cleavage 0.5 + DeepTAP 0.5)."
        ),
    )
    group.add_argument(
        "--class1-processing-weights",
        default=None,
        metavar="SPEC",
        help=(
            "Comma-separated component=weight overrides for --predictor class1-processing "
            "(for example 'mhcflurry_processing=0.7,deeptap=0.3' or 'pepsickle=0.5,deeptap=0.5')."
        ),
    )
    group.add_argument(
        "--class1-include-eramer",
        action="store_true",
        default=False,
        help="Also report human ERAMER trimming evidence alongside --predictor class1-processing.",
    )
    group.add_argument(
        "--class1-include-pepsickle",
        action="store_true",
        default=False,
        help="Also report human Pepsickle cleavage evidence alongside --predictor class1-processing.",
    )
    group.add_argument(
        "--proteasome-regime",
        default=None,
        metavar="{constitutive,mixed,immunoproteasome,0..1}",
        help=(
            "Constitutive vs. immunoproteasome cleavage blend for --predictor class1-processing "
            "with Pepsickle active: pass a named regime ('constitutive'=0.0, 'mixed'=0.5, "
            "'immunoproteasome'=1.0) or an explicit numeric weight in [0, 1]."
        ),
    )
    group.add_argument(
        "--apm-expression",
        default=None,
        metavar="PATH",
        help=(
            "Gene expression TPM table (Salmon/Kallisto/TSV/CSV) used to infer "
            "sample proteasome state (PSMB8/9/10 vs PSMB5/6/7) for "
            "--predictor class1-processing with Pepsickle active."
        ),
    )
    group.add_argument(
        "--apm-expression-source",
        choices=["bulk_tumor", "deconvolved_tumor", "cell_type_specific"],
        default=None,
        help=(
            "Provenance of --apm-expression (default 'bulk_tumor'; pass "
            "'deconvolved_tumor' or 'cell_type_specific' when immune admixture "
            "has already been separated)."
        ),
    )
    return group


def create_arg_parser(
    expression=True,
    mhc=True,
    variants=True,
    protein_changes=True,
    filters=True,
    sequence_options=True,
    error_options=True,
    output=True,
    direct_inputs=True,
):
    arg_parser = HelpArgumentParser(
        prog="topiary",
        usage=(
            "%(prog)s [OPTIONS]\n"
            "       %(prog)s {predict-proteome,list-predictors,list-columns} [OPTIONS]"
        ),
        description=(
            "Predict, filter, and rank MHC-presented peptides from variants, RNA, fusions, or sequences.\n\n"
            "Subcommands:\n"
            "  topiary predict-proteome ...  Whole-proteome / cell-line / multi-species scans (Parquet + runplz cloud DAG)\n"
            "  topiary list-predictors       List all available MHC and antigen-processing predictors\n"
            "  topiary list-columns          List available output columns"
        ),
        epilog=(
            "Examples:\n"
            "  topiary --predictor random --mhc-alleles HLA-A*02:01 --peptide-csv peptides.csv --output predictions.tsv\n"
            "  topiary --vcf tumor.vcf --bam tumor.bam --predictor mhcflurry --mhc-alleles HLA-A*02:01 --output neoantigens.tsv\n"
            "  topiary --mhc-cache-file predictions.tsv --peptide-csv peptides.csv\n"
            "  topiary predict-proteome --species human --ensembl-release 115 --allele-panels broad-human --output-dir ./archive\n\n"
            "Run 'topiary predict-proteome --help', 'topiary list-predictors', or 'topiary list-columns' for subcommand details."
        ),
    )
    arg_parser.add_argument(
        "--version",
        action="version",
        version=f"topiary {__version__}",
        help="Print the installed Topiary version and exit",
    )
    # 1. Genomic variants, germline, reference & translation options
    if variants:
        add_variant_args(arg_parser, include_germline=True)
        _suppress_duplicate_varcode_flags(arg_parser)
    if any((direct_inputs, variants, protein_changes, sequence_options)):
        _add_reference_and_translation_args(
            arg_parser,
            include_species=bool(direct_inputs),
            include_variant_context=bool(variants),
            include_protein_changes=bool(protein_changes),
            include_sequence_options=bool(sequence_options),
            include_target_translation=bool(direct_inputs),
        )
    # 2. RNA, fusions, external reports & direct sequence/CTA inputs
    if direct_inputs:
        add_rna_and_external_args(arg_parser)
        _add_direct_input_args(arg_parser)
    # 3. MHC predictors, Class I processing composite & cached predictions
    if mhc:
        add_mhc_args(arg_parser, predictor_required=False)
        _extend_topiary_predictor_action(arg_parser)
        _add_class1_processing_args(arg_parser)
        add_cached_predictor_args(arg_parser)
    # 4. Expression, self-proteome exclusion/nearest-self, filtering & ranking
    if expression:
        add_expression_args(arg_parser)
    if direct_inputs:
        _add_self_proteome_args(arg_parser)
    if filters:
        add_filter_args(arg_parser)
    # 5. Variant audit, translation initiation, output & error handling
    if direct_inputs:
        add_variant_audit_args(arg_parser)
    if output:
        out_group = add_output_args(arg_parser)
        if error_options:
            add_error_args(arg_parser, group=out_group)
    elif error_options:
        add_error_args(arg_parser)
    return arg_parser


# keeping global instance for backwards compatibility with existing code
arg_parser = create_arg_parser()


def _selection_policy_from_args(args):
    """Resolve and validate ``--selection-policy``, returning ``SelectionPolicy | None``."""
    spec = getattr(args, "selection_policy", None)
    if spec is None:
        return None
    conflicts = [
        flag
        for flag, present in (
            ("--filter-by", getattr(args, "filter_by", None) is not None),
            ("--sort-by", getattr(args, "sort_by", None) is not None),
            ("--ic50-cutoff", getattr(args, "ic50_cutoff", None) is not None),
            ("--percentile-cutoff", getattr(args, "percentile_cutoff", None) is not None),
            ("--presentation-cutoff", getattr(args, "presentation_cutoff", None) is not None),
            (
                "--sort-direction",
                getattr(args, "sort_direction", "auto") not in (None, "auto"),
            ),
        )
        if present
    ]
    if conflicts:
        raise CommandLineError(
            f"--selection-policy cannot be combined with: {', '.join(conflicts)}."
        )
    from ..selection_policy import load_selection_policy

    policy = load_selection_policy(spec)
    unsupported = []
    if policy.min_score is not None:
        unsupported.append("min_score")
    if policy.score_fill is not None:
        unsupported.append("score_fill")
    if policy.default_methods is not None:
        unsupported.append("default_methods")
    if policy.default_versions is not None:
        unsupported.append("default_versions")
    if policy.unknown != "exclude":
        unsupported.append(f"unknown={policy.unknown!r}")
    if any(c.applies_to is not None for c in policy.criteria):
        unsupported.append("scoped criteria (applies_to)")
    if any(term.ascending != policy.ascending for term in policy.ranking_by):
        unsupported.append("mixed ranking_by directions")
    if unsupported:
        raise ValueError(
            f"SelectionPolicy {policy.name!r} uses occurrence-evaluation setting(s) "
            f"not applied by single-pass CLI filtering/sorting ({', '.join(unsupported)}). "
            "Use topiary.evaluate_selection_policy(TopiaryResult(df), policy) instead."
        )
    return policy


def _build_filter_and_sort(args, *, selection_policy=None):
    """Build a (filter_by, sort_by, sort_direction) triple from CLI args.

    Returns ``(None, [], direction)`` when nothing is configured.
    """
    import operator as _op

    policy = selection_policy if selection_policy is not None else _selection_policy_from_args(args)
    if policy is not None:
        parse = resolve_runtime_symbol("parse")
        expanded = policy.expanded
        filter_by = (
            parse(expanded["filter_by"]["expression"])
            if expanded["filter_by"] is not None
            else None
        )
        sort_by = [
            parse(expanded["score_by"]["expression"]),
            *(parse(item["expression"]) for item in expanded["ranking_by"]),
        ]
        sort_direction = "asc" if policy.ascending else "desc"
        return filter_by, sort_by, sort_direction

    ranking_text = getattr(args, "filter_by", None)
    has_presentation = getattr(args, "presentation_cutoff", None) is not None
    has_sort_by = getattr(args, "sort_by", None) is not None
    sort_direction = getattr(args, "sort_direction", "auto")
    filter_logic = getattr(args, "filter_logic", "any")
    combine_op = _op.and_ if filter_logic == "all" else _op.or_

    filter_clauses = []
    if ranking_text:
        filter_clauses.append(resolve_runtime_symbol("parse")(ranking_text))
    else:
        if args.ic50_cutoff is not None:
            filter_clauses.append(
                resolve_runtime_symbol("Affinity").value <= args.ic50_cutoff
            )
        if args.percentile_cutoff is not None:
            filter_clauses.append(
                resolve_runtime_symbol("Affinity").rank <= args.percentile_cutoff
            )
        if has_presentation:
            filter_clauses.append(
                resolve_runtime_symbol("Presentation").rank <= args.presentation_cutoff
            )

    if not filter_clauses:
        filter_by = None
    elif len(filter_clauses) == 1:
        filter_by = filter_clauses[0]
    else:
        filter_by = resolve_runtime_symbol("BoolOp")(combine_op, filter_clauses)
        # Flatten same-op chains for a cleaner string form
        filter_by = _flatten_boolop(filter_by)

    sort_by = []
    if has_sort_by:
        for item in _split_top_level_commas(args.sort_by.strip()):
            sort_by.append(_parse_sort_expr(item))

    return filter_by, sort_by, sort_direction


def _flatten_boolop(node):
    """Flatten BoolOp(op, [BoolOp(op, [...]), ...]) into a single BoolOp."""
    bool_op_cls = resolve_runtime_symbol("BoolOp")
    if not isinstance(node, bool_op_cls):
        return node
    flat = []
    for c in node.children:
        if isinstance(c, bool_op_cls) and c.op is node.op:
            flat.extend(c.children)
        else:
            flat.append(c)
    return bool_op_cls(node.op, flat)


def _split_top_level_commas(text):
    """Split a comma-separated sort string on top-level commas only."""
    if not text:
        return []

    parts: list[str] = []
    current: list[str] = []
    paren_depth = 0
    bracket_depth = 0

    for ch in text:
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
        elif ch == "," and paren_depth == 0 and bracket_depth == 0:
            item = "".join(current).strip()
            if item:
                parts.append(item)
            current = []
            continue
        current.append(ch)

    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_sort_expr(text):
    """Parse one CLI --sort-by item.

    Bare kind names use the default sort field for that kind:
    affinity -> raw value (IC50), others -> normalized score.
    """
    text = text.strip()
    if not text:
        raise ValueError("Empty sort key in --sort-by")

    if _looks_like_plain_kind_name(text):
        kind, method = resolve_runtime_symbol("resolve_qualified_kind")(text)
        accessor = resolve_runtime_symbol("KindAccessor")(kind, method=method)
        if resolve_runtime_symbol("kind_matches")(
            kind, resolve_runtime_symbol("Affinity").kind
        ):
            return accessor.value
        return accessor.score

    return resolve_runtime_symbol("parse")(text)


def _looks_like_plain_kind_name(text):
    """Return True when *text* is a bare kind token like ba or mhcflurry_el."""
    if any(ch.isspace() for ch in text):
        return False
    if any(ch in text for ch in ".()[]+-*/"):
        return False
    try:
        resolve_runtime_symbol("resolve_qualified_kind")(text)
        return True
    except ValueError:
        return False


def _parse_regions(region_strings):
    """Parse --regions args like 'spike:319-541' into {name: [(start, end)]}."""
    if not region_strings:
        return None
    regions: dict[str, list[tuple[int, int]]] = {}
    for s in region_strings:
        if ":" not in s:
            raise ValueError(
                "Region must be NAME:START-END, got %r" % s
            )
        name, interval = s.rsplit(":", 1)
        if "-" not in interval:
            raise ValueError(
                "Region interval must be START-END, got %r" % interval
            )
        start_str, end_str = interval.split("-", 1)
        if not start_str or not end_str:
            raise ValueError(
                "Region coordinates cannot be empty, got %r" % s
            )
        try:
            start, end = int(start_str), int(end_str)
        except ValueError:
            raise ValueError(
                "Region coordinates must be integers, got %r" % s
            )
        if start >= end:
            raise ValueError(
                "Region start must be less than end, got %r" % s
            )
        regions.setdefault(name, []).append((start, end))
    return regions


_DIRECT_FILE_SOURCES = (
    ("peptide_csv", "read_peptide_csv", True),
    ("peptide_fasta", "read_peptide_fasta", True),
    ("sequence_csv", "read_sequence_csv", False),
    ("fasta", "read_fasta", False),
)

_DIRECT_ENSEMBL_SOURCES = (
    ("gene_names", "sequences_from_gene_names"),
    ("gene_ids", "sequences_from_gene_ids"),
    ("transcript_ids", "sequences_from_transcript_ids"),
)


def _load_direct_source(args, options):
    """Load the single selected direct peptide/protein source, or ``(None, None)``."""
    for attr, symbol, is_peptides in _DIRECT_FILE_SOURCES:
        path = getattr(args, attr, None)
        if path:
            return resolve_runtime_symbol(symbol)(path), is_peptides

    if getattr(args, "ensembl_proteome", False):
        return resolve_runtime_symbol("ensembl_proteome")(**options), False

    for attr, symbol in _DIRECT_ENSEMBL_SOURCES:
        values = getattr(args, attr, None)
        if values:
            return resolve_runtime_symbol(symbol)(values, **options), False

    if getattr(args, "cta", False):
        cta_loader = resolve_runtime_symbol("cta_sequences")
        cta_opts = cta_filter_options(args)
        if options["species"] == "homo_sapiens" and not cta_opts:
            return cta_loader(release=options["release"]), False
        if options["species"] != "homo_sapiens":
            cta_opts["species"] = options["species"]
        return cta_loader(release=options["release"], **cta_opts), False
    return None, None


def _get_direct_input(args):
    """Check for direct peptide/sequence inputs. Returns (dict, is_peptides) or (None, None)."""
    options = source_options(args)

    file_sources = [
        value for attr, _, _ in _DIRECT_FILE_SOURCES
        if (value := getattr(args, attr, None))
    ]
    use_cta = getattr(args, "cta", False)
    builtin_sources = [
        value for attr in (
            "ensembl_proteome", "gene_names", "gene_ids", "transcript_ids", "cta",
        )
        if (value := getattr(args, attr, None))
    ]

    if len(file_sources) + len(builtin_sources) > 1:
        raise ValueError(
            "Only one sequence source may be specified (file or built-in)"
        )
    if use_cta:
        require_cta_species(options, "--cta")
        require_release(options, "--ensembl-release")
    elif builtin_sources:
        require_release(options, "--ensembl-release")

    sequences, is_peptides = _load_direct_source(args, options)
    if sequences is None:
        return None, None

    # Apply region slicing (only meaningful for protein sequences, not peptides)
    region_strings = getattr(args, "regions", None)
    if not region_strings:
        return sequences, is_peptides
    if is_peptides:
        raise ValueError(
            "--regions cannot be used with peptide inputs "
            "(--peptide-csv, --peptide-fasta)"
        )
    regions = _parse_regions(region_strings)
    return resolve_runtime_symbol("slice_regions")(sequences, regions), is_peptides


def _validate_input_modes(args):
    """Reject incompatible combinations of direct and variant-style inputs."""
    non_cta_direct_flags = [
        getattr(args, "peptide_csv", None),
        getattr(args, "sequence_csv", None),
        getattr(args, "fasta", None),
        getattr(args, "peptide_fasta", None),
        getattr(args, "ensembl_proteome", False),
        getattr(args, "gene_names", None),
        getattr(args, "gene_ids", None),
        getattr(args, "transcript_ids", None),
    ]
    direct_input_flags = [*non_cta_direct_flags, getattr(args, "cta", False)]
    if not any(direct_input_flags):
        return

    incompatible_flags = []
    if getattr(args, "genome", None):
        incompatible_flags.append("--genome (use --species / --ensembl-release for direct inputs)")
    if getattr(args, "vcf", None):
        incompatible_flags.append("--vcf")
    if getattr(args, "maf", None):
        incompatible_flags.append("--maf")
    if getattr(args, "variant", None):
        incompatible_flags.append("--variant")
    if getattr(args, "json_variants", None):
        incompatible_flags.append("--json-variants")
    if getattr(args, "protein_change", None):
        incompatible_flags.append("--protein-change")
    if getattr(args, "gene_expression", None) and (
        not getattr(args, "cta", False) or any(non_cta_direct_flags)
    ):
        incompatible_flags.append("--gene-expression")
    if getattr(args, "transcript_expression", None):
        incompatible_flags.append("--transcript-expression")
    if getattr(args, "variant_expression", None):
        incompatible_flags.append("--variant-expression")
    if getattr(args, "germline_vcf", None):
        incompatible_flags.append("--germline-vcf")
    if getattr(args, "phase_sample", None):
        incompatible_flags.append("--phase-sample")
    if getattr(args, "phase_vcf", None):
        incompatible_flags.append("--phase-vcf")
    if getattr(args, "annotate_noncanonical_coding", False):
        incompatible_flags.append("--annotate-noncanonical-coding")
    if getattr(args, "cryptic_splice", False):
        incompatible_flags.append("--cryptic-splice")
    if getattr(args, "cryptic_splice_min_delta", None) is not None:
        incompatible_flags.append("--cryptic-splice-min-delta")
    if getattr(args, "input_isovar", None):
        incompatible_flags.append("--input-isovar")
    if getattr(args, "external_input", None):
        incompatible_flags.append("--external-input")
    if getattr(args, "fusions", None):
        incompatible_flags.append("--fusions")
    if getattr(args, "bam", None):
        incompatible_flags.append("--bam")
    if getattr(args, "cram_reference", None):
        incompatible_flags.append("--cram-reference")
    if getattr(args, "nc_orf_catalog", None):
        incompatible_flags.append("--nc-orf-catalog")
    if getattr(args, "all_isoforms", False):
        incompatible_flags.append("--all-isoforms")

    if incompatible_flags:
        raise CommandLineError(
            "Direct sequence inputs can't be combined with variant/RNA inputs: %s"
            % ", ".join(incompatible_flags)
        )


def _validate_variant_context_args(args):
    if not getattr(args, "germline_vcf", None):
        if getattr(args, "germline_window_bp", None) is not None:
            raise CommandLineError("--germline-window-bp requires --germline-vcf.")
        if getattr(args, "germline_overlap", DEFAULT_GERMLINE_OVERLAP) != DEFAULT_GERMLINE_OVERLAP:
            raise CommandLineError("--germline-overlap requires --germline-vcf.")
    phase_sample = getattr(args, "phase_sample", None)
    phase_vcf = getattr(args, "phase_vcf", None)
    if phase_vcf and not phase_sample:
        raise CommandLineError("--phase-vcf requires --phase-sample.")
    if phase_sample and not (getattr(args, "vcf", None) or phase_vcf):
        raise CommandLineError("--phase-sample requires --vcf or --phase-vcf.")
    min_delta = getattr(args, "cryptic_splice_min_delta", None)
    if min_delta is not None and not (0.0 <= min_delta <= 1.0):
        raise CommandLineError(
            f"--cryptic-splice-min-delta must be between 0 and 1, got {min_delta}."
        )


def _validate_nearest_self_args(args):
    sources = [
        flag
        for flag, enabled in (
            ("--nearest-self-oncoref", getattr(args, "nearest_self_oncoref", None) is not None),
            ("--nearest-self-fasta", bool(getattr(args, "nearest_self_fasta", None))),
            ("--nearest-self-ensembl", bool(getattr(args, "nearest_self_ensembl", False))),
        )
        if enabled
    ]
    if len(sources) > 1:
        raise CommandLineError(
            "Specify at most one nearest-self source; got: " + ", ".join(sources)
        )
    if getattr(args, "predict_self_nearest", False) and not sources:
        raise CommandLineError(
            "--predict-self-nearest requires --nearest-self-oncoref, "
            "--nearest-self-fasta, or --nearest-self-ensembl."
        )


def _peptide_lengths_for_models(models):
    model_list = models if isinstance(models, (list, tuple)) else [models]
    lengths: set[int] = set()
    for model in model_list:
        vals = getattr(model, "default_peptide_lengths", None)
        if vals:
            lengths.update(int(x) for x in vals)
    return tuple(sorted(lengths)) if lengths else DEFAULT_CLASS1_EPITOPE_LENGTHS


def _build_self_proteome(args, models, genomes):
    nearest_oncoref = getattr(args, "nearest_self_oncoref", None)
    nearest_fasta = getattr(args, "nearest_self_fasta", None)
    nearest_ensembl = getattr(args, "nearest_self_ensembl", False)
    if nearest_oncoref is None and not nearest_fasta and not nearest_ensembl:
        return None

    SelfProteome = resolve_runtime_symbol("SelfProteome")
    peptide_lengths = _peptide_lengths_for_models(models)

    if nearest_oncoref is not None:
        bundle = nearest_oncoref or None
        return SelfProteome.from_oncoref_bundle(bundle, peptide_lengths=peptide_lengths)

    if nearest_fasta:
        if len(nearest_fasta) == 1:
            return SelfProteome.from_fasta(
                nearest_fasta[0], peptide_lengths=peptide_lengths,
            )
        read_fasta = resolve_runtime_symbol("read_fasta")
        combined = {}
        for idx, path in enumerate(nearest_fasta):
            for name, seq in read_fasta(path).items():
                key = name if name not in combined else f"{Path(path).stem}_{idx}:{name}"
                combined[key] = seq
        version = "fasta:" + ",".join(Path(p).name for p in nearest_fasta)
        return SelfProteome.from_sequences(
            combined,
            peptide_lengths=peptide_lengths,
            reference_version=version,
        )

    opts = source_options(args)
    if genomes:
        from .references import _genome_species

        species_names = {_genome_species(g) for g in genomes}
        if len(species_names) == 1:
            opts["species"] = species_names.pop()
            if opts["release"] is None:
                releases = {getattr(g, "release", None) for g in genomes}
                if len(releases) == 1:
                    rel = releases.pop()
                    if isinstance(rel, int) and not isinstance(rel, bool):
                        opts["release"] = rel
    require_release(opts, "--ensembl-release")
    cta_opts = cta_filter_options(args)
    ensembl_kwargs: dict[str, Any] = {
        "species": opts["species"],
        "release": opts["release"],
        "peptide_lengths": peptide_lengths,
    }
    if cta_opts:
        if "group" in cta_opts:
            ensembl_kwargs["cta_group"] = cta_opts.pop("group")
        if cta_opts:
            ensembl_kwargs["cta_filters"] = cta_opts
    return SelfProteome.from_ensembl(**ensembl_kwargs)


def _build_variant_context(args, variants):
    germline_vcf = getattr(args, "germline_vcf", None)
    phase_sample = getattr(args, "phase_sample", None)
    phase_vcf = getattr(args, "phase_vcf", None)
    annotate_noncanonical = bool(getattr(args, "annotate_noncanonical_coding", False))
    cryptic_splice = bool(getattr(args, "cryptic_splice", False))
    min_delta = getattr(args, "cryptic_splice_min_delta", None)

    germline = None
    phase_resolver = None
    cryptic_splice_policy = None

    if germline_vcf or phase_sample or cryptic_splice or min_delta is not None:
        from varcode import CrypticSplicePolicy, VCFPhaseResolver, load_vcf
        from varcode.cli import germline_context_from_args

        ref_genome = None
        if variants is not None and len(variants) > 0:
            ref_genome = getattr(variants[0], "genome", None)
        elif getattr(args, "genome", None) is not None:
            ref_genome = genome_from_args(args)

        if germline_vcf:
            germline = germline_context_from_args(
                args, genome=ref_genome, somatic_variants=variants,
            )

        if phase_sample:
            phase_vc = load_vcf(phase_vcf, genome=ref_genome) if phase_vcf else variants
            phase_resolver = VCFPhaseResolver(phase_vc, sample=phase_sample)

        if cryptic_splice or min_delta is not None:
            cryptic_splice_policy = CrypticSplicePolicy(
                min_splice_delta=0.2 if min_delta is None else min_delta,
            )

    return dict(
        germline=germline,
        phase_resolver=phase_resolver,
        annotate_noncanonical_coding=annotate_noncanonical,
        cryptic_splice_policy=cryptic_splice_policy,
    )


def _has_prediction_input(args):
    return any([
        getattr(args, "peptide_csv", None),
        getattr(args, "sequence_csv", None),
        getattr(args, "fasta", None),
        getattr(args, "peptide_fasta", None),
        getattr(args, "gene_names", None),
        getattr(args, "gene_ids", None),
        getattr(args, "transcript_ids", None),
        getattr(args, "cta", False),
        getattr(args, "ensembl_proteome", False),
        getattr(args, "vcf", None),
        getattr(args, "maf", None),
        getattr(args, "variant", None),
        getattr(args, "json_variants", None),
        getattr(args, "protein_change", None),
        has_target_space_input(args),
    ])


def _validate_required_prediction_args(args):
    if cached_predictor_in_use(args) and getattr(args, "mhc_predictor", None):
        # The Cached Predictions group already documents these as
        # mutually exclusive ("the cache supplies predictions"), but
        # passing both ran the cache and ignored --mhc-predictor without
        # a word -- so a command naming mhcflurry got NetMHCpan rows from
        # the file (#321). Say so instead of picking one silently.
        raise CommandLineError(
            "--mhc-predictor and --mhc-cache-file / --mhc-cache-directory "
            "are mutually exclusive: a cache supplies predictions instead "
            "of running a predictor. Drop --mhc-predictor to score from "
            "the cache, or drop the cache flags to run the predictor."
        )
    missing = []
    if (
        not cached_predictor_in_use(args)
        and not getattr(args, "mhc_predictor", None)
        and not mhc_source_optional(args)
    ):
        missing.append(MHC_SOURCE_ERROR)
    if not _has_prediction_input(args):
        missing.append(INPUT_SOURCE_ERROR)

    if len(missing) > 1:
        raise CommandLineError(
            "No prediction request specified.\n\n" + "\n\n".join(missing)
        )
    if missing:
        raise CommandLineError(missing[0])


_CLASS1_ONLY_MHCFLURRY_PREDICTORS = frozenset({"mhcflurry", "mhcflurry-affinity", "class1-presentation"})


def _iter_cli_strings(value):
    """Yield flattened string items from argparse string, list, or nested-list values."""
    if not value:
        return
    if isinstance(value, str):
        yield value
        return
    for item in value:
        yield from _iter_cli_strings(item)


def _raw_cli_alleles(args):
    """Return user-supplied allele strings before mhctools normalizes them."""
    raw_tokens = []
    for item in _iter_cli_strings(getattr(args, "mhc_alleles", None)):
        for token in re.split(r"[\s,]+", item.strip()):
            if token:
                raw_tokens.append(token)
    alleles_file = getattr(args, "mhc_alleles_file", None)
    if alleles_file:
        for line in Path(alleles_file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            for token in re.split(r"[\s,]+", line):
                if token:
                    raw_tokens.append(token)
    return raw_tokens


def _cli_predictor_names(args):
    """Return normalized predictor names requested via ``--mhc-predictor``."""
    names = []
    for item in _iter_cli_strings(getattr(args, "mhc_predictor", None)):
        for part in item.split(","):
            part = part.strip().lower()
            if part:
                names.append(part)
    return names


def _class1_processing_kwargs_from_args(args, names):
    """Validate and resolve CLI options for ``class1-processing`` / ``mouse-class1-processing``."""
    mode = getattr(args, "class1_processing_mode", None)
    weights_spec = getattr(args, "class1_processing_weights", None)
    include_eramer = bool(getattr(args, "class1_include_eramer", False))
    include_pepsickle = bool(getattr(args, "class1_include_pepsickle", False))
    raw_proteasome_regime = getattr(args, "proteasome_regime", None)
    apm_expression = getattr(args, "apm_expression", None)
    apm_source = getattr(args, "apm_expression_source", None)

    if apm_source is not None and apm_expression is None:
        raise ValueError("--apm-expression-source requires --apm-expression.")

    proteasome_flags = [
        flag
        for flag, present in (
            ("--proteasome-regime", raw_proteasome_regime is not None),
            ("--apm-expression", apm_expression is not None),
        )
        if present
    ]
    if len(proteasome_flags) > 1:
        raise ValueError(
            f"Specify at most one proteasome conditioning source; got {', '.join(proteasome_flags)}."
        )

    human_only_used = [
        flag
        for flag, present in (
            ("--class1-processing-mode", mode is not None),
            ("--class1-include-eramer", include_eramer),
            ("--class1-include-pepsickle", include_pepsickle),
        )
        if present
    ]
    shared_used = [
        flag
        for flag, present in (
            ("--class1-processing-weights", weights_spec is not None),
            ("--proteasome-regime", raw_proteasome_regime is not None),
            ("--apm-expression", apm_expression is not None),
        )
        if present
    ]
    used = [*human_only_used, *shared_used]
    if not used:
        return {}, {}

    has_human = "class1-processing" in names
    has_mouse = "mouse-class1-processing" in names
    if human_only_used and not has_human:
        raise ValueError(f"{', '.join(human_only_used)} require --predictor class1-processing.")
    if not has_human and not has_mouse:
        raise ValueError(
            f"{', '.join(used)} require --predictor class1-processing or mouse-class1-processing."
        )
    if has_human and has_mouse and shared_used:
        raise ValueError(
            f"{', '.join(shared_used)} cannot be shared when both class1-processing and "
            "mouse-class1-processing are selected."
        )

    proteasome_regime = None
    immuno_weight = None
    if raw_proteasome_regime is not None:
        proteasome_regime, immuno_weight = _parse_proteasome_regime_or_weight(raw_proteasome_regime)

    from ..apm_conditioning import infer_proteasome_state

    def _resolve_proteasome(*, species: str):
        if proteasome_regime is not None:
            return infer_proteasome_state(regime=proteasome_regime, species=species)
        if immuno_weight is not None:
            return infer_proteasome_state(
                immunoproteasome_weight=immuno_weight,
                species=species,
            )
        if apm_expression is not None:
            from ..rna.proxy_expression import load_bulk_gene_expression

            lookup = load_bulk_gene_expression(apm_expression)
            return infer_proteasome_state(
                lookup,
                expression_source=apm_source or "bulk_tumor",
                species=species,
            )
        return None

    human_kwargs: dict[str, Any] = {}
    mouse_kwargs: dict[str, Any] = {}
    if has_human:
        from ..class1_processing import parse_processing_weights

        if mode is not None:
            human_kwargs["mode"] = mode
        if weights_spec is not None:
            human_kwargs["weights"] = parse_processing_weights(weights_spec)
        if include_eramer:
            human_kwargs["include_eramer"] = True
        if include_pepsickle:
            human_kwargs["include_pepsickle"] = True
        pstate = _resolve_proteasome(species="human")
        if pstate is not None:
            human_kwargs["proteasome_state"] = pstate
    elif has_mouse:
        from ..mouse_class1_processing import mouse_processing_weights

        if weights_spec is not None:
            mouse_kwargs["weights"] = mouse_processing_weights(weights_spec)
        pstate = _resolve_proteasome(species="mouse")
        if pstate is not None:
            mouse_kwargs["proteasome_state"] = pstate
    return human_kwargs, mouse_kwargs


def predictors_from_args(args):
    """Resolve Topiary composites in request order alongside MHCTools predictors.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed prediction options, including alleles and scan lengths.

    Returns
    -------
    list
        Configured predictor instances. Standalone models use MHCTools'
        own option and component validation.
    """
    from copy import copy

    names = _cli_predictor_names(args)
    class1_kwargs, mouse_class1_kwargs = _class1_processing_kwargs_from_args(args, names)
    recipes = {"class1-presentation", "class1-processing", "mouse-class1-processing"}
    if not recipes.intersection(names):
        return mhctools_predictors_from_args(args)
    from ..class1_processing import Class1Processing
    from ..class1_presentation import Class1Presentation
    from ..mouse_class1_processing import MouseClass1Processing

    options = copy(args)
    options.mhc_predictor = [[name] for name in names if name not in recipes]
    models_path = getattr(args, "mhc_predictor_models_path", None)
    if "class1-presentation" in names and models_path == "":
        raise ValueError("--predictor-models-path requires a nonempty path")
    if "class1-presentation" in names and not set(names).intersection({"mhcflurry", "mhcflurry-affinity", "weirdo", "netcleave-i", "netcleave-ii"}):
        options.mhc_predictor_models_path = None
    if options.mhc_predictor:
        others = iter(mhctools_predictors_from_args(options))
    else:
        if any(getattr(options, key, None) is not None for key in
               ("mhc_predictor_path", "mhc_predictor_models_path", "mixmhcpred_python")):
            raise ValueError("Selected class I predictors do not accept the supplied model or executable path")
        others = iter(())
    lengths = args.mhc_peptide_lengths or args.mhc_epitope_lengths or DEFAULT_CLASS1_EPITOPE_LENGTHS
    models = []
    for name in names:
        if name == "class1-processing":
            models.append(Class1Processing(default_peptide_lengths=lengths, **class1_kwargs))
        elif name == "mouse-class1-processing":
            models.append(
                MouseClass1Processing(default_peptide_lengths=lengths, **mouse_class1_kwargs)
            )
        elif name == "class1-presentation":
            models.append(Class1Presentation(mhc_alleles_from_args(args), default_peptide_lengths=lengths,
                                             models_path=models_path))
        else:
            models.append(next(others))
    return models


def _validate_predictor_alleles(args):
    """Reject class II alleles for class-I-only predictors and non-human alleles for human-calibrated composites (#574)."""
    names = _cli_predictor_names(args)
    raw_alleles = _raw_cli_alleles(args)
    predictors = [
        name for name in names
        if name in _CLASS1_ONLY_MHCFLURRY_PREDICTORS
    ]
    if predictors:
        class_of_allele = resolve_runtime_symbol("_class_of_allele")
        class2 = [allele for allele in raw_alleles if class_of_allele(allele) == "II"]
        if class2:
            predictor_label = predictors[0]
            noun = "allele" if len(class2) == 1 else "alleles"
            raise ValueError(
                f"{predictor_label} predicts class I only; unsupported class II "
                f"{noun}: {', '.join(class2)}"
            )
    human_composites = [name for name in names if name in ("class1-presentation", "class1-processing")]
    if human_composites and raw_alleles:
        from ..alleles import non_human_alleles

        non_human = non_human_alleles(raw_alleles)
        if non_human:
            formatted = ", ".join(f"{allele} ({sp})" for allele, sp in non_human)
            raise ValueError(
                f"{human_composites[0]} uses human-trained TAP/processing models and fixed "
                f"human reference calibrations; unsupported non-human allele(s): {formatted}. "
                "Use species-appropriate MHC predictors (such as NetMHCpan or MHCflurry "
                "affinity) directly instead."
            )
    if raw_alleles:
        from ..alleles import alleles_incompatible_with_species

        tap_species_specs = (
            (("tap-smm", "tap-smm-human"), "Homo sapiens"),
            (("tap-smm-mouse", "mouse-class1-processing"), "Mus musculus"),
        )
        for cli_names, expected_species in tap_species_specs:
            matched = [name for name in names if name in cli_names]
            if not matched:
                continue
            incompatible = alleles_incompatible_with_species(raw_alleles, expected_species)
            if incompatible:
                formatted = ", ".join(f"{allele} ({sp})" for allele, sp in incompatible)
                raise ValueError(
                    f"{matched[0]} models {expected_species} TAP transport "
                    "(human and murine TAP have incompatible C-terminal specificities); "
                    f"incompatible MHC allele(s): {formatted}. "
                    "Use tap-smm-human for human hosts or tap-smm-mouse for murine hosts."
                )


def predict_epitopes_from_args(args):
    """
    Returns an epitope collection from the given commandline arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed commandline arguments for Topiary
    """
    _validate_required_prediction_args(args)
    cache_misses: list[Any] = []
    report_cache_misses = bool(getattr(args, "cache_miss_report", None))
    reference_options = None
    variant_report = None
    variants = None

    def finish(df):
        df = _apply_exclusion(df, args, reference_options=reference_options)
        if variant_report is not None and getattr(args, "output_variants", None):
            variant_report.retain_source_records(
                vcf=args.vcf, maf=args.maf,
                genome=variants[0].genome if variants else args.genome,
                only_passing=not args.include_filtered,
                phase_sample=None if getattr(args, "phase_vcf", None) else getattr(args, "phase_sample", None),
            )
            variant_report.write(args.output_variants, exon_path=args.output_variant_exons)
        if report_cache_misses:
            df.attrs["topiary_cache_misses"] = cache_misses
        return df

    # Read inputs and parse expressions before building predictors, which
    # can take seconds: a missing file or a bad --filter-by fails at once (#310).
    selection_policy = _selection_policy_from_args(args)
    filter_by, sort_by, sort_direction = _build_filter_and_sort(
        args, selection_policy=selection_policy
    )
    _validate_input_modes(args)
    _validate_variant_context_args(args)
    _validate_nearest_self_args(args)
    validate_cta_options(args)
    validate_target_space_args(args)
    unified_mode = uses_unified_target_pipeline(args)
    if getattr(args, "output_effects_json", None) and not (
        cached_predictor_in_use(args) or getattr(args, "mhc_predictor", None)
    ):
        unified_mode = True
    scorers = ()
    init_mode = getattr(args, "translation_initiation", None)
    if init_mode == "titer":
        from ..initiation import _orfdata_translation_initiation_module

        titer_site_scorer = _orfdata_translation_initiation_module().titer_site_scorer
        scorers = (titer_site_scorer(),)
    assess_initiation = init_mode is not None
    if getattr(args, "output_variants", None) or assess_initiation or scorers:
        from ..variant_report import VariantReport

        variant_report = VariantReport(
            sample_name=getattr(args, "sample_name", None),
            compare_transcript_products=getattr(args, "compare_transcript_products", False),
            assess_initiation=assess_initiation, initiation_scorers=scorers,
        )
        # Observe the original prediction path, including expression-based
        # transcript selection. Only a standalone export needs a new route.
        if not cached_predictor_in_use(args) and not getattr(args, "mhc_predictor", None):
            unified_mode = True
            # Standalone comparisons have no predictor to supply lengths.
            # Keep the fragment padding independent of this report option.
            variant_report.peptide_lengths = (getattr(args, "mhc_peptide_lengths", None)
                                              or getattr(args, "mhc_epitope_lengths", None))
    direct_input, is_peptides = (
        (None, None)
        if (getattr(args, "input_isovar", None) or getattr(args, "external_input", None)
            or getattr(args, "fusions", None)
            or (unified_mode and getattr(args, "cta", False)))
        else _get_direct_input(args)
    )
    protein_change_effects = None
    expr_data = None
    has_genomic = any(
        getattr(args, name, None) for name in ("vcf", "maf", "variant", "json_variants")
    )
    if direct_input is None and not (unified_mode and getattr(args, "cta", False)):
        if not has_target_space_input(args):
            _require_variant_input(args)
        if getattr(args, "protein_change", None) and not (
            getattr(args, "input_isovar", None) or getattr(args, "external_input", None)
        ):
            protein_change_effects = protein_change_effects_from_args(args)
        if has_genomic:
            variant_args = args
            if (getattr(args, "genome", None) is None
                    and getattr(args, "ensembl_release", None) is not None):
                from copy import copy
                from ..sources import ensembl_genome
                variant_args = copy(args)
                variant_args.genome = ensembl_genome(**source_options(args))
            variants = variant_collection_from_args(variant_args)
    if not unified_mode:
        if direct_input is None:
            expr_data = expression_data_from_args(args)
    elif getattr(args, "transcript_expression", None) or getattr(args, "variant_expression", None):
        from copy import copy
        non_gene_args = copy(args)
        non_gene_args.gene_expression = []
        expr_data = expression_data_from_args(non_gene_args)

    # Validate output column flags and predictor/allele compatibility before
    # loading heavy models or running predictions (#574).
    validate_output_column_args(
        args,
        is_variant=(direct_input is None),
        expression_data=expr_data,
        allow_extra_columns=cached_predictor_in_use(args) or unified_mode,
    )

    # Read actual loaded annotations: --genome can be ignored by MAF, and VCF /
    # JSON can supply their own references. None of this consults MHC alleles.
    genomes: list[Any] = []
    if (has_builtin_exclusions(args)
            or getattr(args, "nearest_self_ensembl", False)
            or getattr(args, "species", None) is not None
            or getattr(args, "ensembl_release", None) is not None):
        if variants is not None:
            genomes.extend(variant.genome for variant in variants)
        if getattr(args, "protein_change", None):
            genomes.append(genome_from_args(args))
        elif direct_input is None and not genomes and getattr(args, "genome", None):
            genomes.append(genome_from_args(args))
    validate_source_options(args, genomes)
    reference_options = exclusion_options(args, genomes)

    has_mhc_source = cached_predictor_in_use(args) or bool(getattr(args, "mhc_predictor", None))
    predictor = None
    raise_on_error = False if args.skip_variant_errors else collection_raise_on_error_from_args(args)
    host_species_inputs: list[Any] = []
    if getattr(args, "species", None) is not None:
        host_species_inputs.append(args.species)
    if variants is not None:
        host_species_inputs.extend(
            variant.genome.species
            for variant in variants
            if getattr(getattr(variant, "genome", None), "species", None) is not None
        )
    if getattr(args, "protein_change", None):
        host_species_inputs.append(genome_from_args(args).species)
    elif direct_input is None and not host_species_inputs and getattr(args, "genome", None):
        host_species_inputs.append(genome_from_args(args).species)

    if has_mhc_source:
        if cached_predictor_in_use(args):
            _class1_processing_kwargs_from_args(args, [])
            models = cached_predictor_from_args(args)
        else:
            _validate_predictor_alleles(args)
            models = predictors_from_args(args)
        if host_species_inputs:
            from ..class1_processing import check_predictor_species

            check_predictor_species(models, alleles=_raw_cli_alleles(args), species=host_species_inputs)
        if selection_policy is not None:
            from ..alleles import alleles_incompatible_with_species
            from ..class1_processing import (
                SpeciesMismatchWarning,
                _incompatible_host_species,
                _resolve_host_species_entries,
            )
            from ..selection_policy import policy_species_only_methods
            import warnings

            species_methods = policy_species_only_methods(selection_policy)
            if species_methods:
                cli_alleles = _raw_cli_alleles(args)
                host_entries = _resolve_host_species_entries(host_species_inputs)
                for expected_species, methods in species_methods.items():
                    bad_a = alleles_incompatible_with_species(cli_alleles, expected_species)
                    bad_sp = _incompatible_host_species(host_entries, expected_species)
                    if bad_a or bad_sp:
                        parts = []
                        if bad_a:
                            label = (
                                "non-human MHC allele(s)"
                                if expected_species == "Homo sapiens"
                                else "incompatible MHC allele(s)"
                            )
                            parts.append(
                                f"{label}: " + ", ".join(f"{a} ({sp})" for a, sp in bad_a)
                            )
                        if bad_sp:
                            label = (
                                "non-human host species"
                                if expected_species == "Homo sapiens"
                                else "incompatible host species"
                            )
                            parts.append(f"{label}: " + ", ".join(bad_sp))
                        if expected_species == "Homo sapiens":
                            warnings.warn(
                                f"--selection-policy {selection_policy.name!r} references human-trained "
                                f"processing/TAP/ERAP method(s) ({', '.join(methods)}) with "
                                + "; ".join(parts)
                                + ".",
                                SpeciesMismatchWarning,
                                stacklevel=2,
                            )
                        else:
                            warnings.warn(
                                f"--selection-policy {selection_policy.name!r} references "
                                f"{expected_species}-specific processing/TAP method(s) "
                                f"({', '.join(methods)}) with "
                                + "; ".join(parts)
                                + ".",
                                SpeciesMismatchWarning,
                                stacklevel=2,
                            )

        self_proteome = _build_self_proteome(args, models, genomes)
        predictor = resolve_runtime_symbol("TopiaryPredictor")(
            models=models,
            padding_around_mutation=args.padding_around_mutation,
            filter_by=filter_by,
            sort_by=sort_by,
            sort_direction=sort_direction,
            only_novel_epitopes=args.only_novel_epitopes,
            raise_on_error=raise_on_error,
            protein_x_policy=getattr(args, "protein_x_policy", "skip"),
            self_proteome=self_proteome,
            predict_self_nearest=getattr(args, "predict_self_nearest", False),
            predict_wt=getattr(args, "predict_wt", False),
            cache_miss_handler=cache_misses.append if report_cache_misses else None,
        )

    variant_ctx = _build_variant_context(args, variants) if variants is not None else {}
    if getattr(args, "output_effects_json", None):
        variant_ctx["output_effects_json"] = args.output_effects_json
    if variant_report is not None:
        baseline = variant_ctx.get("germline")
        if variant_report.compare_transcript_products and baseline is not None and variants:
            from varcode import GermlineContext

            # Use the same scope as Varcode's translation baseline, before
            # excluding overlaps. Keep repeated and structural calls.
            variant_report.patient_germline = GermlineContext.from_germline_vcf(
                baseline.metadata["source_paths"], genome=variants[0].genome,
                somatic_variants=variants, window_bp=baseline.metadata.get("window_bp"),
                only_passing=not args.include_filtered, parse_structural_variants=True,
                distinct=False, metadata=baseline.metadata,
            )
        if (
            getattr(args, "output_variants", None)
            and getattr(args, "germline_vcf", None)
            and variants is not None
        ):
            from ..normal_dna import DEFAULT_COMPARISON_FLANK, DEFAULT_MAX_BASES, load_normal_dna_calls

            # Automatically compare calls against matched-normal DNA whenever
            # --germline-vcf and --output-variants are both supplied (#973).
            # Neither the annotation baseline nor the patient transcript
            # comparison retains reference calls and uncalled alleles.
            scope = getattr(args, "germline_window_bp", None)
            variant_report.normal_dna = load_normal_dna_calls(
                args.germline_vcf,
                near_variants=[v for v in variants if v.end - v.start + 1 <= DEFAULT_MAX_BASES],
                window_bp=(DEFAULT_COMPARISON_FLANK if scope in (None, "all")
                           else min(int(scope), DEFAULT_COMPARISON_FLANK)),
                sample=baseline.sample if baseline is not None else None,
                only_passing=not args.include_filtered,
            )
        variant_ctx["variant_report"] = variant_report
    if unified_mode:
        df = run_unified_target_pipeline(
            args,
            predictor=predictor,
            filter_by=filter_by,
            sort_by=sort_by,
            sort_direction=sort_direction,
            variants=variants,
            protein_change_effects=protein_change_effects,
            variant_ctx={**variant_ctx, "raise_on_error": raise_on_error},
            direct_input=direct_input,
            is_peptides=is_peptides,
            expression_data=expr_data,
            host_species_inputs=host_species_inputs,
        )
        return finish(df)

    assert predictor is not None

    if direct_input is not None:
        if not direct_input:
            logging.warning(
                "No %s found in the input; there is nothing to predict.",
                "peptides" if is_peptides else "protein sequences",
            )
        if is_peptides:
            df = predictor.predict_from_named_peptides(direct_input)
        else:
            df = predictor.predict_from_named_sequences(direct_input)
        return finish(df)

    shared: dict = dict(expression_data=expr_data)
    if getattr(args, "all_isoforms", False):
        shared["all_isoforms"] = True
    if variants is not None:
        df = predictor.predict_from_variants(
            variants=variants,
            additional_effects=protein_change_effects,
            **shared,
            **variant_ctx,
        )
    else:
        # Named protein changes are already mutation effects; they skip
        # variant_collection_from_args entirely.
        df = predictor.predict_from_mutation_effects(
            effects=protein_change_effects,
            **shared,
        )
    return finish(df)


def _require_variant_input(args):
    """Without a direct peptide/sequence input, some variant source is required."""
    if not any(getattr(args, name, None) for name in (
            "vcf", "maf", "variant", "json_variants", "protein_change")):
        raise CommandLineError(INPUT_SOURCE_ERROR)


def _apply_exclusion(df, args, reference_options=None):
    """Apply all exclusion sources to the predictions."""
    import pandas as pd

    options = reference_options or exclusion_options(args)
    if not isinstance(df, pd.DataFrame) or df.empty:
        return df

    mode = getattr(args, "exclude_mode", "substring")

    # Collect all reference sequences into one dict
    ref_sequences: dict[tuple[int, str], str] = {}

    def add_reference(sequences):
        # Header identities are local to a source. Two FASTAs (e.g. human and
        # mouse backgrounds) may reuse a header without losing either protein.
        source_index = len(ref_sequences)
        ref_sequences.update({(source_index, name): seq for name, seq in sequences.items()})

    exclude_paths = getattr(args, "exclude_fasta", None)
    if exclude_paths:
        read_fasta = resolve_runtime_symbol("read_fasta")
        for path in exclude_paths:
            add_reference(read_fasta(path))

    if getattr(args, "exclude_ensembl", False):
        add_reference(resolve_runtime_symbol("ensembl_proteome")(**options))

    if getattr(args, "exclude_non_cta", False):
        non_cta_loader = resolve_runtime_symbol("non_cta_sequences")
        cta_opts = cta_filter_options(args)
        if options["species"] == "homo_sapiens" and not cta_opts:
            add_reference(non_cta_loader(release=options["release"]))
        else:
            if options["species"] != "homo_sapiens":
                cta_opts["species"] = options["species"]
            add_reference(non_cta_loader(release=options["release"], **cta_opts))

    exclude_tissues = getattr(args, "exclude_tissues", None)
    if exclude_tissues:
        add_reference(
            resolve_runtime_symbol("tissue_expressed_sequences")(
                exclude_tissues, release=options["release"]
            )
        )

    if ref_sequences:
        df = resolve_runtime_symbol("exclude_by")(df, ref_sequences, mode=mode)
    return df
