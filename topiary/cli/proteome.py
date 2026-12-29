# PYTHON_ARGCOMPLETE_OK
"""CLI subcommand ``topiary predict-proteome`` (#956)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import argcomplete

from ..path_safety import PlannedOutput, validate_output_paths
from ..proteome import (
    MODEL_PRESETS,
    RANKING_PRESETS,
    VALID_BACKENDS,
    VALID_TRANSLATION_MODELS,
    ProteomeExecutionPlan,
    predict_proteome,
)
from .help import HelpArgumentParser


def parse_lengths_spec(spec: str) -> tuple[int, ...]:
    """Parse a peptide-length specification such as ``'8-12'`` or ``'8,9,10,11'``."""
    out: list[int] = []
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            lo = int(pieces[0].strip())
            hi = int(pieces[1].strip())
            if lo < 1 or hi < lo:
                raise ValueError(f"Invalid length range {token!r}.")
            for val in range(lo, hi + 1):
                if val not in out:
                    out.append(val)
        else:
            val = int(token)
            if val < 1:
                raise ValueError(f"Peptide length must be >= 1, got {val}.")
            if val not in out:
                out.append(val)
    if not out:
        raise ValueError(f"Empty --lengths specification {spec!r}.")
    return tuple(sorted(out))


def _read_lines_file(path: str | Path) -> list[str]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Input list file not found: {p}")
    items: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        items.append(line)
    return items


def create_proteome_arg_parser() -> HelpArgumentParser:
    """Build the ``topiary predict-proteome`` argument parser."""
    parser = HelpArgumentParser(
        prog="topiary predict-proteome",
        description=(
            "Run whole-proteome or pre-extracted somatic multi-model pMHC, "
            "antigen processing, translation efficiency, and RNA expression "
            "scoring with local hardware auto-detection or runplz cloud execution."
        ),
    )

    corpus = parser.add_argument_group("Proteome & transcriptome corpus")
    corpus.add_argument(
        "--species",
        default="human",
        help="Species name (e.g. human, mouse, dog, or any pyensembl species; default: human).",
    )
    corpus.add_argument(
        "--ensembl-release",
        type=int,
        default=None,
        help="Ensembl release number (e.g. 115, 107; required for non-human reference proteomes).",
    )
    corpus.add_argument(
        "--assembly",
        default=None,
        help="Optional genome assembly label (inferred from Ensembl genome when omitted).",
    )
    corpus.add_argument(
        "--orfdata-nc-orfs",
        default="none",
        help="Include orfdata noncanonical ORFs: none, ms, all, or comma-separated source names.",
    )
    corpus.add_argument(
        "--include-viral",
        action="store_true",
        default=False,
        help="Append orfdata viral proteomes to the target corpus.",
    )
    corpus.add_argument(
        "--collections",
        nargs="+",
        default=None,
        help="Explicit orfdata viral/custom collection names to include.",
    )
    corpus.add_argument(
        "--biotypes",
        nargs="+",
        default=None,
        help="Explicit allowlist of transcript biotypes (defaults to coding transcripts).",
    )
    corpus.add_argument(
        "--include-noncoding",
        action="store_true",
        default=False,
        help="Retain retained-intron, NMD, and non-coding biotypes instead of filtering them.",
    )
    corpus.add_argument(
        "--proteome-fasta",
        default=None,
        help="Custom protein FASTA file (plain or gzipped) instead of an Ensembl proteome.",
    )
    corpus.add_argument(
        "--transcriptome-gtf",
        default=None,
        help="Optional companion transcriptome GTF recorded in provenance.",
    )
    corpus.add_argument(
        "--transcript-fasta",
        default=None,
        help="Optional companion transcript FASTA recorded in provenance.",
    )
    corpus.add_argument(
        "--input-peptides",
        default=None,
        help=(
            "Pre-extracted candidate peptide+flank table (Parquet/TSV/CSV with "
            "peptide, optional n_flank, c_flank, transcript_id, gene_id, alt_tpm) "
            "for somatic mutant scoring without full-protein windowing."
        ),
    )

    models = parser.add_argument_group("Alleles, predictors, and extraction")
    models.add_argument(
        "--alleles",
        nargs="+",
        default=None,
        help="MHC alleles (e.g. HLA-A*02:01 HLA-B*07:02 DLA-88*508:01).",
    )
    models.add_argument(
        "--alleles-file",
        default=None,
        help="Text file with one MHC allele per line.",
    )
    models.add_argument(
        "--predictors",
        nargs="+",
        default=None,
        help="Explicit predictor names (overrides --model-preset).",
    )
    models.add_argument(
        "--model-preset",
        default="fast",
        choices=sorted((*MODEL_PRESETS.keys(), "all-installed")),
        help="Multi-model preset (default: fast).",
    )
    models.add_argument(
        "--lengths",
        default="8-12",
        help="Peptide length range or comma-separated list (default: 8-12).",
    )
    models.add_argument(
        "--flank-length",
        type=int,
        default=15,
        help="Maximum N- and C-terminal flanking residues extracted (default: 15).",
    )
    models.add_argument(
        "--prefilter-predictor",
        default=None,
        help="Fast Tier-B prefilter predictor name (e.g. mhcflurry).",
    )
    models.add_argument(
        "--prefilter-max-rank",
        type=float,
        default=0.5,
        help="Max percentile rank for Class I presentation+affinity prefilter union (default: 0.5).",
    )
    models.add_argument(
        "--always-include-peptides",
        default=None,
        help="Text file of peptide sequences forced to survive prefiltering.",
    )
    models.add_argument(
        "--candidate-alleles-max-rank",
        type=float,
        default=None,
        help="Optional label-blind candidate-allele max rank for slow flanked models (e.g. 5.0).",
    )
    models.add_argument(
        "--no-calibrate-ranks",
        action="store_true",
        default=False,
        help="Disable on-the-fly 10,000-peptide reference percentile-rank calibration.",
    )
    models.add_argument(
        "--accept-noncommercial",
        action="store_true",
        default=False,
        help="Explicitly opt into academic/DTU licensed models (HLApollo, BigMHC, NetMHCpan, etc.).",
    )
    models.add_argument(
        "--netmhcpan-tarball",
        default=None,
        help="Optional DTU Linux binary tarball staged for remote NetMHCpan waves.",
    )

    expr = parser.add_argument_group("Translation efficiency, RNA expression, and ranking")
    expr.add_argument(
        "--translation-model",
        default="auto",
        choices=list(VALID_TRANSLATION_MODELS),
        help=(
            "Transcript translation-efficiency mode: auto (simple on human/mouse, "
            "joint on other mammals), simple, joint, table, ribonn, or none."
        ),
    )
    expr.add_argument(
        "--translation-panel",
        default=None,
        help="Optional tissue / cell-line panel (e.g. HepG2, K562) for native species.",
    )
    expr.add_argument(
        "--translation-weight-alpha",
        type=float,
        default=1.0,
        help="Damping exponent inside exp(alpha * ln_translation_efficiency_residual) (default: 1.0).",
    )
    expr.add_argument(
        "--transcript-translation",
        default=None,
        help="Precomputed transcript translation table (Parquet/TSV/CSV).",
    )
    expr.add_argument(
        "--translation-units",
        default=None,
        help="Explicit units for untagged --transcript-translation tables.",
    )
    expr.add_argument(
        "--download-translation-assets",
        action="store_true",
        default=False,
        help="Permit downloading checksummed orfdata translation tables or model weights.",
    )
    expr.add_argument(
        "--transcript-tpm",
        default=None,
        help="Sample transcript-level linear TPM file (Salmon, Kallisto, RSEM, TSV, Parquet).",
    )
    expr.add_argument(
        "--gene-tpm",
        default=None,
        help="Sample gene-level linear TPM file.",
    )
    expr.add_argument(
        "--cancer-type",
        default=None,
        help="OncoRef TCGA/cohort cancer type code for proxy gene TPM (e.g. SKCM, PRAD).",
    )
    expr.add_argument(
        "--rank-expr",
        default=None,
        help=(
            "Topiary DSL ranking expression or preset "
            f"({', '.join(sorted(RANKING_PRESETS))}) written to rankings.parquet."
        ),
    )

    exec_grp = parser.add_argument_group("Execution backend & output archive")
    exec_grp.add_argument(
        "--backend",
        default="auto",
        choices=list(VALID_BACKENDS),
        help=(
            "Execution backend: auto (Modal/cloud via runplz when configured, else "
            "local mhctools.hardware), local, docker, modal, brev, ssh, gcp, aws, slurm, colab, cloudflare."
        ),
    )
    exec_grp.add_argument(
        "--host",
        default=None,
        help="Remote SSH/Slurm host forwarded to runplz when --backend ssh or slurm.",
    )
    exec_grp.add_argument(
        "--instance",
        default=None,
        help="Optional existing Brev instance name forwarded to runplz when --backend brev.",
    )
    exec_grp.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Re-score all rows instead of reusing existing Parquet checkpoints.",
    )
    exec_grp.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Resolve corpus, capabilities, waves, and backend without executing models.",
    )
    exec_grp.add_argument(
        "--dry-run-json",
        action="store_true",
        default=False,
        help="Emit the --dry-run execution plan as JSON to stdout.",
    )
    exec_grp.add_argument(
        "--materialize",
        default=None,
        help="Optional flat joined sample Parquet/TSV/CSV output path.",
    )
    exec_grp.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for the normalized Parquet archive and manifest.json.",
    )
    return parser


def _collect_proteome_cli_inputs(args) -> list[tuple[str, Path, bool]]:
    pairs: list[tuple[str, Path, bool]] = []
    for attr in (
        "proteome_fasta",
        "transcriptome_gtf",
        "transcript_fasta",
        "input_peptides",
        "alleles_file",
        "always_include_peptides",
        "netmhcpan_tarball",
        "transcript_translation",
        "transcript_tpm",
        "gene_tpm",
    ):
        val = getattr(args, attr, None)
        if val:
            p = Path(val).expanduser()
            pairs.append(("--" + attr.replace("_", "-"), p, p.is_dir()))
    return pairs


def main(args_list: list[str] | None = None) -> int:
    """Entry point for ``topiary predict-proteome``."""
    parser = create_proteome_arg_parser()
    if args_list is None:
        args_list = sys.argv[1:]
    argcomplete.autocomplete(parser)
    args = parser.parse_args(args_list)

    try:
        planned_outputs = [
            PlannedOutput(label="--output-dir", path=args.output_dir, is_dir=True),
        ]
        if args.materialize:
            planned_outputs.append(
                PlannedOutput(label="--materialize", path=args.materialize, is_dir=False)
            )
        validate_output_paths(planned_outputs, _collect_proteome_cli_inputs(args))

        alleles: list[str] = []
        if args.alleles:
            for item in args.alleles:
                for tok in str(item).split(","):
                    if tok.strip():
                        alleles.append(tok.strip())
        if args.alleles_file:
            alleles.extend(_read_lines_file(args.alleles_file))

        always_inc = (
            _read_lines_file(args.always_include_peptides)
            if args.always_include_peptides
            else None
        )
        lengths = parse_lengths_spec(args.lengths)
        predictors_arg = args.predictors if args.predictors else args.model_preset
        nc_arg: str | list[str] = args.orfdata_nc_orfs
        if "," in str(nc_arg):
            nc_arg = [part.strip() for part in str(nc_arg).split(",") if part.strip()]

        prefilter = (
            (args.prefilter_predictor, args.prefilter_max_rank)
            if args.prefilter_predictor
            else None
        )
        backend_options: dict[str, object] = {}
        if args.host:
            backend_options["host"] = args.host
        if args.instance:
            backend_options["instance"] = args.instance

        result = predict_proteome(
            output_dir=args.output_dir,
            species=args.species,
            ensembl_release=args.ensembl_release,
            assembly=args.assembly,
            nc_orf_sources=nc_arg,
            include_viral=args.include_viral,
            collections=args.collections,
            biotypes=args.biotypes,
            exclude_noncoding=not args.include_noncoding,
            proteome_fasta=args.proteome_fasta,
            transcriptome_gtf=args.transcriptome_gtf,
            transcript_fasta=args.transcript_fasta,
            input_peptides=args.input_peptides,
            alleles=alleles or None,
            predictors=predictors_arg,
            lengths=lengths,
            flank_length=args.flank_length,
            translation_model=args.translation_model,
            translation_panel=args.translation_panel,
            translation_weight_alpha=args.translation_weight_alpha,
            transcript_translation=args.transcript_translation,
            translation_units=args.translation_units,
            translation_download=args.download_translation_assets,
            transcript_tpm=args.transcript_tpm,
            gene_tpm=args.gene_tpm,
            cancer_type=args.cancer_type,
            prefilter=prefilter,
            always_include_peptides=always_inc,
            candidate_alleles_max_rank=args.candidate_alleles_max_rank,
            calibrate_ranks=not args.no_calibrate_ranks,
            rank_expr=args.rank_expr,
            accept_noncommercial=args.accept_noncommercial,
            netmhcpan_tarball=args.netmhcpan_tarball,
            backend=args.backend,
            backend_options=backend_options or None,
            resume=not args.no_resume,
            dry_run=bool(args.dry_run or args.dry_run_json),
            materialize_output=args.materialize,
        )
    except (OSError, ValueError, ImportError, NotImplementedError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")

    if isinstance(result, ProteomeExecutionPlan):
        if args.dry_run_json:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            print(result.format_summary())
        return 0

    manifest = result.manifest
    print(
        f"Wrote proteome archive to {result.root} "
        f"({manifest['extraction'].get('n_unique_contexts', 0)} distinct contexts, "
        f"{len(manifest.get('predictors', {}))} predictor(s))",
        file=sys.stderr,
    )
    return 0
