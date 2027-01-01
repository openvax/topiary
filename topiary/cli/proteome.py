# PYTHON_ARGCOMPLETE_OK
"""CLI subcommand ``topiary predict-proteome`` (#956)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import argcomplete

from ..defaults import (
    MODEL_PRESETS,
    RANKING_PRESETS,
    VALID_BACKENDS,
    VALID_FLOAT_PRECISIONS,
    VALID_TRANSLATION_MODELS,
)
from ..path_safety import PlannedOutput, validate_output_paths
from .help import HelpArgumentParser

if TYPE_CHECKING:
    from ..proteome import PilotCalibrationReport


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
            "for standalone somatic mutant scoring without full-protein windowing."
        ),
    )
    corpus.add_argument(
        "--extra-variants",
        default=None,
        help=(
            "Additive somatic variants (VCF or MAF, translated via varcode) "
            "composed on top of the reference proteome with always_include=True "
            "and automatic wildtype-transcript translation weight inheritance."
        ),
    )
    corpus.add_argument(
        "--extra-proteins",
        default=None,
        help=(
            "Additive custom protein/proteoform FASTA (e.g. fusions, IsoSeq, or "
            "Isovar-assembled proteoforms) composed on top of the reference proteome."
        ),
    )
    corpus.add_argument(
        "--extra-peptides",
        default=None,
        help=(
            "Additive mutant peptide+flank table (Parquet/TSV/CSV) composed on "
            "top of the reference proteome with always_include=True."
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
        "--exclude-alleles",
        nargs="+",
        default=None,
        help=(
            "MHC allele(s) to exclude from scoring, ranking, and sample "
            "materialization (e.g. functionally lost LOH alleles such as "
            "HLA-B*08:01 HLA-C*07:06; space- or comma-separated)."
        ),
    )
    models.add_argument(
        "--allele-weights",
        nargs="+",
        default=None,
        help=(
            "Optional per-allele presentation weights applied during ranking "
            "and attached to materialized sample tables as 'allele_weight' "
            "(format: ALLELE=WEIGHT, e.g. 'HLA-B*08:01=0.0,HLA-C*07:06=0.25')."
        ),
    )
    models.add_argument(
        "--allele-panels",
        "--allele-panel",
        dest="allele_panels",
        nargs="+",
        default=None,
        help=(
            "Curated public MHC allele panel(s) combined with --alleles (e.g. "
            "global100-class1, broad-human, tsarina-all, iedb27-class2, "
            "cell:HeLa, mouse-c57bl6, dog-common, macaque-mamu, or top50-class1). "
            "Run --list-allele-panels to see all options."
        ),
    )
    models.add_argument(
        "--list-allele-panels",
        action="store_true",
        default=False,
        help="Print all built-in public MHC allele panels, then exit.",
    )
    models.add_argument(
        "--cell-lines",
        "--cell-line",
        dest="cell_lines",
        nargs="+",
        default=None,
        help=(
            "Target one or more public cell lines with known HLA genotypes from "
            "hitlist.mhc_genotypes (e.g. HeLa A549 A-375 JY MCF-7 THP-1 B16-F10). "
            "Automatically runs joint haplotype presentation models per cell line "
            "and (for single-line runs) attaches public reference RNA expression "
            "from hitlist or oncoref HPA/CCLE when available."
        ),
    )
    models.add_argument(
        "--samples-file",
        default=None,
        help=(
            "Optional YAML, JSON, TSV, or CSV config file defining custom sample "
            "or cell-line MHC genotypes (sample_name -> alleles) for per-allele "
            "and joint haplotype scoring."
        ),
    )
    models.add_argument(
        "--list-cell-lines",
        action="store_true",
        default=False,
        help="Print all public cell lines with curated HLA genotypes (from hitlist), then exit.",
    )
    models.add_argument(
        "--describe-cell-line",
        default=None,
        help="Inspect one cell line's HLA genotype, expression availability, and Hitlist DIA/DDA MS studies, then exit.",
    )
    models.add_argument(
        "--attach-hitlist-ligands",
        action="store_true",
        default=False,
        help=(
            "Attach observed MS MHC ligands (including DIA) for targeted --cell-lines "
            "from a local Hitlist dataset bundle onto contexts.parquet and hitlist_ligands.parquet."
        ),
    )
    models.add_argument(
        "--hitlist-bundle",
        default=None,
        help="Optional path to a local Hitlist dataset bundle used with --attach-hitlist-ligands.",
    )
    models.add_argument(
        "--hitlist-acquisition-modes",
        nargs="+",
        default=None,
        help="Optional MS acquisition mode filter for Hitlist ligands (e.g. DIA or DIA DDA).",
    )
    models.add_argument(
        "--haplotype-mode",
        action="store_true",
        default=False,
        help=(
            "Also score joint allele-set (haplotype) presentation for haplotype-aware "
            "models (such as MHCflurry, up to 6 Class I alleles) in addition to "
            "reusable per-allele predictions."
        ),
    )
    models.add_argument(
        "--no-cell-line-expression",
        action="store_true",
        default=False,
        help="Disable automatic cell-line reference gene TPM lookup from hitlist / oncoref.",
    )
    models.add_argument(
        "--strict-alleles",
        action="store_true",
        default=False,
        help="Fail early if any predictor does not support every requested allele.",
    )
    models.add_argument(
        "--predictors",
        nargs="+",
        default=None,
        help=(
            "Explicit predictor names (overrides --model-preset). Supports versioned "
            "NetMHCpan/NetMHCIIpan launchers (e.g. netMHCpan-4.2c, netmhcpan42f-el, "
            "netmhcpan-4.2f-ba, NetMHCIIpan43h, netmhciipan43k-static-el) and "
            "flank-blind variants (e.g. netmhcpan42-el-no-flank, netmhcpan-4.2f-no-flank)."
        ),
    )
    models.add_argument(
        "--model-preset",
        default="fast",
        choices=sorted((*MODEL_PRESETS.keys(), "all-installed")),
        help="Multi-model preset (default: fast; broad presets: proteome-open, proteome-full, class1-open, class2-open).",
    )
    models.add_argument(
        "--add-predictors",
        nargs="+",
        default=None,
        help="Additional predictor name(s) appended on top of --model-preset.",
    )
    models.add_argument(
        "--exclude-predictors",
        nargs="+",
        default=None,
        help="Predictor name(s) excluded from --model-preset.",
    )
    models.add_argument(
        "--peptide-lengths", "--lengths", dest="lengths",
        default=None,
        help="Peptide length range or comma-separated list (default: 8-12 for Class I, plus 12-21 when Class II alleles are present).",
    )
    models.add_argument(
        "--class1-lengths",
        default=None,
        help="Explicit MHC Class I peptide lengths (e.g. 8-15).",
    )
    models.add_argument(
        "--class2-lengths",
        default=None,
        help="Explicit MHC Class II peptide lengths (e.g. 11-25 or 12-21).",
    )
    models.add_argument(
        "--flank-length",
        default="auto",
        help=(
            "N- and C-terminal flanking residues extracted (integer >= 0 or 'auto' to "
            "match max required model radius, including 3-aa flanks for NetMHCpan 4.2c+ "
            "and NetMHCIIpan 4.3a+; default: auto)."
        ),
    )
    models.add_argument(
        "--prefilter-predictor",
        default=None,
        help="Single fast screen predictor name (e.g. mhcflurry). Omit for exhaustive scoring.",
    )
    models.add_argument(
        "--prefilter-predictors",
        nargs="+",
        default=None,
        help=(
            "One or more fast screen predictors whose rank union gates downstream "
            "slow models (e.g. --prefilter-predictors mhcflurry bigmhc-el --prefilter-max-rank 5.0). "
            "Mutants and --always-include-peptides are never dropped."
        ),
    )
    models.add_argument(
        "--prefilter-max-rank",
        type=float,
        default=None,
        help="Max percentile rank for optional adaptive prefilter union (default: 0.5 with --prefilter-predictor, 5.0 with --prefilter-predictors).",
    )
    models.add_argument(
        "--prefilter-retention-fraction",
        type=float,
        default=None,
        help="Expected fraction of screened pairs retained for cost estimates only (0 to 1, default 0.08).",
    )
    models.add_argument(
        "--prefilter-scope",
        default=None,
        choices=["per-allele", "per-peptide"],
        help=(
            "Prefilter scope: 'per-allele' (default for --prefilter-predictors; "
            "screens each allele independently to stay ~5-9%% even at 100+ alleles) "
            "or 'per-peptide' (union across all alleles)."
        ),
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
        help="Optional DTU Linux binary tarball (local path or cloud URI) staged for remote NetMHCpan waves.",
    )
    models.add_argument(
        "--dtu-tarballs",
        nargs="+",
        default=None,
        help=(
            "One or more licensed DTU / academic binary tarballs (local paths or "
            "gs:// / s3:// / r2:// URIs) staged into /inputs/dtu on remote workers."
        ),
    )
    models.add_argument(
        "--tools-dir",
        default=None,
        help=(
            "Directory or cloud URI prefix (gs:// / s3:// / r2://) containing "
            "DTU/academic archives or pre-extracted binaries staged into /inputs/dtu."
        ),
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
        "--backend-option",
        dest="backend_options",
        action="append",
        default=None,
        metavar="KEY=VAL",
        help=(
            "Repeatable runplz backend configuration option (e.g. "
            "--backend-option project=my-proj --backend-option zone=us-east1-b "
            "--backend-option spot=true --backend-option no_address=true)."
        ),
    )
    exec_grp.add_argument(
        "--gcp-project",
        default=None,
        help="GCP project ID for --backend gcp (or set GOOGLE_CLOUD_PROJECT).",
    )
    exec_grp.add_argument(
        "--gcp-zone",
        default=None,
        help="GCP Compute Engine zone for --backend gcp (e.g. us-east1-b; or set CLOUDSDK_COMPUTE_ZONE).",
    )
    exec_grp.add_argument(
        "--gcp-machine-type",
        default=None,
        help="Optional explicit GCE machine type override for --backend gcp (e.g. g2-standard-8, n2-standard-16).",
    )
    exec_grp.add_argument(
        "--gcp-no-address",
        action="store_true",
        default=False,
        help="Omit external IP on GCE VMs (--no-address, routing SSH through IAP tunnel).",
    )
    exec_grp.add_argument(
        "--gcp-scopes",
        default=None,
        help="GCE OAuth scopes string (defaults to 'cloud-platform' automatically when gs:// storage is used).",
    )
    exec_grp.add_argument(
        "--gcp-spot",
        action="store_true",
        default=False,
        help="Use GCP Spot (preemptible) VMs with automatic retry support.",
    )
    exec_grp.add_argument(
        "--gcp-no-docker",
        action="store_true",
        default=False,
        help="Run natively in a Python venv on GCE instead of Docker (use_docker=False).",
    )
    exec_grp.add_argument(
        "--gcp-service-account",
        default=None,
        help="Optional GCP service account email attached to GCE worker VMs.",
    )
    exec_grp.add_argument(
        "--gcp-network",
        default=None,
        help="Optional existing GCP VPC network name.",
    )
    exec_grp.add_argument(
        "--gcp-subnet",
        default=None,
        help="Optional existing GCP VPC subnet name.",
    )
    exec_grp.add_argument(
        "--gcp-boot-disk-gb",
        type=int,
        default=None,
        help="Optional GCE boot disk size in GB.",
    )
    exec_grp.add_argument(
        "--gcp-on-finish",
        default=None,
        choices=["delete", "stop", "leave"],
        help="GCE VM teardown policy after completion (default: delete).",
    )
    exec_grp.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Re-score all rows instead of reusing existing Parquet checkpoints.",
    )
    exec_grp.add_argument(
        "--reuse-archives",
        nargs="+",
        default=None,
        help=(
            "Existing proteome archive directory(s) to reuse per-allele pmhc/, "
            "processing/, and matching-genotype haplotype/ predictions from "
            "before computing only missing alleles or contexts."
        ),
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
        "--float-precision",
        default="float32",
        choices=list(VALID_FLOAT_PRECISIONS),
        help=(
            "Floating-point precision for ZSTD Parquet score tables: float32 "
            "(default, lossless ~7 digits), float16 (compact probabilities/ranks "
            "keeping affinities in float32), or float64."
        ),
    )
    exec_grp.add_argument(
        "--compact-ids",
        action="store_true",
        default=False,
        help=(
            "Store uint32 context_id instead of repeating peptide strings across "
            "per-allele Parquet files (ProteomeArchive transparently restores "
            "peptide/flank columns on read)."
        ),
    )
    exec_grp.add_argument(
        "--occurrences-storage",
        default="compact",
        choices=("compact", "full", "none"),
        help=(
            "How to store peptide_occurrences.parquet: compact (default; coordinate-only "
            "context_id/seq_id/start_pos ~2 B/row ZSTD, transparently restored by "
            "ProteomeArchive.occurrences()), full (legacy string columns), or none."
        ),
    )
    exec_grp.add_argument(
        "--no-store-flanks",
        action="store_true",
        default=False,
        help=(
            "Omit 30-aa n_flank/c_flank strings from contexts.parquet (~3x smaller "
            "disk and RAM); flanks of any radius are reconstructed on demand from "
            "proteins.parquet for flank-aware predictors and ProteomeArchive reads."
        ),
    )
    exec_grp.add_argument(
        "--materialize",
        default=None,
        help="Optional flat joined sample Parquet/TSV/CSV output path.",
    )
    exec_grp.add_argument(
        "--report",
        action="store_true",
        default=False,
        help=(
            "Automatically generate a scientific PDF + 300-DPI component PNG + JSON "
            "diagnostic report into <output_dir>/report/ on completion (requires topiary[report])."
        ),
    )
    exec_grp.add_argument(
        "--report-dir",
        default=None,
        help="Optional custom directory for --report output (defaults to <output_dir>/report/).",
    )
    exec_grp.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Destination local directory or cloud storage URI (s3://, r2://, gs://, "
            "b2://, shared://, modal://) for the normalized Parquet archive and manifest.json."
        ),
    )
    exec_grp.add_argument(
        "--storage-profile",
        default=None,
        help="Named runplz.storage profile for cloud object-store output URIs.",
    )
    exec_grp.add_argument(
        "--endpoint-url",
        default=None,
        help="Custom S3-compatible endpoint URL (e.g. Cloudflare R2 or Backblaze B2).",
    )
    exec_grp.add_argument(
        "--local-staging-dir",
        default=None,
        help="Optional local staging directory when --output-dir is a cloud URI.",
    )
    exec_grp.add_argument(
        "--keep-prefilter-scores",
        action="store_true",
        default=False,
        help="Retain raw Stage-1 prefilter intermediate shards permanently instead of ephemeral cleanup.",
    )
    exec_grp.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Cap concurrent cloud workers per wave (overrides automatic GPU/CPU fan-out defaults).",
    )
    exec_grp.add_argument(
        "--target-shard-minutes",
        type=float,
        default=5.0,
        help="Target per-shard wall duration in minutes for cloud auto-sharding (default: 5.0).",
    )
    exec_grp.add_argument(
        "--colocate-pepsickle-on-gpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Route Pepsickle onto an active PyTorch GPU wave instead of spawning "
            "a separate CPU wave (default: auto — enabled on cloud backends when "
            "a PyTorch GPU wave is active, disabled locally)."
        ),
    )
    exec_grp.add_argument(
        "--detach",
        action="store_true",
        default=False,
        help="Submit cloud waves in detached mode (via runplz) and return immediately.",
    )
    exec_grp.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help=(
            "Pre-launch budget ceiling in USD: abort cleanly before starting if the "
            "upper-bound estimated cost (compute + transfer) exceeds this limit, and "
            "halt new waves if accrued spend exceeds it."
        ),
    )
    exec_grp.add_argument(
        "--pilot",
        action="store_true",
        default=False,
        help=(
            "Run calibration shard(s) per wave first, measure real throughput and "
            "compressed Parquet bytes/row, print revised full-run ETA + USD projection, "
            "and require confirmation (or --yes) before launching the full sweep."
        ),
    )
    exec_grp.add_argument(
        "--pilot-shards",
        type=int,
        default=1,
        help="Number of calibration shards per wave when --pilot is set (default: 1).",
    )
    exec_grp.add_argument(
        "-y",
        "--yes",
        action="store_true",
        default=False,
        help="Auto-confirm launching the full sweep after --pilot calibration (if within --max-cost-usd).",
    )
    exec_grp.add_argument(
        "--spec",
        default=None,
        metavar="SPEC_FILE",
        help=(
            "Replay a prior run identically from a frozen plan.json, manifest.json, "
            "or YAML run spec. Explicit CLI flags override fields loaded from --spec."
        ),
    )
    exec_grp.add_argument(
        "--no-live-progress",
        action="store_true",
        default=False,
        help="Suppress live terminal progress updates (progress.json, progress.jsonl, and dashboard.html are still written).",
    )
    exec_grp.add_argument(
        "--status",
        default=None,
        metavar="ARCHIVE_URI",
        help="Inspect progress, detached run state, and any failed shards for a local or cloud archive, then exit.",
    )
    exec_grp.add_argument(
        "--reattach",
        action="store_true",
        default=False,
        help="When used with --status, also call runplz.reattach() for a detached run.",
    )
    return parser


def _collect_proteome_cli_inputs(args) -> list[tuple[str, Path, bool]]:
    pairs: list[tuple[str, Path, bool]] = []
    from ..proteome import is_cloud_storage_uri

    for attr in (
        "proteome_fasta",
        "transcriptome_gtf",
        "transcript_fasta",
        "input_peptides",
        "extra_variants",
        "extra_proteins",
        "extra_peptides",
        "alleles_file",
        "samples_file",
        "always_include_peptides",
        "netmhcpan_tarball",
        "tools_dir",
        "transcript_translation",
        "transcript_tpm",
        "gene_tpm",
        "hitlist_bundle",
        "spec",
    ):
        val = getattr(args, attr, None)
        if val and not is_cloud_storage_uri(str(val)):
            p = Path(val).expanduser()
            pairs.append(("--" + attr.replace("_", "-"), p, p.is_dir()))
    for raw_tb in getattr(args, "dtu_tarballs", None) or ():
        if raw_tb and not is_cloud_storage_uri(str(raw_tb)):
            p = Path(raw_tb).expanduser()
            pairs.append(("--dtu-tarballs", p, p.is_dir()))
    for raw_arch in getattr(args, "reuse_archives", None) or ():
        p = Path(raw_arch).expanduser()
        pairs.append(("--reuse-archives", p, True))
    return pairs


def main(args_list: list[str] | None = None) -> int:
    """Entry point for ``topiary predict-proteome``."""
    parser = create_proteome_arg_parser()
    if args_list is None:
        args_list = sys.argv[1:]
    argcomplete.autocomplete(parser)
    args = parser.parse_args(args_list)

    from ..proteome import (
        ProteomeExecutionPlan,
        describe_cell_line,
        format_pilot_report,
        format_proteome_status,
        inspect_proteome_status,
        is_cloud_storage_uri,
        list_allele_panels,
        list_cell_lines,
        load_proteome_run_spec,
        parse_backend_options,
        predict_proteome,
    )

    if args.list_allele_panels:
        for panel_name, desc in sorted(list_allele_panels().items()):
            print(f"{panel_name:<24} {desc}")
        return 0

    if args.list_cell_lines:
        for line_name, prof in list_cell_lines().items():
            c1_n = len(prof.class1_alleles)
            c2_n = len(prof.class2_alleles)
            note = " (Class I null)" if prof.mhc_null_class_i else ""
            print(
                f"{line_name:<16} {prof.species:<16} "
                f"Class I: {c1_n:<2} Class II: {c2_n:<2} [{prof.genotype_source}]{note}"
            )
        return 0

    if args.describe_cell_line:
        try:
            prof = describe_cell_line(args.describe_cell_line)
        except ValueError as exc:
            parser.exit(1, f"{parser.prog}: error: {exc}\n")
        print(f"Cell line: {prof.name} ({prof.species})")
        print(f"  Genotype source: {prof.genotype_source}")
        if prof.evidence_reference:
            print(f"  Genotype evidence: {prof.evidence_reference}")
        print(f"  Class I ({len(prof.class1_alleles)}): {', '.join(prof.class1_alleles) or '(none)'}")
        print(f"  Class II ({len(prof.class2_alleles)}): {', '.join(prof.class2_alleles) or '(none)'}")
        if prof.expression_source:
            print(f"  Reference RNA expression: {prof.expression_source} ({prof.expression_detail})")
        else:
            print("  Reference RNA expression: not found in hitlist or cached oncoref HPA/CCLE")
        print(
            f"  Hitlist MS immunopeptidomics: {prof.hitlist_ms_studies} sample(s) "
            f"({prof.hitlist_dia_studies} DIA)"
        )
        if prof.hitlist_dia_pmids:
            print(f"  Hitlist DIA PMIDs: {', '.join(prof.hitlist_dia_pmids)}")
        if prof.hitlist_proteomics_accessions:
            print(f"  Proteomics accessions: {', '.join(prof.hitlist_proteomics_accessions[:8])}")
        return 0

    if args.status:
        try:
            st = inspect_proteome_status(
                args.status,
                reattach=args.reattach,
                storage_profile=args.storage_profile,
                endpoint_url=args.endpoint_url,
                local_staging_dir=args.local_staging_dir,
            )
        except (OSError, ValueError, ImportError) as exc:
            parser.exit(1, f"{parser.prog}: error: {exc}\n")
        print(format_proteome_status(st))
        return 0

    def _cli_pilot_confirm(report: PilotCalibrationReport) -> bool:
        print(format_pilot_report(report), file=sys.stderr)
        if not sys.stdin.isatty():
            print(
                "Pilot calibration complete (non-interactive session). "
                "Re-run with --yes to proceed to the full sweep.",
                file=sys.stderr,
            )
            return False
        try:
            ans = input("Proceed with full proteome sweep? [y/N]: ")
        except EOFError:
            return False
        return ans.strip().lower() in ("y", "yes")

    try:
        defaults = parser.parse_args([])
        spec_kwargs: dict[str, Any] = {}
        if args.spec:
            spec_kwargs = load_proteome_run_spec(args.spec)

        effective_output_dir = args.output_dir or spec_kwargs.get("output_dir")
        if not effective_output_dir:
            parser.error("the following arguments are required: --output-dir (or set output_dir in --spec)")

        planned_outputs: list[PlannedOutput] = []
        if not is_cloud_storage_uri(str(effective_output_dir)):
            planned_outputs.append(
                PlannedOutput(label="--output-dir", path=str(effective_output_dir), is_dir=True)
            )
        if args.materialize:
            planned_outputs.append(
                PlannedOutput(label="--materialize", path=args.materialize, is_dir=False)
            )
        if planned_outputs:
            validate_output_paths(planned_outputs, _collect_proteome_cli_inputs(args))
        if args.report_dir:
            report_targets = [
                PlannedOutput(label="--report-dir", path=args.report_dir, is_dir=True)
            ]
            if args.materialize:
                report_targets.append(
                    PlannedOutput(label="--materialize", path=args.materialize, is_dir=False)
                )
            validate_output_paths(report_targets, _collect_proteome_cli_inputs(args))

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
        lengths = parse_lengths_spec(args.lengths) if args.lengths else None
        class1_lengths = parse_lengths_spec(args.class1_lengths) if args.class1_lengths else None
        class2_lengths = parse_lengths_spec(args.class2_lengths) if args.class2_lengths else None
        raw_flank = str(args.flank_length).strip().lower()
        flank_length: int | None = None if raw_flank == "auto" else int(raw_flank)

        def _split_csv_tokens(items: list[str] | None) -> list[str] | None:
            if not items:
                return None
            out_tokens: list[str] = []
            for item in items:
                for tok in str(item).split(","):
                    if tok.strip():
                        out_tokens.append(tok.strip())
            return out_tokens or None

        predictors_arg = _split_csv_tokens(args.predictors) or args.model_preset
        add_predictors_arg = _split_csv_tokens(args.add_predictors)
        exclude_predictors_arg = _split_csv_tokens(args.exclude_predictors)
        nc_arg: str | list[str] = args.orfdata_nc_orfs
        if "," in str(nc_arg):
            nc_arg = [part.strip() for part in str(nc_arg).split(",") if part.strip()]

        if args.prefilter_predictor and args.prefilter_predictors:
            raise ValueError("Specify either --prefilter-predictor or --prefilter-predictors, not both.")
        prefilter = (
            (
                args.prefilter_predictor,
                0.5 if args.prefilter_max_rank is None else float(args.prefilter_max_rank),
            )
            if args.prefilter_predictor
            else None
        )
        prefilter_predictors = args.prefilter_predictors if args.prefilter_predictors else None
        prefilter_max_rank = (
            5.0 if args.prefilter_max_rank is None else float(args.prefilter_max_rank)
        )

        backend_options: dict[str, Any] = parse_backend_options(args.backend_options)
        if args.host:
            backend_options["host"] = args.host
        if args.instance:
            backend_options["instance"] = args.instance
        if args.gcp_project:
            backend_options["project"] = args.gcp_project
        if args.gcp_zone:
            backend_options["zone"] = args.gcp_zone
        if args.gcp_machine_type:
            backend_options["machine_type"] = args.gcp_machine_type
        if args.gcp_no_address:
            backend_options["no_address"] = True
        if args.gcp_scopes:
            backend_options["scopes"] = args.gcp_scopes
        if args.gcp_spot:
            backend_options["spot"] = True
        if args.gcp_no_docker:
            backend_options["use_docker"] = False
        if args.gcp_service_account:
            backend_options["service_account"] = args.gcp_service_account
        if args.gcp_network:
            backend_options["network"] = args.gcp_network
        if args.gcp_subnet:
            backend_options["subnet"] = args.gcp_subnet
        if args.gcp_boot_disk_gb is not None:
            backend_options["boot_disk_gb"] = int(args.gcp_boot_disk_gb)
        if args.gcp_on_finish:
            backend_options["on_finish"] = args.gcp_on_finish

        cli_kwargs: dict[str, Any] = {
            "output_dir": effective_output_dir,
            "species": args.species,
            "ensembl_release": args.ensembl_release,
            "assembly": args.assembly,
            "nc_orf_sources": nc_arg,
            "include_viral": args.include_viral,
            "collections": args.collections,
            "biotypes": args.biotypes,
            "exclude_noncoding": not args.include_noncoding,
            "proteome_fasta": args.proteome_fasta,
            "transcriptome_gtf": args.transcriptome_gtf,
            "transcript_fasta": args.transcript_fasta,
            "input_peptides": args.input_peptides,
            "extra_variants": args.extra_variants,
            "extra_proteins": args.extra_proteins,
            "extra_peptides": args.extra_peptides,
            "alleles": alleles or None,
            "exclude_alleles": args.exclude_alleles,
            "allele_weights": args.allele_weights,
            "allele_panels": args.allele_panels,
            "cell_lines": args.cell_lines,
            "samples_file": args.samples_file,
            "haplotype_mode": args.haplotype_mode,
            "use_cell_line_expression": not args.no_cell_line_expression,
            "predictors": predictors_arg,
            "add_predictors": add_predictors_arg,
            "exclude_predictors": exclude_predictors_arg,
            "strict_alleles": args.strict_alleles,
            "lengths": lengths,
            "class1_lengths": class1_lengths,
            "class2_lengths": class2_lengths,
            "flank_length": flank_length,
            "translation_model": args.translation_model,
            "translation_panel": args.translation_panel,
            "translation_weight_alpha": args.translation_weight_alpha,
            "transcript_translation": args.transcript_translation,
            "translation_units": args.translation_units,
            "translation_download": args.download_translation_assets,
            "transcript_tpm": args.transcript_tpm,
            "gene_tpm": args.gene_tpm,
            "cancer_type": args.cancer_type,
            "prefilter": prefilter,
            "prefilter_predictors": prefilter_predictors,
            "prefilter_max_rank": prefilter_max_rank,
            "prefilter_scope": args.prefilter_scope,
            "prefilter_retention_fraction": (
                0.08 if args.prefilter_retention_fraction is None else args.prefilter_retention_fraction
            ),
            "always_include_peptides": always_inc,
            "candidate_alleles_max_rank": args.candidate_alleles_max_rank,
            "calibrate_ranks": not args.no_calibrate_ranks,
            "rank_expr": args.rank_expr,
            "accept_noncommercial": args.accept_noncommercial,
            "netmhcpan_tarball": args.netmhcpan_tarball,
            "dtu_tarballs": args.dtu_tarballs,
            "tools_dir": args.tools_dir,
            "float_precision": args.float_precision,
            "compact_ids": args.compact_ids,
            "occurrences_storage": args.occurrences_storage,
            "store_flanks": not args.no_store_flanks,
            "backend": args.backend,
            "backend_options": backend_options or None,
            "storage_profile": args.storage_profile,
            "endpoint_url": args.endpoint_url,
            "local_staging_dir": args.local_staging_dir,
            "keep_prefilter_scores": args.keep_prefilter_scores,
            "max_concurrency": args.max_concurrency,
            "target_shard_minutes": args.target_shard_minutes,
            "colocate_pepsickle_on_gpu": args.colocate_pepsickle_on_gpu,
            "detach": args.detach,
            "max_cost_usd": args.max_cost_usd,
            "pilot": args.pilot,
            "pilot_shards": args.pilot_shards,
            "pilot_confirm": _cli_pilot_confirm if args.pilot and not args.yes else None,
            "yes": args.yes,
            "spec_source": str(Path(args.spec).expanduser()) if args.spec else None,
            "live_progress": not args.no_live_progress,
            "resume": not args.no_resume,
            "reuse_archives": args.reuse_archives,
            "attach_hitlist_ligands": args.attach_hitlist_ligands,
            "hitlist_bundle": args.hitlist_bundle,
            "hitlist_acquisition_modes": args.hitlist_acquisition_modes,
            "dry_run": bool(args.dry_run or args.dry_run_json),
            "materialize_output": args.materialize,
            "report": bool(args.report or args.report_dir),
            "report_dir": args.report_dir,
        }

        if spec_kwargs:
            # Let --spec supply defaults; any CLI option that differs from parser defaults overrides it.
            cli_to_kw_flag: dict[str, str] = {
                "species": "species",
                "ensembl_release": "ensembl_release",
                "assembly": "assembly",
                "nc_orf_sources": "orfdata_nc_orfs",
                "include_viral": "include_viral",
                "collections": "collections",
                "biotypes": "biotypes",
                "exclude_noncoding": "include_noncoding",
                "proteome_fasta": "proteome_fasta",
                "transcriptome_gtf": "transcriptome_gtf",
                "transcript_fasta": "transcript_fasta",
                "input_peptides": "input_peptides",
                "extra_variants": "extra_variants",
                "extra_proteins": "extra_proteins",
                "extra_peptides": "extra_peptides",
                "allele_panels": "allele_panels",
                "exclude_alleles": "exclude_alleles",
                "allele_weights": "allele_weights",
                "cell_lines": "cell_lines",
                "samples_file": "samples_file",
                "haplotype_mode": "haplotype_mode",
                "use_cell_line_expression": "no_cell_line_expression",
                "add_predictors": "add_predictors",
                "exclude_predictors": "exclude_predictors",
                "strict_alleles": "strict_alleles",
                "lengths": "lengths",
                "class1_lengths": "class1_lengths",
                "class2_lengths": "class2_lengths",
                "flank_length": "flank_length",
                "translation_model": "translation_model",
                "translation_panel": "translation_panel",
                "translation_weight_alpha": "translation_weight_alpha",
                "transcript_translation": "transcript_translation",
                "translation_units": "translation_units",
                "translation_download": "download_translation_assets",
                "transcript_tpm": "transcript_tpm",
                "gene_tpm": "gene_tpm",
                "cancer_type": "cancer_type",
                "prefilter_predictors": "prefilter_predictors",
                "prefilter_max_rank": "prefilter_max_rank",
                "prefilter_scope": "prefilter_scope",
                "prefilter_retention_fraction": "prefilter_retention_fraction",
                "always_include_peptides": "always_include_peptides",
                "candidate_alleles_max_rank": "candidate_alleles_max_rank",
                "calibrate_ranks": "no_calibrate_ranks",
                "rank_expr": "rank_expr",
                "accept_noncommercial": "accept_noncommercial",
                "netmhcpan_tarball": "netmhcpan_tarball",
                "dtu_tarballs": "dtu_tarballs",
                "tools_dir": "tools_dir",
                "float_precision": "float_precision",
                "compact_ids": "compact_ids",
                "occurrences_storage": "occurrences_storage",
                "store_flanks": "no_store_flanks",
                "backend": "backend",
                "storage_profile": "storage_profile",
                "endpoint_url": "endpoint_url",
                "local_staging_dir": "local_staging_dir",
                "keep_prefilter_scores": "keep_prefilter_scores",
                "max_concurrency": "max_concurrency",
                "target_shard_minutes": "target_shard_minutes",
                "colocate_pepsickle_on_gpu": "colocate_pepsickle_on_gpu",
                "detach": "detach",
                "max_cost_usd": "max_cost_usd",
                "pilot": "pilot",
                "pilot_shards": "pilot_shards",
                "yes": "yes",
                "resume": "no_resume",
                "reuse_archives": "reuse_archives",
                "attach_hitlist_ligands": "attach_hitlist_ligands",
                "hitlist_bundle": "hitlist_bundle",
                "hitlist_acquisition_modes": "hitlist_acquisition_modes",
                "materialize_output": "materialize",
                "report": "report",
                "report_dir": "report_dir",
            }
            merged_kwargs: dict[str, Any] = dict(spec_kwargs)
            merged_kwargs["output_dir"] = effective_output_dir
            merged_kwargs["dry_run"] = cli_kwargs["dry_run"]
            merged_kwargs["spec_source"] = cli_kwargs["spec_source"]
            merged_kwargs["live_progress"] = cli_kwargs["live_progress"]
            merged_kwargs["backend_options"] = cli_kwargs["backend_options"]
            if alleles:
                merged_kwargs["alleles"] = alleles
            if args.predictors != defaults.predictors or args.model_preset != defaults.model_preset:
                merged_kwargs["predictors"] = predictors_arg
            if prefilter is not None:
                merged_kwargs["prefilter"] = prefilter
            for kw_name, attr_name in cli_to_kw_flag.items():
                if getattr(args, attr_name) != getattr(defaults, attr_name):
                    merged_kwargs[kw_name] = cli_kwargs[kw_name]
            if merged_kwargs.get("pilot") and not merged_kwargs.get("yes"):
                merged_kwargs["pilot_confirm"] = _cli_pilot_confirm
            result = predict_proteome(**merged_kwargs)
        else:
            result = predict_proteome(**cli_kwargs)
    except (OSError, ValueError, ImportError, NotImplementedError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")

    if isinstance(result, ProteomeExecutionPlan):
        if args.dry_run_json:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            print(result.format_summary())
        return 0

    manifest = result.manifest
    if manifest.get("status") == "pilot_completed":
        print(
            f"Completed pilot calibration in {result.root} "
            f"(see {result.root / 'pilot_report.json'} and {result.root / 'dashboard.html'})",
            file=sys.stderr,
        )
        return 0
    dag_info = manifest.get("dag") or {}
    failed_shards = list(dag_info.get("failed_shards") or [])
    if manifest.get("status") == "partial_failure" or failed_shards:
        failed_waves = sorted(
            {
                str(fs.get("wave_name") or "unknown")
                for fs in failed_shards
                if isinstance(fs, Mapping)
            }
        )
        print(
            f"WARNING: Proteome run finished with partial failures in {result.root}: "
            f"{len(failed_shards)} failed shard(s) across wave(s) {failed_waves or ['unknown']}. "
            f"See {result.root / '.work' / 'failed_shards.json'} and re-run with --resume (default) "
            f"to complete only the missing predictions.",
            file=sys.stderr,
        )
        return 3
    print(
        f"Wrote proteome archive to {result.root} "
        f"({manifest['extraction'].get('n_unique_contexts', 0)} distinct contexts, "
        f"{len(manifest.get('predictors', {}))} predictor(s))",
        file=sys.stderr,
    )
    return 0


def create_proteome_report_arg_parser() -> HelpArgumentParser:
    """Build the ``topiary proteome-report`` argument parser (#979)."""
    parser = HelpArgumentParser(
        prog="topiary proteome-report",
        description=(
            "Generate a scientific proteome-wide epitope presentation report "
            "(multi-page PDF, independent 300-DPI single-panel PNG figures, "
            "and machine-readable JSON summary) from a ProteomeArchive "
            "directory or flat Parquet/TSV/CSV prediction table."
        ),
    )
    parser.add_argument(
        "input_path",
        help=(
            "Path to a topiary predict-proteome archive directory or a flat "
            "Parquet/TSV/CSV proteome prediction table."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination directory for proteome_report.pdf, figures/*.png, and proteome_report_summary.json.",
    )
    parser.add_argument(
        "--sample-id",
        default=None,
        help="Display identifier for the sample or cohort (inferred from manifest or filename when omitted).",
    )
    parser.add_argument(
        "--ms-col",
        default=None,
        help="Explicit binary mass-spectrometry detection column name (auto-detected when omitted).",
    )
    parser.add_argument(
        "--exclude-alleles",
        nargs="+",
        default=None,
        help="Additional MHC alleles to mask/exclude as LOH or unexpressed (space- or comma-separated).",
    )
    parser.add_argument(
        "--auto-loh",
        dest="auto_loh",
        action="store_true",
        default=True,
        help="Automatically detect and mask severely depleted / functionally lost MHC alleles in MS mode (default).",
    )
    parser.add_argument(
        "--no-auto-loh",
        dest="auto_loh",
        action="store_false",
        help="Disable automatic LOH allele masking (still runs the allele depletion audit).",
    )
    parser.add_argument(
        "--target-prevalence",
        type=float,
        default=0.0025,
        help="Reference prevalence for analytical prevalence-matched AUPRC and P@k (default: 0.0025 = 0.25%%).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=500,
        help="Top-k cutoff for precision@k evaluation (default: 500).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution in DPI for independent PNG figures (default: 300).",
    )
    return parser


def report_main(args_list: list[str] | None = None) -> int:
    """Entry point for ``topiary proteome-report``."""
    from ..proteome.report import generate_proteome_report

    parser = create_proteome_report_arg_parser()
    if args_list is None:
        args_list = sys.argv[1:]
    argcomplete.autocomplete(parser)
    args = parser.parse_args(args_list)

    try:
        in_p = Path(args.input_path).expanduser()
        out_p = Path(args.output_dir).expanduser()
        if in_p.is_file():
            validate_output_paths(
                [PlannedOutput(label="--output-dir", path=str(out_p), is_dir=True)],
                [("input_path", in_p, False)],
            )
        elif in_p.is_dir():
            # Allow writing into a subdirectory such as <archive>/report/, while
            # refusing to write directly into the archive root or an enclosing parent.
            in_resolved = in_p.resolve()
            out_resolved = out_p.resolve()
            if out_resolved == in_resolved or out_resolved in in_resolved.parents:
                raise ValueError(
                    f"--output-dir ({out_p}) must not overwrite or enclose input archive directory ({in_p})."
                )
        res = generate_proteome_report(
            in_p,
            out_p,
            sample_id=args.sample_id,
            ms_col=args.ms_col,
            exclude_alleles=args.exclude_alleles,
            auto_loh=bool(args.auto_loh),
            target_prevalence=float(args.target_prevalence),
            top_k=int(args.top_k),
            dpi=int(args.dpi),
        )
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: error: {exc}\n")

    print(
        f"Wrote proteome report ({res.mode}) to {res.pdf_path} "
        f"({len(res.figure_paths)} figure(s) in {res.output_dir / 'figures'}, "
        f"summary in {res.summary_json_path})",
        file=sys.stderr,
    )
    return 0
