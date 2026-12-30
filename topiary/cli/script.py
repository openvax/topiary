# PYTHON_ARGCOMPLETE_OK
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""
Script to generate epitope predictions from somatic cancer variants
and (optionally) tumor RNA-seq data.

Example usage:
    topiary \
        --predictor netmhcpan \
        --alleles-file HLA.txt \
        --vcf somatic.vcf \
        --gene-expression genes.fpkm_tracking \
        --transcript-expression isoforms.fpkm_tracking \
        --ic50-cutoff 500 \
        --percentile-cutoff 2 \
        --output-csv results.csv
"""

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shutil
import sys

import argcomplete

from ..path_safety import PlannedOutput, validate_output_paths
from .args import (
    CommandLineError,
    _has_prediction_input,
    arg_parser,
    TOPIARY_CLI_PREDICTORS,
    predict_epitopes_from_args,
)
from .cached_predictor import cached_predictor_in_use
from .commands import (
    CLI_COMMANDS_BY_NAME,
    build_completion_parser,
    dispatch_command,
    format_command_index,
    is_completing,
)
from .help import HelpArgumentParser, style_help
from .outputs import print_default_columns, write_outputs
from .targets import target_output_requested


def parse_args(args_list=None):
    if args_list is None:
        args_list = sys.argv[1:]
    argcomplete.autocomplete(build_completion_parser(arg_parser))
    return arg_parser.parse_args(args_list)


def create_list_predictors_parser():
    """Build the ``topiary list-predictors`` argument parser."""
    return HelpArgumentParser(
        prog="topiary list-predictors",
        description="List predictor names and aliases offline.",
    )


def run_list_predictors(args_list=None):
    """Entry point for ``topiary list-predictors``."""
    from mhctools.cli.integrations import format_predictor_catalog

    parser = create_list_predictors_parser()
    if args_list is None:
        args_list = sys.argv[1:]
    argcomplete.autocomplete(parser)
    parser.parse_args(args_list)
    print(format_predictor_catalog(extra_predictors=TOPIARY_CLI_PREDICTORS))
    return 0


def create_list_columns_parser():
    """Build the ``topiary list-columns`` argument parser."""
    return HelpArgumentParser(
        prog="topiary list-columns",
        description="List available output columns.",
        add_help=False,
        parents=[arg_parser],
    )


def run_list_columns(args_list=None):
    """Entry point for ``topiary list-columns``."""
    parser = create_list_columns_parser()
    if args_list is None:
        args_list = sys.argv[1:]
    argcomplete.autocomplete(parser)
    args = parser.parse_args(["--print-columns", *args_list])
    try:
        print_default_columns(args)
    except actionable_error_types() as e:
        _exit_with_error(format_actionable_error(e))
    return 0


def _exit_with_error(message):
    """Report a failure topiary detected: one line on stderr, exit 1.

    argparse's own errors keep its usage block and exit status 2, which
    mean the command line itself is malformed. Everything found after
    parsing (a missing input, an unparseable allele, a predictor not set
    up, an output that can't be written) exits 1 without the usage block,
    so the message stays visible and scripts can tell the two apart (#310).
    """
    arg_parser.exit(1, f"{arg_parser.prog}: error: {message}\n")


def actionable_error_types():
    """Return the tuple of actionable exception classes for CLI error reporting.

    Each type names something the caller can act on: a missing input file, a
    bad argument, a missing optional dependency, an allele ``mhcgnomes``
    cannot parse, predictor setup still to finish, or a cache that cannot
    answer for a peptide.

    The list is narrow deliberately: bare ``KeyError`` would swallow an
    unrelated dict-lookup bug, and ``RuntimeError`` would swallow
    ``NotImplementedError`` or ``RecursionError``. Optional heavy exception
    classes are looked up from already-loaded modules so parser construction
    and tab completion never trigger heavy imports.
    """
    types = [OSError, ValueError, ImportError]
    mhcgnomes_errors = sys.modules.get("mhcgnomes.errors")
    if mhcgnomes_errors is not None:
        parse_error = getattr(mhcgnomes_errors, "ParseError", None)
        if isinstance(parse_error, type) and issubclass(parse_error, Exception):
            types.append(parse_error)
    cached_module = sys.modules.get("topiary.cached")
    if cached_module is not None:
        for name in ("PredictorSetupError", "CachedPredictorCoverageError"):
            err_type = getattr(cached_module, name, None)
            if isinstance(err_type, type) and issubclass(err_type, Exception):
                types.append(err_type)
    return tuple(types)


def format_actionable_error(error):
    """Format one user-facing error line for an actionable CLI failure.

    ``str`` suits every actionable type: ``CachedPredictorCoverageError``
    defines ``__str__``, so its message arrives without ``KeyError``'s repr
    quoting (#296, #302, #304). An ``mhcgnomes`` allele parse error says
    which kind of input it was about, since ``mhcgnomes``'s own text only
    names the string. Topiary's own :class:`topiary.AlleleError` is a
    ``ValueError`` whose message already says that, so it passes through
    unchanged.
    """
    message = str(error) or type(error).__name__
    mhcgnomes_errors = sys.modules.get("mhcgnomes.errors")
    parse_error = (
        getattr(mhcgnomes_errors, "ParseError", None)
        if mhcgnomes_errors is not None
        else None
    )
    if isinstance(parse_error, type) and isinstance(error, parse_error):
        return f"could not parse MHC allele: {message}"
    return message


# Single source of truth for every CLI output path flag:
# (attr_name, cli_flag, is_dir, allow_stdout)
_CLI_OUTPUT_SPECS = (
    ("output_csv", "--output-csv", False, True),
    ("output_html", "--output-html", False, False),
    ("output_provenance", "--output-provenance", False, False),
    ("output_fragments", "--output-fragments", False, False),
    ("output_variants", "--output-variants", False, False),
    ("output_variant_exons", "--output-variant-exons", False, False),
    ("output_effects_json", "--output-effects-json", False, False),
    ("output_isovar_dir", "--output-isovar-dir", True, False),
    ("cache_miss_report", "--cache-miss-report", False, False),
)

_CLI_OUTPUT_ATTRS = frozenset(attr for attr, _, _, _ in _CLI_OUTPUT_SPECS)

_CLI_EXPRESSION_SPEC_ATTRS = frozenset(
    {"gene_expression", "transcript_expression", "variant_expression"}
)

# Flags that always name filesystem inputs (even before existence checks)
_CLI_STRICT_INPUT_ATTRS = frozenset({
    "fasta", "peptide_fasta", "peptide_csv", "sequence_csv",
    "vcf", "maf", "json_variants", "interval_list", "regions",
    "germline_vcf", "phase_vcf", "genome_fasta",
    "bam", "normal_bam", "cram_reference", "normal_cram_reference",
    "input_isovar", "external_input", "fusions",
    "apm_expression", "mhc_alleles_file", "mhc_cache_file",
    "mhc_cache_directory", "exclude_fasta", "nearest_self_fasta",
})

# Flags that accept either a preset/program name or a filesystem path
_CLI_MAYBE_PATH_INPUT_ATTRS = frozenset({
    "nc_orf_catalog", "selection_policy", "nearest_self_oncoref",
    "mhc_predictor_path", "mhc_predictor_models_path", "mixmhcpred_python",
})


def _cli_input_paths(args) -> list[tuple[str, Path, bool]]:
    """Collect every input file/directory path referenced by CLI arguments."""
    from ..rna.expression_loader import parse_expression_spec

    inputs: list[tuple[str, Path, bool]] = []
    for name, values in vars(args).items():
        if name in _CLI_OUTPUT_ATTRS or values is None:
            continue
        flag = "--" + name.replace("_", "-")
        items = values if isinstance(values, (list, tuple)) else [values]
        if name in _CLI_EXPRESSION_SPEC_ATTRS:
            for item in items:
                if not isinstance(item, str) or not item or item == "-":
                    continue
                try:
                    _, filepath, _, _ = parse_expression_spec(item)
                except ValueError:
                    filepath = item
                candidate = Path(filepath).expanduser()
                inputs.append((flag, candidate, candidate.is_dir()))
            continue
        is_strict = name in _CLI_STRICT_INPUT_ATTRS or name.endswith(
            ("_file", "_files", "_csv", "_fasta", "_directory")
        )
        is_maybe = name in _CLI_MAYBE_PATH_INPUT_ATTRS or name.endswith("_path")
        if not (is_strict or is_maybe):
            continue
        for item in items:
            if not isinstance(item, str) or not item or item == "-":
                continue
            candidate = Path(item).expanduser()
            if is_strict or candidate.exists():
                is_dir = name == "mhc_cache_directory" or candidate.is_dir()
                inputs.append((flag, candidate, is_dir))
    return inputs


def validate_cli_output_paths(args) -> dict[str, Path]:
    """Validate all planned CLI outputs against all inputs and one another (#937)."""
    outputs = [
        PlannedOutput(
            label=flag,
            path=getattr(args, attr, None),
            is_dir=is_dir,
            allow_stdout=allow_stdout,
        )
        for attr, flag, is_dir, allow_stdout in _CLI_OUTPUT_SPECS
    ]
    return validate_output_paths(
        outputs,
        _cli_input_paths(args),
        error_type=CommandLineError,
    )


def _report_path(args, field):
    """Validate and resolve a single CLI output path field (delegates to shared preflight)."""
    value = getattr(args, field, None)
    if value is None:
        return None
    resolved = validate_cli_output_paths(args)
    flag = "--" + field.replace("_", "-")
    return resolved.get(flag)


def _check_paths_before_predicting(args):
    """Fail in the first second on paths that would fail after the run.

    Predicting can take minutes, and an unwritable output used to surface
    only when the results were about to be saved (#310).
    """
    for attr, flag, is_dir, allow_stdout in _CLI_OUTPUT_SPECS:
        if is_dir:
            continue
        value = getattr(args, attr, None)
        if not value or (allow_stdout and value == "-"):
            continue
        path = Path(value).expanduser()
        if path.is_dir():
            raise ValueError(f"{flag} {value} is a directory")
        if not path.parent.is_dir():
            raise ValueError(f"{flag} {value}: directory {path.parent} does not exist")
        if not os.access(path if path.exists() else path.parent, os.W_OK):
            raise ValueError(f"{flag} {value} is not writable")
    # A model directory, an executable, or a program name on PATH: mhctools
    # accepts all three, and fails only after loading everything else.
    program = getattr(args, "mhc_predictor_path", None)
    if program and not (Path(program).expanduser().exists() or shutil.which(program)):
        raise ValueError(
            f"--mhc-predictor-path {program} is not an existing file or directory, "
            "or a program on PATH")


def main(args_list=None):
    """
    Script entry-point to predict neo-epitopes from genomic variants using
    Topiary, or dispatch registered subcommands (``predict-proteome``,
    ``proteome-report``, ``list-predictors``, ``list-columns``).
    """
    if args_list is None and is_completing():
        argcomplete.autocomplete(build_completion_parser(arg_parser))

    effective_args = sys.argv[1:] if args_list is None else list(args_list)
    if not effective_args:
        sys.stdout.write(style_help(format_command_index(prog=arg_parser.prog), sys.stdout))
        return 0
    if effective_args[0] in CLI_COMMANDS_BY_NAME:
        return dispatch_command(effective_args[0], effective_args[1:])

    args = parse_args(effective_args)
    if (
        getattr(args, "print_columns", False)
        and not _has_prediction_input(args)
        and not cached_predictor_in_use(args)
        and not getattr(args, "mhc_predictor", None)
    ):
        try:
            print_default_columns(args)
        except actionable_error_types() as e:
            _exit_with_error(format_actionable_error(e))
        return 0
    cache_misses = []
    try:
        resolved_outputs = validate_cli_output_paths(args)
        report_path = resolved_outputs.get("--cache-miss-report")
        _check_paths_before_predicting(args)
        # Predictor and input-reader progress belongs with diagnostics; stdout
        # is reserved for the result table, including parseable CSV pipelines.
        with redirect_stdout(sys.stderr):
            df = predict_epitopes_from_args(args)
        if report_path is not None:
            from ..serialization import normalize_python_types

            cache_misses = df.attrs["topiary_cache_misses"]
            report_path.write_text(json.dumps(normalize_python_types(dict(
                schema="topiary.cache_miss_report.v1", complete=not cache_misses,
                scope="skipped_model_input_pairs", prediction_rows=len(df), failures=cache_misses,
            )), indent=2) + "\n")
    except CommandLineError as e:
        # A ValueError subclass, so it must precede the general clause.
        arg_parser.error(str(e))
    except actionable_error_types() as e:
        _exit_with_error(format_actionable_error(e))
    try:
        write_outputs(df, args)
        sys.stdout.flush()
    except BrokenPipeError:
        # A consumer such as `head` may stop before all rows are written.
        # Redirect the descriptor so Python's final flush cannot fail again.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 3 if cache_misses else 0
    except actionable_error_types() as e:
        # BrokenPipeError is an OSError, so it must stay the first clause.
        _exit_with_error(format_actionable_error(e))

    fragments_only = (
        target_output_requested(args)
        and not cached_predictor_in_use(args)
        and not getattr(args, "mhc_predictor", None)
        and not getattr(args, "external_input", None)
    )
    if not (fragments_only and df.empty):
        from ..ranking import stated_values

        counts = []
        for column, label in (("peptide", "unique peptide"), ("allele", "named allele")):
            count = df.loc[stated_values(df[column]), column].nunique() if column in df else 0
            counts.append(f"{count} {label}{'' if count == 1 else 's'}")
        print(
            f"{len(df)} prediction row{'' if len(df) == 1 else 's'} "
            f"({', '.join(counts)})", file=sys.stderr,
        )
        if df.empty:
            print("No prediction rows to display or save.", file=sys.stderr)
    if cache_misses:
        print(f"Partial result: {len(cache_misses)} model/input pair(s) skipped; "
              f"see {report_path}. Exit status 3.", file=sys.stderr)
    return 3 if cache_misses else 0
