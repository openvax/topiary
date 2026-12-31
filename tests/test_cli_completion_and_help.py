"""Tests for CLI argcomplete tab completion, import-light startup, and help styling (#588)."""

import io
import os
from pathlib import Path
import pty
import re
import select
import subprocess
import sys
import textwrap

import pytest

from topiary.cli.args import arg_parser, create_arg_parser
from topiary.cli.help import (
    ANSI_BOLD,
    ANSI_BOLD_CYAN,
    ANSI_CYAN,
    ANSI_DIM,
    ANSI_RESET,
    ANSI_YELLOW,
    HelpArgumentParser,
    HelpFormatter,
    classify_status,
    color_enabled,
    style_help,
    style_status,
    style_table_header,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

HEAVY_MODULES = (
    "pandas",
    "numpy",
    "pyarrow",
    "torch",
    "mhcflurry",
    "pyensembl",
    "pysam",
    "scipy",
    "mhcgnomes",
    # CLI construction uses Isovar’s argument definitions, never its RNA engine.
    "isovar.main",
    "isovar.protein_sequence_creator",
    "isovar.read_collector",
    "isovar.isovar_result",
    "pirlygenes",
    "weirdo",
    "gtfparse",
)


class DummyStream(io.StringIO):
    """In-memory text stream with configurable TTY reporting."""

    def __init__(self, *, is_tty):
        super().__init__()
        self._is_tty = is_tty

    def isatty(self):
        return self._is_tty


def _run_argcomplete(tmp_path, comp_line, comp_point=None):
    """Execute ``topiary.cli.script.main`` under argcomplete's subprocess protocol."""
    out_file = tmp_path / "completions.txt"
    if comp_point is None:
        comp_point = len(comp_line)
    env = os.environ.copy()
    env.update(
        {
            "_ARGCOMPLETE": "1",
            "_ARGCOMPLETE_IFS": "\x0b",
            "_ARGCOMPLETE_STDOUT_FILENAME": str(out_file),
            "COMP_LINE": comp_line,
            "COMP_POINT": str(comp_point),
            "COMP_TYPE": "9",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", "from topiary.cli.script import main; main()"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"argcomplete failed (rc={proc.returncode}):\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    if not out_file.exists():
        return []
    raw = out_file.read_text(encoding="utf-8")
    return [item for item in raw.split("\x0b") if item]


def _run_in_pty(cmd, env):
    """Run *cmd* attached to a pseudo-terminal and return decoded stdout/stderr."""
    master_fd, slave_fd = pty.openpty()
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            close_fds=True,
        )
        os.close(slave_fd)
        slave_fd = -1
        chunks = []
        while True:
            ready, _, _ = select.select([master_fd], [], [], 5.0)
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            try:
                data = os.read(master_fd, 4096)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
        proc.wait(timeout=15)
        return proc.returncode, b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        if slave_fd >= 0:
            os.close(slave_fd)
        os.close(master_fd)


# ---------------------------------------------------------------------------
# Packaging & marker requirements
# ---------------------------------------------------------------------------


def test_python_argcomplete_ok_marker_within_first_1024_bytes():
    script_path = REPO_ROOT / "topiary" / "cli" / "script.py"
    head = script_path.read_bytes()[:1024]
    assert b"PYTHON_ARGCOMPLETE_OK" in head


def test_requirements_declares_argcomplete_floor_3():
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert any(re.match(r"^argcomplete\s*>=\s*3\b", dep) for dep in deps), (
        f"Expected argcomplete>=3 in pyproject.toml dependencies, got: {deps}"
    )


# ---------------------------------------------------------------------------
# Subprocess argcomplete tab completion
# ---------------------------------------------------------------------------


def test_argcomplete_completes_mhc_flags(tmp_path):
    completions = _run_argcomplete(tmp_path, "topiary --mhc-")
    assert "--mhc-predictor" in completions
    assert "--mhc-alleles" in completions
    assert "--mhc-cache-file" in completions
    assert "--mhc-cache-format" in completions


def test_argcomplete_includes_host_predictors_after_a_comma(tmp_path):
    completions = _run_argcomplete(tmp_path, "topiary --predictor random,mouse")
    assert [item.rstrip() for item in completions] == ["random,mouse-class1-processing"]


def test_argcomplete_completes_output_and_filter_flags(tmp_path):
    output_completions = _run_argcomplete(tmp_path, "topiary --output-")
    assert "--output-csv" in output_completions
    assert "--output-html" in output_completions
    assert "--output-provenance" in output_completions

    filter_completions = _run_argcomplete(tmp_path, "topiary --filter-")
    assert "--filter-by" in filter_completions
    assert "--filter-logic" in filter_completions


@pytest.mark.parametrize(
    "comp_line,expected",
    [
        ("topiary --filter-logic ", {"any", "all"}),
        ("topiary --exclude-mode ", {"substring", "exact"}),
        ("topiary --sort-direction ", {"auto", "asc", "desc"}),
        ("topiary --protein-x-policy ", {"skip", "windows", "allow"}),
        (
            "topiary --mhc-cache-format ",
            {"topiary_output", "mhcflurry", "tsv", "netmhcpan"},
        ),
    ],
)
def test_argcomplete_completes_flag_choices(tmp_path, comp_line, expected):
    completions = set(_run_argcomplete(tmp_path, comp_line))
    assert expected <= completions, f"Missing {expected - completions} from {completions}"


@pytest.mark.parametrize(
    "comp_line,expected",
    [
        ("topiary li", {"list-predictors", "list-columns"}),
        ("topiary pred", {"predict-proteome"}),
        ("topiary prot", {"proteome-report"}),
    ],
)
def test_argcomplete_completes_subcommand_names(tmp_path, comp_line, expected):
    """Top-level command prefixes suggest registered subcommands (#1015)."""
    completions = {item.strip() for item in _run_argcomplete(tmp_path, comp_line)}
    assert expected <= completions, f"Missing {expected - completions} from {completions}"


def test_argcomplete_completes_subcommand_flags_without_root_options(tmp_path):
    """Subcommand flag completion offers only that subcommand's flags, not root --vcf (#1015)."""
    report_flags = set(_run_argcomplete(tmp_path, "topiary proteome-report --"))
    assert {"--output-dir", "--sample-id", "--auto-loh", "--dpi"} <= report_flags
    assert "--vcf" not in report_flags
    assert "--mhc-predictor" not in report_flags

    proteome_flags = set(_run_argcomplete(tmp_path, "topiary predict-proteome --"))
    assert {"--allele-panels", "--backend", "--output-dir", "--gcp-project"} <= proteome_flags
    assert "--vcf" not in proteome_flags

    backend_choices = set(_run_argcomplete(tmp_path, "topiary predict-proteome --backend "))
    assert {"auto", "local", "gcp", "modal"} <= backend_choices


def test_every_public_command_is_discoverable_in_help_index_and_completion(tmp_path, capsys):
    """Dispatch, --help, bare invocation index, and argcomplete stay in sync (#1015)."""
    from topiary.cli.commands import CLI_COMMANDS
    from topiary.cli.script import main as topiary_cli_main

    # 1. Bare invocation prints the command index to stdout and exits 0
    assert topiary_cli_main([]) == 0
    bare_out = capsys.readouterr()
    assert bare_out.err == ""
    assert "topiary --help" in bare_out.out

    # 2. Full flag-first help lists every registered command
    help_text = create_arg_parser().format_help()

    # 3. Root argcomplete suggests every registered command
    root_completions = {item.strip() for item in _run_argcomplete(tmp_path, "topiary ")}

    for spec in CLI_COMMANDS:
        assert spec.name in bare_out.out, f"{spec.name} missing from bare topiary index"
        assert spec.name in help_text, f"{spec.name} missing from topiary --help"
        assert spec.name in root_completions, f"{spec.name} missing from argcomplete"
        # Every registered subcommand also supports --help cleanly with exit 0
        with pytest.raises(SystemExit) as exc_info:
            topiary_cli_main([spec.name, "--help"])
        assert exc_info.value.code == 0
        sub_help = capsys.readouterr().out
        assert spec.name in sub_help


def test_subprocess_subcommand_completion_stays_import_light():
    """Subcommand parser construction for completion never imports heavy libraries (#1015)."""
    code = textwrap.dedent(
        f"""
        import sys
        from topiary.cli.args import arg_parser
        from topiary.cli.commands import CLI_COMMANDS, build_completion_parser

        for line in (
            "topiary ",
            "topiary li",
            "topiary pred",
            "topiary prot",
            "topiary proteome-report --",
            "topiary predict-proteome --",
            "topiary list-predictors --",
            "topiary list-columns --",
        ):
            env = {{
                "_ARGCOMPLETE": "1",
                "COMP_LINE": line,
                "COMP_POINT": str(len(line)),
            }}
            p = build_completion_parser(arg_parser, env)
            assert p is not None

        assert len(CLI_COMMANDS) >= 4
        heavy = {HEAVY_MODULES!r}
        loaded = [
            name for name in heavy
            if name in sys.modules or any(k.startswith(name + ".") for k in sys.modules)
        ]
        if loaded:
            raise SystemExit(f"Heavy modules imported during subcommand completion: {{loaded}}")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# Import-light startup & lazy topiary/__init__.py
# ---------------------------------------------------------------------------


def test_subprocess_parser_and_script_import_no_heavy_modules():
    code = textwrap.dedent(
        f"""
        import sys
        import argcomplete
        import topiary.cli.script
        from topiary.cli.args import create_arg_parser

        parser = create_arg_parser()
        assert parser.prog == "topiary"

        heavy = {HEAVY_MODULES!r}
        loaded = [
            name for name in heavy
            if name in sys.modules or any(k.startswith(name + ".") for k in sys.modules)
        ]
        if loaded:
            raise SystemExit(f"Heavy modules imported during CLI setup: {{loaded}}")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_subprocess_import_topiary_is_lazy():
    code = textwrap.dedent(
        f"""
        import sys
        import topiary

        assert isinstance(topiary.__version__, str) and topiary.__version__
        assert "TopiaryPredictor" in topiary.__all__
        assert "TopiaryPredictor" in dir(topiary)
        assert set(topiary.__all__) == set(topiary.LAZY_EXPORTS)

        try:
            getattr(topiary, "nonexistent_topiary_symbol_xyz")
        except AttributeError:
            pass
        else:
            raise SystemExit("Expected AttributeError for unknown attribute")

        heavy = {HEAVY_MODULES!r} + ("varcode", "mhctools", "isovar")
        loaded = [
            name for name in heavy
            if name in sys.modules or any(k.startswith(name + ".") for k in sys.modules)
        ]
        if loaded:
            raise SystemExit(f"import topiary eagerly imported: {{loaded}}")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_subprocess_help_version_and_print_columns_stay_import_light():
    for argv in (["--help"], ["--version"], ["--print-columns"], ["list-predictors"], ["list-columns"]):
        code = textwrap.dedent(
            f"""
            import sys
            from topiary.cli.script import main

            try:
                main({argv!r})
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise

            heavy = {HEAVY_MODULES!r}
            loaded = [
                name for name in heavy
                if name in sys.modules or any(k.startswith(name + ".") for k in sys.modules)
            ]
            if loaded:
                raise SystemExit(f"Command {argv!r} imported heavy modules: {{loaded}}")
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# Help styling & table helpers (topiary/cli/help.py)
# ---------------------------------------------------------------------------


def test_color_enabled_respects_tty_no_color_and_term_dumb(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tty = DummyStream(is_tty=True)
    plain = DummyStream(is_tty=False)

    assert color_enabled(tty) is True
    assert color_enabled(plain) is False
    assert color_enabled(None) is False

    monkeypatch.setenv("NO_COLOR", "")
    assert color_enabled(tty) is True

    monkeypatch.setenv("NO_COLOR", "1")
    assert color_enabled(tty) is False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert color_enabled(tty) is False


def test_style_help_uses_single_cyan_hue_on_tty_and_plain_otherwise(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    sample = (
        "usage: topiary [-h] [--vcf VCF]\n"
        "\n"
        "Direct Inputs:\n"
        "  --vcf VCF  Input VCF file (default: None)\n"
        "  -h, --help show this help message\n"
    )
    tty = DummyStream(is_tty=True)
    plain = DummyStream(is_tty=False)

    assert style_help(sample, plain) == sample

    styled = style_help(sample, tty)
    assert f"{ANSI_BOLD}usage:{ANSI_RESET}" in styled
    assert f"{ANSI_BOLD_CYAN}Direct Inputs:{ANSI_RESET}\n" in styled
    assert f"{ANSI_CYAN}--vcf{ANSI_RESET}" in styled
    assert f"{ANSI_CYAN}-h{ANSI_RESET}" in styled
    assert f"{ANSI_CYAN}--help{ANSI_RESET}" in styled
    # Metavars, descriptions, and defaults stay plain.
    assert f"{ANSI_CYAN}VCF{ANSI_RESET}" not in styled
    assert "Input VCF file (default: None)" in styled
    # No bright ANSI colors (90-97) and no second hue.
    assert not re.search(r"\033\[(?:9[0-7]|3[12457]|4[0-7])m", styled)

    monkeypatch.setenv("NO_COLOR", "1")
    assert style_help(sample, tty) == sample

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert style_help(sample, tty) == sample


def test_style_table_header_rules(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tty = DummyStream(is_tty=True)
    plain = DummyStream(is_tty=False)

    assert style_table_header("", tty) == ""
    assert style_table_header("peptide allele\nSIINFEKL A0201\n", plain) == (
        "peptide allele\nSIINFEKL A0201\n"
    )
    assert style_table_header("peptide allele\nSIINFEKL A0201\n", tty) == (
        f"{ANSI_BOLD_CYAN}peptide allele{ANSI_RESET}\nSIINFEKL A0201\n"
    )
    assert style_table_header("peptide allele", tty) == (
        f"{ANSI_BOLD_CYAN}peptide allele{ANSI_RESET}"
    )

    monkeypatch.setenv("NO_COLOR", "1")
    assert style_table_header("peptide allele\nSIINFEKL A0201\n", tty) == (
        "peptide allele\nSIINFEKL A0201\n"
    )


def test_classify_and_style_status_rules(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tty = DummyStream(is_tty=True)
    plain = DummyStream(is_tty=False)

    for absent in ("-", "n/a", "absent", "None", "not applicable"):
        assert classify_status(absent) == "dim"
        assert style_status(absent, tty) == ANSI_DIM + absent + ANSI_RESET
        assert style_status(absent, plain) == absent

    for warning in ("missing", "stale", "error", "warning", "local dna.fa, missing"):
        assert classify_status(warning) == "warning"
        assert style_status(warning, tty) == ANSI_YELLOW + warning + ANSI_RESET
        assert style_status(warning, plain) == warning

    for normal in ("OK", "complete", "ready", "verified"):
        assert classify_status(normal) == "plain"
        assert style_status(normal, tty) == normal
        assert "\033[" not in style_status(normal, tty)

    assert style_status("custom", tty, level="dim") == ANSI_DIM + "custom" + ANSI_RESET
    assert style_status("custom", tty, level="warning") == ANSI_YELLOW + "custom" + ANSI_RESET
    assert style_status("missing", tty, level="plain") == "missing"

    with pytest.raises(ValueError, match="Unknown status level"):
        style_status("custom", tty, level="green")

    monkeypatch.setenv("NO_COLOR", "1")
    assert style_status("missing", tty) == "missing"
    assert style_status("-", tty) == "-"


def test_help_argument_parser_keeps_format_help_plain_and_styles_tty_print(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    assert isinstance(arg_parser, HelpArgumentParser)
    assert arg_parser.formatter_class is HelpFormatter

    # format_help() is always plain text (for docs generation and tests).
    plain_help = arg_parser.format_help()
    assert "\033[" not in plain_help
    assert "usage: topiary" in plain_help
    assert "--mhc-predictor" in plain_help

    # print_help() styles only on a color-capable TTY.
    tty_buf = DummyStream(is_tty=True)
    arg_parser.print_help(file=tty_buf)
    tty_out = tty_buf.getvalue()
    assert f"{ANSI_BOLD}usage:{ANSI_RESET}" in tty_out
    assert f"{ANSI_CYAN}--mhc-predictor{ANSI_RESET}" in tty_out
    assert f"{ANSI_BOLD_CYAN}Direct Inputs:{ANSI_RESET}" in tty_out

    non_tty_buf = DummyStream(is_tty=False)
    arg_parser.print_help(file=non_tty_buf)
    assert "\033[" not in non_tty_buf.getvalue()

    monkeypatch.setenv("NO_COLOR", "1")
    no_color_buf = DummyStream(is_tty=True)
    arg_parser.print_help(file=no_color_buf)
    assert "\033[" not in no_color_buf.getvalue()

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    dumb_buf = DummyStream(is_tty=True)
    arg_parser.print_help(file=dumb_buf)
    assert "\033[" not in dumb_buf.getvalue()


def test_help_argument_parser_disables_native_color_on_python_314(monkeypatch):
    import argparse

    seen_kwargs = {}

    def fake_init(self, *args, **kwargs):
        seen_kwargs.update(kwargs)

    monkeypatch.setattr(sys, "version_info", (3, 14, 0, "final", 0))
    monkeypatch.setattr(argparse.ArgumentParser, "__init__", fake_init)

    HelpArgumentParser(prog="topiary")
    assert seen_kwargs["color"] is False
    assert seen_kwargs["formatter_class"] is HelpFormatter


def test_help_formatter_strips_rst_literals():
    parser = HelpArgumentParser(prog="topiary")
    parser.add_argument("--demo", help="Uses ``foo`` and ``bar`` literals.")
    rendered = parser.format_help()
    assert "``" not in rendered
    assert "Uses foo and bar literals." in rendered


def test_pty_help_output_respects_tty_no_color_and_term_dumb():
    cmd = [sys.executable, "-c", "from topiary.cli.script import main; main(['--help'])"]

    # Piped stdout -> plain text.
    env_plain = os.environ.copy()
    env_plain.pop("NO_COLOR", None)
    env_plain["TERM"] = "xterm-256color"
    piped = subprocess.run(cmd, env=env_plain, capture_output=True, text=True, check=False)
    assert piped.returncode == 0
    assert "\033[" not in piped.stdout

    # Real TTY -> subtle cyan styling.
    rc, tty_out = _run_in_pty(cmd, env_plain)
    assert rc == 0
    assert f"{ANSI_BOLD}usage:{ANSI_RESET}" in tty_out
    assert f"{ANSI_CYAN}--mhc-predictor{ANSI_RESET}" in tty_out
    assert f"{ANSI_BOLD_CYAN}Direct Inputs:{ANSI_RESET}" in tty_out

    # Real TTY + NO_COLOR -> plain text.
    env_no_color = env_plain.copy()
    env_no_color["NO_COLOR"] = "1"
    rc, no_color_out = _run_in_pty(cmd, env_no_color)
    assert rc == 0
    assert "\033[" not in no_color_out

    # Real TTY + TERM=dumb -> plain text.
    env_dumb = env_plain.copy()
    env_dumb["TERM"] = "dumb"
    rc, dumb_out = _run_in_pty(cmd, env_dumb)
    assert rc == 0
    assert "\033[" not in dumb_out


def test_create_arg_parser_returns_help_argument_parser():
    parser = create_arg_parser(
        expression=False,
        mhc=False,
        variants=False,
        protein_changes=False,
    )
    assert isinstance(parser, HelpArgumentParser)
    assert "\033[" not in parser.format_help()


def test_topiary_init_type_checking_aliases_match_lazy_exports():
    """Keep static TYPE_CHECKING imports in exact 1:1 parity with LAZY_EXPORTS."""
    import ast
    import topiary

    init_path = REPO_ROOT / "topiary" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"))

    type_checking_map = {}
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    mod = "." * stmt.level + (stmt.module or "")
                    for alias in stmt.names:
                        asname = alias.asname or alias.name
                        type_checking_map[asname] = (mod, alias.name)

    assert type_checking_map == topiary.LAZY_EXPORTS
    assert set(topiary.__all__) == set(topiary.LAZY_EXPORTS)


def test_cold_import_every_lazy_export_module_has_no_circular_import():
    """Every LAZY_EXPORTS target module and topiary.properties imports cleanly cold (#671)."""
    from concurrent.futures import ThreadPoolExecutor
    import topiary

    cases = [
        "import topiary.properties",
        "from topiary import add_peptide_properties, available_properties, peptide_properties",
        "from topiary import peptide_properties; assert peptide_properties('QAAAAAC', groups=['manufacturability'])['c_terminal_cysteine'] is True",
        "from topiary import Aromaticity",
    ]
    by_mod = {}
    for name, (mod, _attr) in topiary.LAZY_EXPORTS.items():
        by_mod.setdefault(mod, name)
    for _mod, name in sorted(by_mod.items()):
        cases.append(f"from topiary import {name}")

    def _check(code: str) -> tuple[str, int, str]:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        return code, proc.returncode, proc.stderr or proc.stdout

    # Each cold import starts another interpreter, sometimes including torch.
    # The child spends its time importing, so the parent can lend it its slot.
    # Only the controller knows how many additional slots are available.
    workers = min(4, max(1, int(os.environ.get("TOPIARY_IMPORT_WORKERS", "1"))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures = [
            (code, out)
            for code, rc, out in pool.map(_check, cases)
            if rc != 0
        ]
    assert not failures, f"Cold import failures: {failures}"


def test_cli_overhaul_help_structure_and_discovery_subcommands(capsys):
    """Verify #973 CLI help organization, discovery subcommands, output aliases, and retired flags."""
    from topiary.cli.script import main

    help_text = arg_parser.format_help()
    for expected in (
        "Subcommands:",
        "topiary predict-proteome",
        "topiary list-predictors",
        "topiary list-columns",
        "Direct Inputs:",
        "RNA, Fusions & External Reports:",
        "RNA Assembly (Isovar, --bam only):",
        "Self-Proteome Exclusion & Nearest-Self:",
        "Reference, Phasing & Variant Translation:",
        "Variant Audit & Translation Initiation:",
        "Output & Error Handling:",
        "--translation-initiation",
    ):
        assert expected in help_text, f"Missing {expected!r} in topiary --help"

    # Python 3.12 renders `--output-sep CHAR, --output-csv-sep CHAR`, whereas
    # Python 3.13+ omits the repeated metavar (`--output-sep, --output-csv-sep CHAR`) (#1024).
    for opt_token in ("--output", "--output-sep"):
        assert re.search(rf"{re.escape(opt_token)}(?:[\s,])", help_text), (
            f"Missing complete option token {opt_token!r} in topiary --help"
        )

    for retired_or_clutter in (
        "Target ORFs, Hybrid Expression",
        "Protein Changes:",
        "Protein Sequence Options:",
        "Determine coding sequence from RNA:",
        "--compare-normal-dna",
        "--assess-initiation",
        "--titer-weights-dir",
        "--immunoproteasome-weight",
        "--mhc-epitope-lengths",
        "--mixmhcpred-python",
        "--skip-errors",
    ):
        assert retired_or_clutter not in help_text, (
            f"Unexpected retired/suppressed item {retired_or_clutter!r} in topiary --help"
        )

    assert main(["list-predictors"]) == 0
    pred_out = capsys.readouterr().out
    assert "MHC Class I" in pred_out
    assert "MHC Class II" in pred_out
    assert "Allele-independent" in pred_out
    assert "Aliases for default configurations" in pred_out
    assert "mhcflurry" in pred_out
    assert "mouse-class1-processing" in pred_out
    with pytest.raises(SystemExit) as exc:
        main(["list-predictors", "--check"])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err

    assert main(["list-columns"]) == 0
    list_cols_out = capsys.readouterr().out
    assert main(["--print-columns"]) == 0
    print_cols_out = capsys.readouterr().out
    assert list_cols_out == print_cols_out
    assert "peptide" in list_cols_out

    # Canonical output aliases map cleanly to output_csv / output_csv_sep.
    parsed = arg_parser.parse_args(["--output", "results.tsv", "--output-sep", ","])
    assert parsed.output_csv == "results.tsv"
    assert parsed.output_csv_sep == ","

    # Suppressed compatibility aliases still parse without error when invoked.
    compat = arg_parser.parse_args(["--peptide-lengths", "9", "--skip-errors"])
    assert compat.mhc_peptide_lengths == [9]
    assert compat.skip_errors is True

    # Retired flags are cleanly rejected by the parser.
    for bad_argv in (
        ["--mhc-epitope-lengths", "9"],
        ["--compare-normal-dna"],
        ["--assess-initiation"],
        ["--titer"],
        ["--titer-weights-dir", "/tmp/titer"],
        ["--immunoproteasome-weight", "0.5"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            arg_parser.parse_args(bad_argv)
        assert exc_info.value.code == 2


