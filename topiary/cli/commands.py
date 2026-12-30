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

"""Shared registry, help formatting, dispatch, and lazy tab completion for Topiary CLI commands (#1015)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
import os
from typing import Any

import argcomplete

from .help import HelpArgumentParser


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Declarative specification for one top-level ``topiary`` subcommand."""

    name: str
    description: str
    handler_module: str
    handler_attr: str
    parser_module: str
    parser_attr: str
    usage_suffix: str = ""


#: Single source of truth for top-level Topiary subcommands (dispatch, help, and completion).
CLI_COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec(
        name="predict-proteome",
        description="Whole-proteome, cell-line, and multi-species scans (Parquet + runplz cloud DAG)",
        handler_module="topiary.cli.proteome",
        handler_attr="main",
        parser_module="topiary.cli.proteome",
        parser_attr="create_proteome_arg_parser",
        usage_suffix=" ...",
    ),
    CommandSpec(
        name="proteome-report",
        description="Generate PDF, PNG, and JSON reports from a proteome prediction archive",
        handler_module="topiary.cli.proteome",
        handler_attr="report_main",
        parser_module="topiary.cli.proteome",
        parser_attr="create_proteome_report_arg_parser",
        usage_suffix=" ...",
    ),
    CommandSpec(
        name="list-predictors",
        description="List all available MHC and antigen-processing predictors",
        handler_module="topiary.cli.script",
        handler_attr="run_list_predictors",
        parser_module="topiary.cli.script",
        parser_attr="create_list_predictors_parser",
    ),
    CommandSpec(
        name="list-columns",
        description="List available output columns",
        handler_module="topiary.cli.script",
        handler_attr="run_list_columns",
        parser_module="topiary.cli.script",
        parser_attr="create_list_columns_parser",
    ),
)

CLI_COMMANDS_BY_NAME: dict[str, CommandSpec] = {spec.name: spec for spec in CLI_COMMANDS}


def format_subcommand_usage(prog: str = "%(prog)s") -> str:
    """Format the two-line top-level usage block derived from :data:`CLI_COMMANDS`."""
    names = ",".join(spec.name for spec in CLI_COMMANDS)
    return f"{prog} [OPTIONS]\n       {prog} {{{names}}} [OPTIONS]"


def format_subcommand_section(prog: str = "topiary") -> str:
    """Format the aligned ``Subcommands:`` listing derived from :data:`CLI_COMMANDS`."""
    labels = [f"{prog} {spec.name}{spec.usage_suffix}" for spec in CLI_COMMANDS]
    width = max(len(label) for label in labels) + 2
    lines = ["Subcommands:"]
    for label, spec in zip(labels, CLI_COMMANDS, strict=True):
        lines.append(f"  {label:<{width}}{spec.description}")
    return "\n".join(lines)


def format_subcommand_help_hint(prog: str = "topiary") -> str:
    """Format the epilog hint listing every registered subcommand."""
    cmds = [
        f"'{prog} {spec.name} --help'"
        if spec.usage_suffix
        else f"'{prog} {spec.name}'"
        for spec in CLI_COMMANDS
    ]
    if len(cmds) > 1:
        joined = ", ".join(cmds[:-1]) + ", or " + cmds[-1]
    else:
        joined = cmds[0]
    return f"Run {joined} for subcommand details."


def format_command_index(prog: str = "topiary") -> str:
    """Format the concise index printed on bare ``topiary`` invocation (stdout, exit 0)."""
    usage_text = format_subcommand_usage(prog=prog)
    return (
        f"usage: {usage_text}\n\n"
        "Predict, filter, and rank MHC-presented peptides from variants, RNA, fusions, or sequences.\n\n"
        f"{format_subcommand_section(prog=prog)}\n\n"
        "Examples:\n"
        f"  {prog} --predictor mhcflurry --mhc-alleles HLA-A*02:01 --vcf tumor.vcf --output-csv neoantigens.tsv\n"
        f"  {prog} predict-proteome --species human --ensembl-release 115 --allele-panels broad-human --output-dir ./archive\n"
        f"  {prog} proteome-report ./archive --output-dir ./archive/report\n\n"
        f"Run '{prog} --help' for all variant, RNA, sequence, filtering, and ranking options.\n"
        f"{format_subcommand_help_hint(prog=prog)}\n"
    )


def is_completing(environ: Mapping[str, str] | None = None) -> bool:
    """Return True when this process is answering an ``argcomplete`` completion request."""
    env = os.environ if environ is None else environ
    return "_ARGCOMPLETE" in env


def completing_subcommand(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the registered subcommand already typed on ``COMP_LINE``, or ``None``.

    Returns a command name from :data:`CLI_COMMANDS_BY_NAME` only once the
    cursor has moved past that command token so completing ``topiary prot``
    still suggests ``proteome-report`` without importing its module.
    """
    env = os.environ if environ is None else environ
    if not is_completing(env):
        return None
    comp_line = env.get("COMP_LINE", "")
    comp_point = int(env.get("COMP_POINT", len(comp_line)))
    words = argcomplete.split_line(comp_line, comp_point)[3]
    offset = max(0, int(env["_ARGCOMPLETE"]) - 1)
    words = words[offset:]
    if len(words) > 1 and words[1] in CLI_COMMANDS_BY_NAME:
        return words[1]
    return None


def load_command_parser(name: str) -> HelpArgumentParser:
    """Lazily import and construct the argument parser for subcommand *name*."""
    spec = CLI_COMMANDS_BY_NAME[name]
    mod = import_module(spec.parser_module)
    factory = getattr(mod, spec.parser_attr)
    return factory()


def dispatch_command(name: str, args_list: list[str]) -> int:
    """Lazily import and execute the handler for subcommand *name*."""
    spec = CLI_COMMANDS_BY_NAME[name]
    mod = import_module(spec.handler_module)
    handler = getattr(mod, spec.handler_attr)
    result = handler(args_list)
    return 0 if result is None else int(result)


def build_completion_parser(
    root_parser: Any,
    environ: Mapping[str, str] | None = None,
) -> HelpArgumentParser:
    """Build the import-light parser that answers an ``argcomplete`` request.

    - When a known subcommand is already selected on ``COMP_LINE`` (for example
      ``topiary proteome-report --`` or ``topiary predict-proteome --``), ONLY
      that subcommand's parser is lazily imported and attached so root options
      such as ``--vcf`` never leak into subcommand completion.
    - Otherwise, attaches all root flag-first options alongside lightweight
      subparser entries for every command in :data:`CLI_COMMANDS`, so both
      ``topiary li`` / ``topiary pred`` / ``topiary prot`` and ``topiary --mhc-``
      complete without importing heavy libraries.
    """
    selected = completing_subcommand(environ)
    if selected is not None:
        sub_parser = load_command_parser(selected)
        parser = HelpArgumentParser(prog=root_parser.prog, add_help=False)
        subparsers = parser.add_subparsers(dest="_command", metavar="COMMAND")
        subparsers.add_parser(
            selected,
            help=CLI_COMMANDS_BY_NAME[selected].description,
            add_help=False,
            parents=[sub_parser],
        )
        return parser

    parser = HelpArgumentParser(
        prog=root_parser.prog,
        add_help=False,
        parents=[root_parser],
    )
    subparsers = parser.add_subparsers(dest="_command", metavar="COMMAND")
    for spec in CLI_COMMANDS:
        subparsers.add_parser(spec.name, help=spec.description, add_help=False)
    return parser


__all__ = [
    "CLI_COMMANDS",
    "CLI_COMMANDS_BY_NAME",
    "CommandSpec",
    "build_completion_parser",
    "completing_subcommand",
    "dispatch_command",
    "format_command_index",
    "format_subcommand_help_hint",
    "format_subcommand_section",
    "format_subcommand_usage",
    "is_completing",
    "load_command_parser",
]
