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
Commandline arguments related to epitope filtering
"""

def add_filter_args(arg_parser):
    filter_group = arg_parser.add_argument_group(
        title="Filtering Options",
        description="Criteria for removing epitopes from results",
    )

    filter_group.add_argument(
        "--ic50-cutoff",
        help="Drop epitopes with predicted IC50 nM affinity above this value",
        default=None,
        type=float,
    )

    filter_group.add_argument(
        "--percentile-cutoff",
        help="Drop epitopes with predicted IC50 percentile rank above this value",
        default=None,
        type=float,
    )

    filter_group.add_argument(
        "--only-novel-epitopes",
        help=("Keep epitopes overlapping known mutation or junction targets. "
              "Exclude peptides with unknown overlap. This does not check the self-proteome."),
        default=False,
        action="store_true",
    )

    filter_group.add_argument(
        "--presentation-cutoff",
        help=(
            "Drop epitopes with presentation (EL) percentile rank above "
            "this value. Only applies to predictors that produce "
            "pMHC_presentation scores (e.g. NetMHCpan 4.1+)."
        ),
        default=None,
        type=float,
    )

    filter_group.add_argument(
        "--filter-logic",
        help="How to combine multiple filter criteria: 'any' (OR) or 'all' (AND)",
        choices=["any", "all"],
        default="any",
    )

    filter_group.add_argument(
        "--sort-by",
        help=(
            "Sort expression or comma-separated fallback sort keys. "
            "Simple: 'el,ba' sorts by presentation, falling back to affinity. "
            "Expression: '0.5 * affinity.descending_cdf(500, 200) + "
            "0.5 * presentation.score.ascending_cdf(0.5, 0.3)'. "
            "Transforms: ascending_cdf, descending_cdf, logistic, clip, "
            "hinge, log, log2, log10, log1p, exp, sqrt. "
            "Aggregations: mean, geomean, minimum, maximum, median."
        ),
        default=None,
        type=str,
    )

    filter_group.add_argument(
        "--predict-wt",
        help=(
            "For variant-derived predictions, score populated wildtype "
            "peptides with the configured MHC model(s), so --filter-by and "
            "--sort-by can read the wt scope: wt.affinity, wt.affinity.rank, "
            "wt.affinity.score, wt.presentation. Note the dot: 'wt_affinity' "
            "means affinity from a predictor named 'wt' instead, and fails."
        ),
        default=False,
        action="store_true",
    )

    filter_group.add_argument(
        "--sort-direction",
        help=(
            "Sort direction for --sort-by: 'asc', 'desc', or 'auto'. "
            "'auto' sorts raw affinity values and percentile ranks ascending "
            "(DSL keys such as 'affinity' and 'affinity.rank', and the "
            "percentile_rank output column in any scope, e.g. "
            "'percentile_rank' or 'wt_percentile_rank'), "
            "and sorts everything else descending."
        ),
        choices=["auto", "asc", "desc"],
        default="auto",
    )

    filter_group.add_argument(
        "--filter-by",
        help=(
            "Filter expression. Examples: "
            "'affinity <= 500', "
            "'affinity <= 500 | el.rank <= 2', "
            "'ba <= 500 & gene_tpm >= 5'. "
            "Overrides --ic50-cutoff, --percentile-cutoff, --presentation-cutoff."
        ),
        default=None,
        type=str,
    )

    filter_group.add_argument(
        "--selection-policy",
        metavar="POLICY",
        help=(
            "Apply a built-in SelectionPolicy preset (for example "
            "'class1_rna_precision', 'class1_rna_high_sensitivity', "
            "'class1_rna_high_sensitivity:tap_gate', 'class1_dna_only', "
            "'class1_dna_only:netmhcpan_el', 'class1_dna_only:netmhcpan_el:mechanistic') "
            "or a saved SelectionPolicy JSON file. Cannot be combined with "
            "--filter-by, --sort-by, --sort-direction, or cutoff flags."
        ),
        default=None,
        type=str,
    )

    return filter_group
