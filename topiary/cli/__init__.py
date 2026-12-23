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

"""Command-line interface package for Topiary."""



def add_reference_fallback_args(group, *, allow_dna_only=False):
    """Share RNA fallback options while keeping omission distinct for validation."""
    from ..defaults import DEFAULT_MIN_RNA_ALT_READS, DEFAULT_REFERENCE_FALLBACK, REFERENCE_FALLBACK_MODES

    scope = "or when --bam is omitted" if allow_dna_only else "requires --bam"
    group.add_argument(
        "--reference-fallback",
        default=None,
        choices=REFERENCE_FALLBACK_MODES,
        help=f"Policy when Isovar RNA assembly fails ({scope}). "
             f"Default with --bam alone is {DEFAULT_REFERENCE_FALLBACK}. "
             "'rna_alt' requires measured alt reads >= --min-rna-alt-reads. "
             "'always' permits DNA fallback even with zero reads.",
    )
    group.add_argument(
        "--min-rna-alt-reads",
        default=None,
        type=int,
        help="Minimum measured alt RNA reads/fragments required for "
             f"--reference-fallback rna_alt (default: {DEFAULT_MIN_RNA_ALT_READS}).",
    )
