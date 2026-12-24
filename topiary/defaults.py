"""Public Topiary defaults shared by prediction and downstream integrations."""

DEFAULT_REFERENCE_FALLBACK = "never"
REFERENCE_FALLBACK_MODES = ("never", "rna_alt", "always")
DEFAULT_MIN_RNA_ALT_READS = 1

# Class I lengths include validated 12-mers such as COLO829 CDKN2A (#719).
DEFAULT_CLASS1_EPITOPE_LENGTHS = (8, 9, 10, 11, 12)
# DNA padding covers every placement around a substitution. RNA uses Isovar.
DEFAULT_PROTEIN_SEQUENCE_LENGTH = 2 * max(DEFAULT_CLASS1_EPITOPE_LENGTHS) - 1
