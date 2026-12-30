"""Public Topiary defaults shared by prediction, CLI parsers, and downstream integrations."""

DEFAULT_REFERENCE_FALLBACK = "never"
REFERENCE_FALLBACK_MODES = ("never", "rna_alt", "always")
DEFAULT_MIN_RNA_ALT_READS = 1

# Class I lengths include validated 12-mers such as COLO829 CDKN2A (#719).
DEFAULT_CLASS1_EPITOPE_LENGTHS = (8, 9, 10, 11, 12)
# DNA padding covers every placement around a substitution. RNA uses Isovar.
DEFAULT_PROTEIN_SEQUENCE_LENGTH = 2 * max(DEFAULT_CLASS1_EPITOPE_LENGTHS) - 1

# Proteome CLI / planning choice constants kept dependency-free so shell tab
# completion and --help stay import-light.
VALID_BACKENDS: tuple[str, ...] = (
    "auto",
    "local",
    "docker",
    "modal",
    "brev",
    "ssh",
    "gcp",
    "aws",
    "slurm",
    "colab",
    "cloudflare",
)

VALID_FLOAT_PRECISIONS: tuple[str, ...] = ("float32", "float16", "float64", "preserve")

VALID_TRANSLATION_MODELS: tuple[str, ...] = (
    "auto",
    "simple",
    "joint",
    "table",
    "ribonn",
    "none",
)

#: Multi-model presets covering Class I, Class II, and antigen processing sweeps.
MODEL_PRESETS: dict[str, tuple[str, ...]] = {
    "fast": ("mhcflurry",),
    "class1-core": ("mhcflurry", "mhcprime", "pepsickle"),
    "class1-open": (
        "mhcflurry",
        "mhcflurry-no-flank",
        "mhcprime",
        "caphla-el",
        "caphla-ba",
        "pepsickle",
        "deeptap",
        "eramer",
        "human-tapsmm",
    ),
    "class1-full": (
        "mhcflurry",
        "mhcflurry-no-flank",
        "mhcprime",
        "netmhcpan42-el",
        "netmhcpan42-ba",
        "bigmhc-el",
        "bigmhc-im",
        "caphla-el",
        "caphla-ba",
        "hlapollo",
        "pepsickle",
        "netcleave-i",
        "deeptap",
        "eramer",
        "human-tapsmm",
        "merops",
    ),
    "class2-core": ("netmhciipan43-el", "netmhciipan43-ba"),
    "class2-open": (
        "deepmhciipro-el",
        "deepmhciipro-ba",
        "caphla-el",
        "aegis",
        "hlaiipred",
        "merops",
    ),
    "class2-full": (
        "netmhciipan43-el",
        "netmhciipan43-ba",
        "deepmhciipro-el",
        "deepmhciipro-ba",
        "caphla-el",
        "aegis",
        "hlaiipred",
        "mixmhc2pred",
        "graph-pmhc",
        "merops",
    ),
    "proteome-open": (
        "mhcflurry",
        "mhcflurry-no-flank",
        "mhcprime",
        "spearmint",
        "caphla-el",
        "caphla-ba",
        "deepmhciipro-el",
        "deepmhciipro-ba",
        "aegis",
        "pepsickle",
        "deeptap",
        "eramer",
        "human-tapsmm",
        "merops",
    ),
    "proteome-full": (
        "mhcflurry",
        "mhcflurry-no-flank",
        "mhcprime",
        "spearmint",
        "netmhcpan42-el",
        "netmhcpan42-ba",
        "netmhcstabpan",
        "bigmhc-el",
        "bigmhc-im",
        "caphla-el",
        "caphla-ba",
        "hlapollo",
        "netmhciipan43-el",
        "netmhciipan43-ba",
        "deepmhciipro-el",
        "deepmhciipro-ba",
        "aegis",
        "mixmhc2pred",
        "pepsickle",
        "netcleave-i",
        "deeptap",
        "eramer",
        "human-tapsmm",
        "merops",
    ),
    "processing-full": (
        "pepsickle",
        "netcleave-i",
        "deeptap",
        "eramer",
        "human-tapsmm",
        "merops",
    ),
}

_PEPSICKLE_FACTOR_EXPR = (
    "peptide_view(processing['pepsickle'].score).fillna(1.0).clip(0.05, 1.0) ** 0.15"
)
_OPEN_SOURCE_CORE_EXPR = (
    "where(mhc_gene == 'C', 0.50, 1.0) * "
    "inv_rank_geomean(presentation['mhcflurry'].rank, presentation['mhcprime'].rank, "
    "floor=0.01, weights=[0.50, 0.50]) * "
    + _PEPSICKLE_FACTOR_EXPR
)

RANKING_PRESETS: dict[str, str] = {
    "open-source-default": (
        _OPEN_SOURCE_CORE_EXPR + " * (1 + relative_protein_synthesis_rate).log2()"
    ),
    "open-source-3model": (
        "where(mhc_gene == 'C', 0.50, 1.0) * "
        "inv_rank_geomean(presentation['mhcflurry'].rank, presentation['mhcprime'].rank, "
        "presentation['bigmhc'].rank, floor=0.01, weights=[0.43, 0.43, 0.14]) * "
        + _PEPSICKLE_FACTOR_EXPR
        + " * (1 + relative_protein_synthesis_rate).log2()"
    ),
    "explicit-cysteine-rescue": (
        "where(count('C') > 0, "
        "0.50 * "
        + _OPEN_SOURCE_CORE_EXPR
        + " + 0.50 * where(mhc_gene == 'C', 0.50, 1.0) * affinity['netmhcpan'].rank.inv_rank(0.01), "
        + _OPEN_SOURCE_CORE_EXPR
        + ") * (1 + relative_protein_synthesis_rate).log2()"
    ),
    "three-model-equal": (
        "where(mhc_gene == 'C', 0.50, 1.0) * "
        "inv_rank_geomean(presentation['mhcflurry'].rank, presentation['mhcprime'].rank, "
        "presentation['hlapollo'].rank, floor=0.01) * "
        + _PEPSICKLE_FACTOR_EXPR
        + " * (1 + relative_protein_synthesis_rate).log2()"
    ),
    "pan-mammalian": (
        "where(mhc_gene == 'C', 0.50, 1.0) * "
        "inv_rank_geomean(presentation['mhcflurry'].rank, presentation['netmhcpan'].rank, "
        "floor=0.01, weights=[0.50, 0.50]) * "
        + _PEPSICKLE_FACTOR_EXPR
        + " * (1 + relative_protein_synthesis_rate).log2()"
    ),
    "mhcflurry-synthesis": (
        "where(mhc_gene == 'C', 0.50, 1.0) * "
        "presentation['mhcflurry'].rank.inv_rank(0.01) * "
        "(1 + relative_protein_synthesis_rate).log2()"
    ),
}
