"""Resolve CLI source/reference options independently of presenting MHC.

HLA-transgenic mice are a real use case (Pascolo et al., PMID 9182675).
Species selects sequence annotations, never the predictor's allele vocabulary.
"""

from numbers import Integral


def source_options(args):
    """Normalize the direct-input defaults without opening annotation data."""
    import pyensembl

    species = getattr(args, "species", None)
    return {
        "species": pyensembl.normalize_species_name(
            "human" if species is None else species
        ),
        "release": getattr(args, "ensembl_release", None),
    }


def _genome_species(genome):
    import pyensembl

    species = getattr(genome, "species", None)
    name = getattr(species, "latin_name", species)
    if not name:
        raise ValueError(
            "Cannot establish the input annotation species; select an explicit "
            "--exclude-species / --exclude-ensembl-release background, or use "
            "--exclude-fasta."
        )
    return pyensembl.normalize_species_name(name)


def validate_source_options(args, genomes):
    """Check explicit source assertions against annotations actually loaded."""
    options = source_options(args)
    for genome in genomes:
        if getattr(args, "species", None) is not None:
            actual = _genome_species(genome)
            if actual != options["species"]:
                raise ValueError(
                    "--species %s conflicts with input annotation species %s; "
                    "use --exclude-species for a different background."
                    % (options["species"], actual)
                )
        if options["release"] is not None:
            actual = getattr(genome, "release", None)
            if actual != options["release"]:
                raise ValueError(
                    "--ensembl-release %s conflicts with input annotation release %r; "
                    "use --exclude-ensembl-release for a different background."
                    % (options["release"], actual)
                )


def require_human(options, flag):
    """Reject a human-only data source in the context it would read."""
    if options["species"] != "homo_sapiens":
        raise ValueError(
            "%s uses human-only membership data; requested species is %s. "
            "Use species-appropriate sequences instead." % (flag, options["species"])
        )


def require_cta_species(options, flag):
    """Reject a species without packaged OncoRef CTA membership."""
    from ..sources import ONCOREF_CTA_SPECIES, canonical_cta_species

    if canonical_cta_species(options["species"]) is None:
        raise ValueError(
            "%s uses packaged OncoRef CTA membership (%s); requested species is %s. "
            "Use species-appropriate sequences instead."
            % (flag, ", ".join(ONCOREF_CTA_SPECIES), options["species"])
        )


def require_release(options, flag):
    """Only human has a documented default numbered Ensembl release."""
    if options["release"] is None and options["species"] != "homo_sapiens":
        raise ValueError(
            "Species %s requires an explicit %s." % (options["species"], flag)
        )


def has_builtin_exclusions(args):
    return any(
        getattr(args, name, None)
        for name in ("exclude_ensembl", "exclude_non_cta", "exclude_tissues")
    )


def exclusion_options(args, genomes=()):
    """Resolve one built-in background; explicit species starts its own context.

    With no override, use the actual single input annotation when available.
    File-based sequences have no annotation metadata and use the source flags
    (human by default). An explicit exclusion species does not borrow the source
    release, even if both happen to name the same species.
    """
    species = getattr(args, "exclude_species", None)
    release = getattr(args, "exclude_ensembl_release", None)
    if not has_builtin_exclusions(args):
        if species is not None or release is not None:
            raise ValueError(
                "--exclude-species / --exclude-ensembl-release require a built-in "
                "exclusion (--exclude-ensembl, --exclude-non-cta or --exclude-tissues)."
            )
        return None

    if species is not None:
        import pyensembl

        options = {
            "species": pyensembl.normalize_species_name(species),
            "release": release,
        }
    elif genomes:
        species_names = {_genome_species(genome) for genome in genomes}
        if len(species_names) != 1:
            raise ValueError(
                "Input annotations span multiple species; select --exclude-species "
                "and its release explicitly, or use --exclude-fasta."
            )
        if release is None:
            releases = {getattr(genome, "release", None) for genome in genomes}
            if len(releases) != 1 or any(
                not isinstance(value, Integral) or isinstance(value, bool)
                for value in releases
            ):
                raise ValueError(
                    "Input annotations do not identify one numbered Ensembl release; "
                    "select --exclude-ensembl-release explicitly, or use --exclude-fasta."
                )
            release = releases.pop()
        options = {"species": species_names.pop(), "release": release}
    else:
        options = source_options(args)
        if release is not None:
            options["release"] = release

    require_release(options, "--exclude-ensembl-release")
    if getattr(args, "exclude_non_cta", None):
        require_cta_species(options, "--exclude-non-cta")
    if getattr(args, "exclude_tissues", None):
        require_human(options, "--exclude-tissues")
    return options


_CTA_CLI_OPTION_MAP = (
    ("cta_group", "group"),
    ("cta_origin", "origin"),
    ("cta_exclude_origin", "exclude_origin"),
    ("cta_sex", "sex"),
    ("cta_ectopic_only", "ectopic_only"),
    ("cta_replicated_only", "replicated_only"),
    ("cta_mode", "mode"),
)


def cta_filter_options(args):
    """Return explicitly supplied OncoRef CTA/antigen CLI filter kwargs."""
    options = {}
    for attr, key in _CTA_CLI_OPTION_MAP:
        value = getattr(args, attr, None)
        if value is None or value is False:
            continue
        options[key] = value
    return options


def validate_cta_options(args):
    """Validate ``--cta-*`` OncoRef filter flags before loading models."""
    options = cta_filter_options(args)
    if not options:
        return
    has_cta_consumer = any((
        getattr(args, "cta", False),
        getattr(args, "exclude_non_cta", False),
        getattr(args, "nearest_self_ensembl", False),
    ))
    if not has_cta_consumer:
        raise ValueError(
            "--cta-group, --cta-origin, --cta-exclude-origin, --cta-sex, "
            "--cta-ectopic-only, --cta-replicated-only, and --cta-mode "
            "require --cta, --exclude-non-cta, or --nearest-self-ensembl."
        )
    if "group" in options:
        from ..sources import validate_cta_group

        validate_cta_group(options["group"])
