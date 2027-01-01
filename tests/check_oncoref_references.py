"""Check the managed OncoRef assets used by the installed-wheel source tests."""

import argparse

from oncoref import reference_data


REQUIRED_REFERENCES = (
    "dog-target-selection",
    "dog-host-exposure",
    "mouse-target-selection",
)
OPTIONAL_REFERENCES = (
    "target-selection",
    "target-gene-sets",
    "mouse-host-exposure",
)


def check_references(*, fetch=False):
    """Verify each package-pinned release, allowing downloads only during preparation."""
    sources = getattr(reference_data, "REFERENCE_SOURCES", {})
    names = list(REQUIRED_REFERENCES)
    for name in OPTIONAL_REFERENCES:
        if name in sources and name not in names:
            names.append(name)
    for name in names:
        version = reference_data.resolve_version(name)
        path = reference_data.ensure(name, version, allow_download=fetch)
        if not reference_data.verify(name, version):
            raise RuntimeError(f"Invalid OncoRef checksum for {name} {version} at {path}")
        print(f"Verified {name} {version} at {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download missing reference assets.")
    check_references(fetch=parser.parse_args().fetch)
