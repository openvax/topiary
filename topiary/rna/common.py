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

"""Shared delimiter-inference and column-validation helpers for RNA loaders."""

import bz2
import csv
import gzip
import lzma
from typing import Literal, Optional

_GZIP_MAGIC = b"\x1f\x8b"
_BZ2_MAGIC = b"BZh"
_XZ_MAGIC = b"\xfd7zXZ\x00"
_COMPRESSED_SUFFIXES = (".gz", ".bz2", ".xz", ".lzma")


def detect_compression(filename) -> Optional[Literal["gzip", "bz2", "xz"]]:
    """Detect gzip, bz2, or xz compression from file magic bytes."""
    with open(filename, "rb") as f:
        header = f.read(6)
    if header.startswith(_GZIP_MAGIC):
        return "gzip"
    if header.startswith(_BZ2_MAGIC):
        return "bz2"
    if header.startswith(_XZ_MAGIC):
        return "xz"
    return None


def strip_compression_suffix(name: str) -> str:
    """Strip a single trailing compression suffix (``.gz``, ``.bz2``, ``.xz``, ``.lzma``)."""
    lowered = name.lower()
    for suffix in _COMPRESSED_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


def is_gzip_file(filename) -> bool:
    """Return True if *filename* starts with the 2-byte gzip magic header."""
    return detect_compression(filename) == "gzip"


def open_text_auto(filename):
    """Open *filename* for UTF-8 text reading, handling gzip, bz2, and xz transparently."""
    kind = detect_compression(filename)
    if kind == "gzip":
        return gzip.open(filename, "rt", encoding="utf-8", newline="")
    if kind == "bz2":
        return bz2.open(filename, "rt", encoding="utf-8", newline="")
    if kind == "xz":
        return lzma.open(filename, "rt", encoding="utf-8", newline="")
    return open(filename, "r", encoding="utf-8", newline="")


def infer_delimiter(filename, comment_char="#", n_lines=3):
    """
    Given a file which contains data separated by one of the following:
        - commas
        - tabs
        - spaces
    Return the most likely separator by sniffing the first few lines
    of the file's contents. ``n_lines`` is an inspection limit, not a
    minimum file length: a header alone can identify the separator.
    """
    lines: list[str] = []
    with open_text_auto(filename) as f:
        for line in f:
            if line.startswith(comment_char) or not line.strip():
                continue
            if len(lines) < n_lines:
                lines.append(line)
            else:
                break
    if not lines:
        raise ValueError("No data lines in %s to infer delimiter" % filename)
    for delimiter, sep_token in (("\t", r"\t"), (",", ",")):
        try:
            counts = [len(next(csv.reader([line], delimiter=delimiter))) for line in lines]
        except csv.Error:
            continue
        first_line_count = counts[0]
        if all(c == first_line_count for c in counts) and first_line_count > 1:
            return sep_token
    ws_counts = [len(line.strip().split()) for line in lines]
    if ws_counts[0] > 1 and all(c == ws_counts[0] for c in ws_counts):
        return r"\s+"
    raise ValueError("Could not determine delimiter for %s" % filename)


def check_required_columns(df, filename, required_columns):
    """
    Ensure that all required columns are present in the given dataframe,
    otherwise raise an exception.
    """
    available_columns = set(df.columns)
    for column_name in required_columns:
        if column_name not in available_columns:
            raise ValueError(
                "FPKM tracking file %s missing column '%s'" % (filename, column_name)
            )
