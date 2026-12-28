"""Tests for canonical biochemical tables and null/empty safety in topiary.properties (#875-#877)."""

import math

import numpy as np
import pandas as pd
import pytest

from topiary import (
    AMINO_ACIDS,
    Column,
    EvalContext,
    add_peptide_properties,
    peptide_properties,
)
from topiary.properties import (
    _DIWV,
    _MASS,
    _PROPERTIES,
    DifficultNterm,
    InstabilityIndex,
    MolecularWeight,
)


def test_diwv_table_has_all_400_standard_dipeptides_and_matches_guruprasad_protparam():
    """#875: complete 400-entry Guruprasad (1990) Table 2 matches ExPASy ProtParam."""
    expected_pairs = {a + b for a in AMINO_ACIDS for b in AMINO_ACIDS}
    assert set(_DIWV.keys()) == expected_pairs
    assert len(_DIWV) == 400

    # Canonical ProtParam reference values from #875
    assert peptide_properties("SPPPPPPPPS")["instability_index"] == pytest.approx(207.02, abs=1e-6)
    assert peptide_properties("ACDEFGHIK")["instability_index"] == pytest.approx(118.50, abs=1e-6)
    assert peptide_properties("CWCWCWCWC")["instability_index"] == pytest.approx(114.133333, abs=1e-5)
    assert peptide_properties("GGGGGGGGG")["instability_index"] == pytest.approx(118.577778, abs=1e-5)
    assert peptide_properties("SIINFEKL")["instability_index"] == pytest.approx(-20.65, abs=1e-6)

    # Every formerly mis-transcribed or missing pair now yields its Guruprasad weight
    assert _DIWV["CW"] == pytest.approx(24.68)
    assert _DIWV["ED"] == pytest.approx(20.26)
    assert _DIWV["ES"] == pytest.approx(20.26)
    assert _DIWV["DS"] == pytest.approx(20.26)
    assert _DIWV["WL"] == pytest.approx(13.34)
    assert _DIWV["SP"] == pytest.approx(44.94)
    assert _DIWV["PP"] == pytest.approx(20.26)
    assert _DIWV["AC"] == pytest.approx(44.94)

    # Unknown residues (e.g. X) use the neutral 1.0 baseline weight rather than 0.0
    assert peptide_properties("AX")["instability_index"] == pytest.approx(5.0)


def test_diwv_agrees_with_biopython_protparam_when_installed():
    """Cross-check all 400 dipeptide pairs and realistic peptides against Biopython ProtParam."""
    ProtParam = pytest.importorskip("Bio.SeqUtils.ProtParam")
    ProtParamData = pytest.importorskip("Bio.SeqUtils.ProtParamData")

    for first in AMINO_ACIDS:
        for second in AMINO_ACIDS:
            pair = first + second
            assert _DIWV[pair] == pytest.approx(ProtParamData.DIWV[first][second], abs=1e-9), pair

    for seq in ("SPPPPPPPPS", "ACDEFGHIK", "CWCWCWCWC", "GGGGGGGGG", "SIINFEKL", "GILGFVFTL", "ELAGIGILTV"):
        expected = ProtParam.ProteinAnalysis(seq).instability_index()
        assert peptide_properties(seq)["instability_index"] == pytest.approx(expected, abs=1e-6), seq


def test_mass_table_uses_iupac_average_weights_including_glycine():
    """#876: all 20 residues including Glycine (75.07 Da) use IUPAC average molecular weights."""
    assert set(_MASS.keys()) == set(AMINO_ACIDS)
    assert _MASS["G"] == pytest.approx(75.07)

    # Poly-glycine 9-mer: 9 * 75.07 - 8 * 18.015 = 531.51 Da (not 531.15 Da with 75.03)
    assert peptide_properties("GGGGGGGGG")["molecular_weight"] == pytest.approx(531.51, abs=1e-6)

    # Verify every single amino acid matches IUPAC average weight within 0.01 Da
    IUPACData = pytest.importorskip("Bio.Data.IUPACData")
    for aa in AMINO_ACIDS:
        assert _MASS[aa] == pytest.approx(IUPACData.protein_weights[aa], abs=0.01), aa


def test_add_peptide_properties_handles_null_peptides_and_empty_dataframes():
    """#877: null wt_peptide cells yield NaN/pd.NA and empty DataFrames return typed columns."""
    df = pd.DataFrame(
        {
            "peptide": ["SIINFEKL", "QAAAAAC", "GGGGGGGGG"],
            "wt_peptide": ["SIINFEKL", None, np.nan],
        },
        index=[10, 20, 30],
    )
    out = add_peptide_properties(df, peptide_column="wt_peptide", prefix="wt_")

    assert list(out.index) == [10, 20, 30]
    expected_row0 = peptide_properties("SIINFEKL")
    for name in _PROPERTIES:
        col = f"wt_{name}"
        assert col in out.columns
        val0 = out.loc[10, col]
        exp0 = expected_row0[name]
        if isinstance(exp0, float) and math.isnan(exp0):
            assert pd.isna(val0)
        elif isinstance(exp0, bool):
            assert bool(val0) is exp0
        else:
            assert val0 == pytest.approx(exp0)
        assert pd.isna(out.loc[20, col]), col
        assert pd.isna(out.loc[30, col]), col

    # All-null column also succeeds without error
    all_null = pd.DataFrame({"wt_peptide": [None, np.nan, pd.NA]})
    all_null_out = add_peptide_properties(all_null, peptide_column="wt_peptide", prefix="wt_")
    for name in _PROPERTIES:
        assert all_null_out[f"wt_{name}"].isna().all(), name

    # Empty DataFrame (float64 default empty dtype) succeeds with properly typed columns
    empty = pd.DataFrame({"peptide": []})
    empty_out = add_peptide_properties(empty)
    assert len(empty_out) == 0
    for name in _PROPERTIES:
        assert name in empty_out.columns
    assert empty_out["molecular_weight"].dtype == np.dtype("float64")
    assert empty_out["aromaticity"].dtype == np.dtype("int64")
    assert empty_out["difficult_nterm"].dtype == np.dtype("bool")

    # Non-null non-string entries still fail loudly with TypeError
    bad = pd.DataFrame({"peptide": ["SIINFEKL", 12345]})
    with pytest.raises(TypeError, match="Expected string or null peptide values"):
        add_peptide_properties(bad, include=["charge"])
    with pytest.raises(TypeError, match="Expected string or null peptide values"):
        add_peptide_properties(bad, include=["aromaticity"])


def test_properties_dsl_nodes_compose_with_null_and_materialized_columns():
    """DSL PeptideProperty nodes and materialized Column() agree on canonical values and nulls."""
    df = pd.DataFrame({
        "peptide": ["SPPPPPPPPS", "GGGGGGGGG", "QAAAAAC"],
        "wt_peptide": ["SIINFEKL", None, "QAAAAAC"],
        "allele": ["HLA-A*02:01"] * 3,
    })
    enriched = add_peptide_properties(df, peptide_column="wt_peptide", prefix="wt_")
    ctx = EvalContext(enriched, group_keys=["peptide", "allele"])

    assert InstabilityIndex.eval(ctx).tolist() == pytest.approx(
        [peptide_properties(p)["instability_index"] for p in df["peptide"]]
    )
    assert MolecularWeight.eval(ctx).tolist() == pytest.approx(
        [peptide_properties(p)["molecular_weight"] for p in df["peptide"]]
    )
    assert DifficultNterm.eval(ctx).tolist() == pytest.approx([0.0, 0.0, 1.0])

    # Materialized nullable boolean and float wt_* columns evaluate cleanly via Column()
    wt_ii = Column("wt_instability_index").eval(ctx)
    assert wt_ii.iloc[0] == pytest.approx(-20.65)
    assert math.isnan(wt_ii.iloc[1])
    wt_nterm = Column("wt_difficult_nterm").eval(ctx)
    assert wt_nterm.iloc[0] == pytest.approx(0.0)
    assert math.isnan(wt_nterm.iloc[1])
    assert wt_nterm.iloc[2] == pytest.approx(1.0)
