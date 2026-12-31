"""Twin-conformance parity, edge-case, and speedup tests for topiary.property_kernels (#996)."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from topiary import (
    add_peptide_properties,
    available_properties,
    isoelectric_point,
    net_charge_at_ph,
    peptide_properties,
    property_model_metadata,
)
from topiary.property_kernels import (
    PROPERTY_ORDER,
    VALID_PROPERTY_GROUPS,
    compute_properties_batch,
)
from topiary.property_tables import load_property_models
from topiary.self_kernels import parakeet_available


def _edge_case_peptides() -> list[str]:
    rng = np.random.default_rng(12345)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    peps = [
        "",
        "A",
        "C",
        "P",
        "N",
        "M",
        "Q",
        "E",
        "H",
        "G",
        "W",
        "U",
        "X",
        "*",
        "?",
        "GG",
        "PP",
        "PPP",
        "DG",
        "EP",
        "NG",
        "CC",
        "CAC",
        "AP",
        "KA",
        "SIINFEKL",
        "siinfekl",
        "SiInFeKl",
        "GILGFVFTL",
        "ELAGIGILTV",
        "GSNGG",
        "GGNGG",
        "GPNIG",
        "GGNPG",
        "GGQGG",
        "KEKEKEKEKE",
        "KKKKKEEEEE",
        "AAAAAKKKKK",
        "VVVVVVVVVV",
        "VSVSVSVSVSVS",
        "LKKLLKLLKKLLKL",
        "STVIIE",
        "STVIIEIISTVIIE",
        "IIIIIIIII",
        "IIIIPIIII",
        "SIINXEKL",
        "SIINUEKL",
        "AXBZJOU*",
        "A?@!B",
        "éAACC",
        "ACDEFGHIKLMNPQRSTVWY",
        "ACDEFGHIKLMNPQRSTVWY" * 4,  # length 80 (>75 for AGGRESCAN w=7)
        "ACDEFGHIKLMNPQRSTVWY" * 5,  # length 100
    ]
    # Cover every length 1..25 plus 35 and 50
    for length in (*range(1, 26), 35, 50):
        peps.append("".join(rng.choice(aas, size=length)))
    return peps


def _assert_scalar_df_equal(scalar_row: dict, df_row: pd.Series, context: str) -> None:
    for key, sv in scalar_row.items():
        dv = df_row[key]
        if isinstance(sv, float) and math.isnan(sv):
            assert pd.isna(dv), f"{context}.{key}: expected NaN, got {dv!r}"
        elif isinstance(sv, float) and math.isinf(sv):
            assert math.isinf(float(dv)) and (float(dv) > 0) == (sv > 0), (
                f"{context}.{key}: expected {sv!r}, got {dv!r}"
            )
        elif isinstance(sv, bool):
            assert bool(dv) is sv, f"{context}.{key}: expected {sv!r}, got {dv!r}"
        else:
            assert abs(float(sv) - float(dv)) <= 1e-12, (
                f"{context}.{key}: scalar={sv!r} vs df={dv!r}"
            )


def test_parakeet_numpy_scalar_exact_parity_across_all_158_properties_and_edge_cases():
    """Scalar, NumPy, and Parakeet agree within 1e-12 across every property and edge case."""
    peps = _edge_case_peptides()
    df = pd.DataFrame({"peptide": peps})
    df.attrs["provenance"] = "parity-test"

    out_np = add_peptide_properties(df, backend="numpy")
    assert out_np.attrs == {"provenance": "parity-test"}
    assert len(PROPERTY_ORDER) == len(available_properties())

    for i, seq in enumerate(peps):
        scalar_row = peptide_properties(seq)
        _assert_scalar_df_equal(scalar_row, out_np.iloc[i], f"numpy[{i}:{seq!r}]")

    if not parakeet_available():
        pytest.skip("Native Parakeet backend unavailable in this environment")

    out_pk = add_peptide_properties(df, backend="parakeet")
    assert out_pk.attrs == {"provenance": "parity-test"}
    assert list(out_pk.columns) == list(out_np.columns)
    for col in PROPERTY_ORDER:
        assert out_pk[col].dtype == out_np[col].dtype, col

    for i, seq in enumerate(peps):
        scalar_row = peptide_properties(seq)
        _assert_scalar_df_equal(scalar_row, out_pk.iloc[i], f"parakeet[{i}:{seq!r}]")


@pytest.mark.parametrize("group", sorted(VALID_PROPERTY_GROUPS))
def test_every_group_matches_across_scalar_numpy_and_parakeet(group):
    """Every named property group agrees across scalar, NumPy, and Parakeet doors."""
    peps = ["", "A", "SIINFEKL", "GSNGG", "STVIIE", "QAAAAAC", "SIINXEKL", "éAA"]
    df = pd.DataFrame({"peptide": peps})
    out_np = add_peptide_properties(df, groups=[group], backend="numpy")
    for i, seq in enumerate(peps):
        _assert_scalar_df_equal(
            peptide_properties(seq, groups=[group]),
            out_np.iloc[i],
            f"{group}/numpy[{seq!r}]",
        )
    if parakeet_available():
        out_pk = add_peptide_properties(df, groups=[group], backend="parakeet")
        for i, seq in enumerate(peps):
            _assert_scalar_df_equal(
                peptide_properties(seq, groups=[group]),
                out_pk.iloc[i],
                f"{group}/parakeet[{seq!r}]",
            )


def test_parakeet_edge_shapes_nulls_and_single_column_parity():
    """Single-row, single-column, all-empty, non-ASCII, and null DataFrames agree."""
    if not parakeet_available():
        pytest.skip("Native Parakeet backend unavailable in this environment")

    for seqs in ([""], ["A"], ["SIINFEKL"], ["é"], ["?", "A?B", "éA"]):
        for cols in (["charge"], ["length", "isoelectric_point"], list(PROPERTY_ORDER)):
            a = compute_properties_batch(seqs, cols, backend="numpy")
            b = compute_properties_batch(seqs, cols, backend="parakeet")
            assert np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True), (seqs, cols)

    df_nulls = pd.DataFrame(
        {"peptide": ["SIINFEKL", None, "", np.nan, "SIINFEKL", pd.NA, "GSNGG"]},
        index=[10, 20, 30, 40, 50, 60, 70],
    )
    out_np = add_peptide_properties(df_nulls, backend="numpy")
    out_pk = add_peptide_properties(df_nulls, backend="parakeet")
    pd.testing.assert_frame_equal(out_np, out_pk, check_exact=False, atol=1e-12, rtol=0.0)

    # Empty and all-null DataFrames preserve exact dtypes
    empty_np = add_peptide_properties(pd.DataFrame({"peptide": []}), backend="numpy")
    empty_pk = add_peptide_properties(pd.DataFrame({"peptide": []}), backend="parakeet")
    pd.testing.assert_frame_equal(empty_np, empty_pk)

    all_null_np = add_peptide_properties(pd.DataFrame({"peptide": [None, np.nan]}), backend="numpy")
    all_null_pk = add_peptide_properties(pd.DataFrame({"peptide": [None, np.nan]}), backend="parakeet")
    pd.testing.assert_frame_equal(all_null_np, all_null_pk)


def test_parakeet_batch_speedup_at_10k_peptides():
    """Fused Parakeet batch kernel achieves >=10x speedup at N=10,000 peptides."""
    if not parakeet_available():
        pytest.skip("Native Parakeet backend unavailable in this environment")

    rng = np.random.default_rng(996)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    peptides = ["".join(rng.choice(aas, size=int(rng.integers(8, 31)))) for _ in range(10_000)]

    # Warm up one-time JIT compilation
    compute_properties_batch(peptides[:8], PROPERTY_ORDER, backend="parakeet")

    t0 = time.perf_counter()
    res_np = compute_properties_batch(peptides, PROPERTY_ORDER, backend="numpy")
    t_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_pk = compute_properties_batch(peptides, PROPERTY_ORDER, backend="parakeet")
    t_pk = time.perf_counter() - t0

    assert np.allclose(res_np, res_pk, rtol=0.0, atol=1e-12, equal_nan=True)
    # Canonical odd >=129 buffer padding avoids alignment/bucket recompilations (#872)
    from topiary.property_kernels import _parakeet_properties_kernel

    kernel, _ = _parakeet_properties_kernel()
    assert len(kernel.specializations) == 1
    speedup = t_np / max(t_pk, 1e-9)
    assert speedup >= 10.0, (
        f"Expected >=10x Parakeet speedup at N=10,000, got {speedup:.1f}x "
        f"(numpy={t_np*1000:.1f}ms, parakeet={t_pk*1000:.1f}ms)"
    )


def test_importing_topiary_and_scalar_properties_keeps_parakeet_lazy():
    """Importing topiary and calling peptide_properties must not eagerly import parakeet."""
    code = (
        "import sys, topiary; "
        "assert 'parakeet' not in sys.modules; "
        "from topiary import peptide_properties; "
        "res = peptide_properties('SIINFEKL'); "
        "assert len(res) >= 150; "
        "assert 'parakeet' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_property_kernel_input_validation_and_metadata():
    """Invalid backend, pH, or non-string inputs fail loudly; model metadata is complete."""
    df = pd.DataFrame({"peptide": ["SIINFEKL"]})
    with pytest.raises(ValueError, match="backend must be"):
        add_peptide_properties(df, backend="bogus")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="peptide must be a str"):
        net_charge_at_ph(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ph must be a finite number"):
        net_charge_at_ph("SIINFEKL", ph=float("nan"))
    with pytest.raises(ValueError, match="ph must be a finite number"):
        net_charge_at_ph("SIINFEKL", ph=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="peptide must be a str"):
        isoelectric_point(None)  # type: ignore[arg-type]

    meta = property_model_metadata()
    assert meta["schema_version"] == "2.0"
    assert meta["source_release"]["package"] == "pepsynth"
    assert meta["source_release"]["version"] == "0.5.0"
    assert "gmp_purity_risk_prob" not in meta["models"]
    assert "gmp_purity_risk_prob" in meta["retired_models"]
    assert meta["waltz_6mer_pssm"]["cv_auroc"] > 0.80
    for model_name in (
        "on_resin_aggregation_prob",
        "solution_aggregation_prob",
        "protected_insolubility_prob",
        "ambient_batch_failure_prob",
        "jpt_spot_unrecovered_prob",
        "crg_filtered_absence_prob",
        "aqueous_21d_degradation_prob",
    ):
        spec = meta["models"][model_name]
        assert spec["n_train"] > 0
        assert 0.5 < spec["cv_auroc"] < 1.0
        assert spec["doi"]
        assert len(spec["features"]) > 0
        assert spec["training_event"]
        assert spec["calibration_event"] == spec["training_event"]
        assert spec["population"]
        assert "target_calibration" in spec

    # Verify pepsynth#7 contract: explicit source events, unestablished target calibration,
    # and exact sigmoid(intercept + dot(features, weights)) parity within 1e-7.
    expected_v050_events = {
        "ambient_batch_failure_prob": "PepSySco MS1 abundance ratio did not pass",
        "jpt_spot_unrecovered_prob": "Wilhelm HLA-II absent from identifications",
        "crg_filtered_absence_prob": "CRG order absent from filtered stability table",
        "aqueous_21d_degradation_prob": "CRG cluster 2 versus 3",
    }
    raw_models = load_property_models()["models"]
    for mname, expected_event in expected_v050_events.items():
        m_meta = meta["models"][mname]
        assert m_meta["training_event"] == expected_event
        assert m_meta["calibration_event"] == expected_event
        assert m_meta["target_calibration"] == "unestablished"
        assert m_meta["conditioning_population"]["event"] == expected_event
        assert m_meta["model_schema"] == "2.0"

    assert meta["models"]["crg_filtered_absence_prob"]["transfer_proxy"] is True
    assert meta["models"]["ambient_batch_failure_prob"]["transfer_proxy"] is True

    for seq in ("ACDEFGHIKLMNPQRSTVWY", "AAAAAHHHHCCPP", "CNGNGMWWK", "EEDDDRRRRKNQPP", "NA"):
        all_props = peptide_properties(seq)
        for mname in expected_v050_events:
            spec = raw_models[mname]
            z = float(spec["intercept"]) + sum(
                float(w) * (0.0 if math.isnan(float(all_props[f])) else float(all_props[f]))
                for f, w in zip(spec["features"], spec["weights"], strict=True)
            )
            expected_prob = 1.0 / (1.0 + math.exp(-z))
            assert abs(all_props[mname] - expected_prob) < 1e-7, (seq, mname)
