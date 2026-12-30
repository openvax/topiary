"""Offline tests for versioned NetMHCpan/NetMHCIIpan releases and 3-aa flanking context in topiary.proteome."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from mhctools import NetMHCIIpan43_EL, NetMHCpan41_EL, NetMHCpan42, NetMHCpan42_EL

from topiary.cli.proteome import main as proteome_cli_main
from topiary.proteome import (
    ProteomeArchive,
    detect_proteome_columns,
    get_throughput_profile,
    materialize_sample_table,
    parse_pan_release_spec,
    plan_proteome_run,
    predict_proteome,
    resolve_predictor_capability,
    resolve_predictor_list,
    resolve_required_flank_length,
)
from topiary.proteome.report import _load_archive_as_best_allele_wide

# Human insulin precursor snippet (UniProt P01308) for flanking-context parity
CLASS_I_PEP = "ALWGPDPAAAF"
CLASS_II_PEP = "ALWGPDPAAAFVNQH"


@pytest.fixture
def fake_pan_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Replay mhctools's run-pan-release basename dispatch, -context, and -BA contract offline."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = tmp_path / "run-pan-release"
    script.write_text(
        f"#!{sys.executable}\n"
        + """
from pathlib import Path
import os
import sys

name = Path(sys.argv[0]).name
parts = name.split('-')
tool = parts[0]
version = parts[1]
args = sys.argv[1:]
first = tool == 'netMHCpan'

print('#', tool, 'version', version)
if '-listMHC' in args or '-list' in args:
    print('HLA-A02:01' if first else 'DRB1_0101')
    sys.exit(0)

work = Path(os.environ['NETMHC_BUNDLE_INPUT_DIR'])
source = Path(args[args.index('-f') + 1])
assert not source.is_absolute() and work.samefile(Path.cwd())
assert list(work.iterdir()) == [work / source] and '-tdir' not in args

has_context = '-context' in args
has_ba = '-BA' in args
inptype = args[args.index('-inptype') + 1] if '-inptype' in args else None

with (Path(__file__).resolve().parent / 'calls.jsonl').open('a') as log:
    import json
    log.write(json.dumps({
        'name': name,
        'version': version,
        'context': has_context,
        'ba': has_ba,
        'inptype': inptype,
    }) + '\\n')

# Enforce real DTU version constraints: 4.1* and 4.2a/b reject -context
if has_context and first and version in ('4.1b', '4.2a', '4.2b'):
    raise SystemExit(f'{name} does not support -context')

allele = 'HLA-A*02:01' if first else 'DRB1_0101'
mode_str = ('EL+BA' if has_ba else 'EL') + (' with Context' if has_context else '')
print('# Prediction Mode:', mode_str)
print('--------')
if first:
    header = 'Pos MHC Peptide Core Identity Score_EL %Rank_EL'
    if has_ba:
        header += ' Score_BA Aff(nM) %Rank_BA'
else:
    header = 'Pos MHC Peptide Core Identity Score_EL %Rank_EL'
    if has_ba:
        header += ' Score_BA Affinity(nM) %Rank_BA'
print(header)
print('--------')

ver_bonus = {
    '4.1b': 0.01,
    '4.2b': 0.02,
    '4.2c': 0.10,
    '4.2f': 0.20,
    '4.3h': 0.15,
    '4.3k': 0.25,
}.get(version, 0.05)

rows = source.read_text().splitlines()
for pos, row in enumerate(rows, 1):
    if has_context:
        assert '-p' not in args and args.count('-inptype') == 1
        if (not first) and version < '4.3j':
            assert inptype == '1', f'Expected -inptype 1 for {name}, got {inptype}'
            peptide, target, context_seq = row.split()
            assert float(target) == -1
        else:
            assert inptype == '2', f'Expected -inptype 2 for {name}, got {inptype}'
            peptide, context_seq = row.split()
        assert len(context_seq) == 12
        assert context_seq[3:9] == peptide[:3] + peptide[-3:]
        n_ctx = context_seq[:3]
        c_ctx = context_seq[9:]
        ctx_delta = {
            ('ALL', 'VNQ'): 0.50,
            ('GGG', 'TTT'): 0.10,
            ('XXX', 'VNQ'): 0.30,
            ('AAA', 'VNQ'): 0.30,
            ('ALL', 'LCG'): 0.45,
        }.get((n_ctx, c_ctx), 0.22)
        el_score = round(ver_bonus + ctx_delta, 4)
        el_rank = round(max(0.05, 5.0 * (1.0 - el_score)), 4)
        ba_ic50 = round(100.0 + (1.0 - ctx_delta) * 400.0 + ver_bonus * 100.0, 2)
        ba_rank = round(max(0.10, ba_ic50 / 100.0), 4)
    else:
        if first:
            assert '-p' in args
        else:
            assert inptype == '1'
        peptide, = row.split()
        el_score = round(ver_bonus + 0.05, 4)
        el_rank = round(4.5 - ver_bonus, 4)
        ba_ic50 = round(350.0 + ver_bonus * 100.0, 2)
        ba_rank = round(3.5 + ver_bonus, 4)
    ba_tail = f' 0.5000 {ba_ic50} {ba_rank}' if has_ba else ''
    print(f'{pos} {allele} {peptide} {peptide[:9]} Sequence {el_score} {el_rank}{ba_tail}')
""",
        encoding="utf-8",
    )
    script.chmod(0o700)
    for launcher in (
        "netMHCpan-4.1b",
        "netMHCpan-4.2b",
        "netMHCpan-4.2c",
        "netMHCpan-4.2f",
        "netMHCIIpan-4.3h",
        "netMHCIIpan-4.3k",
        "netMHCIIpan-4.3k-static",
    ):
        (bin_dir / launcher).symlink_to(script)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("NETMHC_BUNDLE_HOME", str(tmp_path))
    monkeypatch.setenv("MHCTOOLS_DATA_DIR", str(tmp_path / "store"))
    return tmp_path


def test_parse_pan_release_spec_and_capability_resolution():
    # Equivalent 4.2f spellings all canonicalize identically with 3-aa flanks
    for raw in ("netMHCpan-4.2f", "netmhcpan42f", "netmhcpan-4.2f", "netmhcpan_4_2f", "netmhcpan_42f"):
        spec = parse_pan_release_spec(raw)
        assert spec is not None
        assert spec.canonical_name == "netmhcpan-4.2f"
        assert spec.mhctools_name == "netmhcpan42"
        assert spec.program_name == "netMHCpan-4.2f"
        assert spec.uses_flanking_sequences is True
        cap = resolve_predictor_capability(raw)
        assert cap.name == "netmhcpan-4.2f"
        assert cap.program_name == "netMHCpan-4.2f"
        assert cap.flank_radius_n == 3 and cap.flank_radius_c == 3
        assert cap.uses_flanking_sequences is True
        assert cap.license_tier == "dtu"
        assert cap.wave_profile == "dtu_cpu"

    # Bare netmhcpan42* and netmhciipan43* default to 3-aa flanks; -no-flank disables flanks
    for bare_name, expected_cls in (
        ("netmhcpan42", "I"),
        ("netmhcpan42-el", "I"),
        ("netmhcpan42-ba", "I"),
        ("netmhciipan43", "II"),
        ("netmhciipan43-el", "II"),
        ("netmhciipan43-ba", "II"),
    ):
        cap = resolve_predictor_capability(bare_name)
        assert cap.name == bare_name
        assert cap.program_name is None
        assert cap.mhc_class == expected_cls
        assert cap.uses_flanking_sequences is True
        assert cap.flank_radius_n == 3 and cap.flank_radius_c == 3

        nf_cap = resolve_predictor_capability(f"{bare_name}-no-flank")
        assert nf_cap.name == f"{bare_name}-no-flank"
        assert nf_cap.mhctools_name == bare_name
        assert nf_cap.program_name is None
        assert nf_cap.uses_flanking_sequences is False
        assert nf_cap.flank_radius_n == 0 and nf_cap.flank_radius_c == 0

    # 4.2a / 4.2b and 4.1* / 4.0* / 3.x never enable flanks
    for no_ctx_name, expected_prog in (
        ("netMHCpan-4.2a-el", "netMHCpan-4.2a"),
        ("netMHCpan-4.2b-el", "netMHCpan-4.2b"),
        ("netMHCpan-4.1b-el", "netMHCpan-4.1b"),
        ("netmhcpan-4.0-ba", "netMHCpan-4.0"),
        ("netmhciipan-4.0-el", "netMHCIIpan-4.0"),
        ("netmhciipan-3.2", "netMHCIIpan-3.2"),
    ):
        cap = resolve_predictor_capability(no_ctx_name)
        assert cap.program_name == expected_prog
        assert cap.uses_flanking_sequences is False
        assert cap.flank_radius_n == 0 and cap.flank_radius_c == 0

    # Class II patch + static build + -no-flank
    c2_cap = resolve_predictor_capability("netmhciipan43k-static-el")
    assert c2_cap.name == "netmhciipan-4.3k-static-el"
    assert c2_cap.mhctools_name == "netmhciipan43-el"
    assert c2_cap.program_name == "netMHCIIpan-4.3k-static"
    assert c2_cap.mhc_class == "II"
    assert c2_cap.uses_flanking_sequences is True
    assert c2_cap.flank_radius_n == 3 and c2_cap.flank_radius_c == 3

    c2_nf = resolve_predictor_capability("netmhciipan43k_static_el_no_flank")
    assert c2_nf.name == "netmhciipan-4.3k-static-el-no-flank"
    assert c2_nf.program_name == "netMHCIIpan-4.3k-static"
    assert c2_nf.uses_flanking_sequences is False

    # Invalid -no-flank on non-context release or unknown release fails cleanly
    assert parse_pan_release_spec("netmhcpan41-el-no-flank") is None
    assert parse_pan_release_spec("netmhcpan-9.9z") is None
    with pytest.raises(ValueError, match="Unknown proteome predictor"):
        resolve_predictor_capability("netmhcpan41-el-no-flank")
    with pytest.raises(ValueError, match="Unknown proteome predictor"):
        resolve_predictor_capability("netmhcpan-9.9z")

    # Auto flank_length promotion respects 3-aa flanks vs 0 for flank-blind / 4.1
    assert resolve_required_flank_length([resolve_predictor_capability("netmhcpan-4.2f-el")], None) == 3
    assert resolve_required_flank_length([resolve_predictor_capability("netmhciipan-4.3k-static-el")], None) == 3
    assert resolve_required_flank_length([resolve_predictor_capability("netmhcpan-4.2f-el-no-flank")], None) == 0
    assert resolve_required_flank_length([resolve_predictor_capability("netmhcpan-4.1b-el")], None) == 0

    # Throughput profiles map versioned releases onto CPU-only DTU profiles
    p_c1 = get_throughput_profile("netmhcpan-4.2f-el")
    assert p_c1.throughput_pairs_per_sec_gpu is None
    assert p_c1.throughput_pairs_per_sec_cpu == 4_000.0
    assert p_c1.max_workers == 128

    p_c2 = get_throughput_profile("netmhciipan-4.3k-static-el")
    assert p_c2.throughput_pairs_per_sec_gpu is None
    assert p_c2.throughput_pairs_per_sec_cpu == 1_200.0
    assert p_c2.max_workers == 128

    # Alias deduplication and license gating in resolve_predictor_list
    with pytest.raises(ValueError, match="accept_noncommercial"):
        resolve_predictor_list(["netmhcpan-4.2f-el"], accept_noncommercial=False)
    deduped = resolve_predictor_list(
        ["netmhcpan42f", "netMHCpan-4.2f", "netmhcpan_4_2f", "netmhcpan-4.2c"],
        accept_noncommercial=True,
        exclude_predictors=["netMHCpan-4.2c"],
    )
    assert [c.name for c, _ in deduped] == ["netmhcpan-4.2f"]


def test_live_pan_predictor_instances_preserve_version_and_flanks(fake_pan_bundle: Path):
    m_42f = NetMHCpan42(alleles=["HLA-A*02:01"], program_name="netMHCpan-4.2f")
    cap_42f = resolve_predictor_capability(m_42f)
    assert cap_42f.name == "netmhcpan-4.2f"
    assert cap_42f.program_name == "netMHCpan-4.2f"
    assert cap_42f.uses_flanking_sequences is True
    assert cap_42f.flank_radius_n == 3 and cap_42f.flank_radius_c == 3

    m_42b = NetMHCpan42_EL(alleles=["HLA-A*02:01"], program_name="netMHCpan-4.2b")
    cap_42b = resolve_predictor_capability(m_42b)
    assert cap_42b.name == "netmhcpan-4.2b-el"
    assert cap_42b.uses_flanking_sequences is False

    m_41b = NetMHCpan41_EL(alleles=["HLA-A*02:01"], program_name="netMHCpan-4.1b")
    cap_41b = resolve_predictor_capability(m_41b)
    assert cap_41b.name == "netmhcpan-4.1b-el"
    assert cap_41b.uses_flanking_sequences is False

    m_ii = NetMHCIIpan43_EL(alleles=["HLA-DRB1*01:01"], program_name="netMHCIIpan-4.3k-static")
    cap_ii = resolve_predictor_capability(m_ii)
    assert cap_ii.name == "netmhciipan-4.3k-static-el"
    assert cap_ii.program_name == "netMHCIIpan-4.3k-static"
    assert cap_ii.mhc_class == "II"
    assert cap_ii.uses_flanking_sequences is True
    assert cap_ii.flank_radius_n == 3 and cap_ii.flank_radius_c == 3


def test_proteome_class1_compares_pan_minor_versions_and_flanks(
    fake_pan_bundle: Path,
    tmp_path: Path,
):
    # Three contexts for the exact same 11-mer ALWGPDPAAAF:
    #   ctx_all:   n_flank='LLPLLALL' (3-aa 'ALL'), c_flank='VNQHLC' (3-aa 'VNQ')
    #   ctx_ggg:   n_flank='GGGGG'    (3-aa 'GGG'), c_flank='TTTTT'  (3-aa 'TTT')
    #   ctx_nterm: n_flank=''         (3-aa 'AAA' on mhctools>=4.53 / 'XXX' on 4.52), c_flank='VNQ'
    sequences = {
        "prot_all": "LLPLLALL" + CLASS_I_PEP + "VNQHLC",
        "prot_ggg": "GGGGG" + CLASS_I_PEP + "TTTTT",
        "prot_nterm": CLASS_I_PEP + "VNQ",
    }
    out_dir = tmp_path / "class1_pan_archive"
    predictors = [
        "netMHCpan-4.2c",
        "netmhcpan42f-el",
        "netmhcpan42f-ba",
        "netmhcpan-4.2f-el-no-flank",
        "netMHCpan-4.2b-el",
        "netMHCpan-4.1b-el",
    ]

    archive = predict_proteome(
        output_dir=out_dir,
        sequences=sequences,
        alleles=["HLA-A*02:01"],
        predictors=predictors,
        lengths=[len(CLASS_I_PEP)],
        flank_length=None,  # auto-promotes to 3 aa
        translation_model="none",
        accept_noncommercial=True,
        backend="local",
        live_progress=False,
    )
    assert isinstance(archive, ProteomeArchive)
    manifest = archive.manifest
    assert manifest["flank_length"] == 3
    assert manifest["predictors"]["netmhcpan-4.2c"]["program_name"] == "netMHCpan-4.2c"
    assert manifest["predictors"]["netmhcpan-4.2c"]["uses_flanking_sequences"] is True
    assert manifest["predictors"]["netmhcpan-4.2f-el-no-flank"]["uses_flanking_sequences"] is False
    assert manifest["predictors"]["netmhcpan-4.2b-el"]["uses_flanking_sequences"] is False
    assert manifest["predictors"]["netmhcpan-4.1b-el"]["uses_flanking_sequences"] is False

    # Verify exact subprocess launcher dispatch & -context / -BA flags
    calls = [
        json.loads(line)
        for line in (fake_pan_bundle / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    calls_by_spec = [(c["name"], c["context"], c["ba"], c["inptype"]) for c in calls]
    assert ("netMHCpan-4.2c", True, True, "2") in calls_by_spec
    assert ("netMHCpan-4.2f", True, False, "2") in calls_by_spec
    assert ("netMHCpan-4.2f", True, True, "2") in calls_by_spec
    assert ("netMHCpan-4.2f", False, False, None) in calls_by_spec
    assert ("netMHCpan-4.2b", False, False, None) in calls_by_spec
    assert ("netMHCpan-4.1b", False, False, None) in calls_by_spec

    # Materialize side-by-side and verify zero column collisions + distinct context scores
    flat = materialize_sample_table(out_dir, alleles=["HLA-A*02:01"])
    target = flat.loc[flat["peptide"] == CLASS_I_PEP].copy()
    assert len(target) == 3

    expected_cols = {
        "netmhcpan_4_2c_el",
        "netmhcpan_4_2c_el_pr",
        "netmhcpan_4_2c_ba",
        "netmhcpan_4_2c_ba_pr",
        "netmhcpan_4_2f_el",
        "netmhcpan_4_2f_el_pr",
        "netmhcpan_4_2f_ba",
        "netmhcpan_4_2f_ba_pr",
        "netmhcpan_4_2f_el_no_flank",
        "netmhcpan_4_2f_el_no_flank_pr",
        "netmhcpan_4_2b_el",
        "netmhcpan_4_2b_el_pr",
        "netmhcpan_4_1b_el",
        "netmhcpan_4_1b_el_pr",
    }
    assert expected_cols.issubset(target.columns)

    by_flank = {
        (str(r["n_flank"]), str(r["c_flank"])): r
        for r in target.to_dict(orient="records")
    }
    # Flanked 4.2f distinguishes ALL/VNQ (0.70), n-term ""/VNQ (0.50), GGG/TTT (0.30)
    assert by_flank[("ALL", "VNQ")]["netmhcpan_4_2f_el"] == pytest.approx(0.70, abs=1e-4)
    assert by_flank[("", "VNQ")]["netmhcpan_4_2f_el"] == pytest.approx(0.50, abs=1e-4)
    assert by_flank[("GGG", "TTT")]["netmhcpan_4_2f_el"] == pytest.approx(0.30, abs=1e-4)

    # Flanked 4.2c differs cleanly from 4.2f (ver_bonus 0.10 vs 0.20) AND preserves BA IC50!
    assert by_flank[("ALL", "VNQ")]["netmhcpan_4_2c_el"] == pytest.approx(0.60, abs=1e-4)
    assert by_flank[("ALL", "VNQ")]["netmhcpan_4_2c_ba"] == pytest.approx(310.0, abs=0.1)
    assert by_flank[("GGG", "TTT")]["netmhcpan_4_2c_ba"] == pytest.approx(470.0, abs=0.1)

    # Explicit 4.2f-ba keeps real IC50 (not clobbered by piggybacked EL score!)
    assert by_flank[("ALL", "VNQ")]["netmhcpan_4_2f_ba"] == pytest.approx(320.0, abs=0.1)
    assert by_flank[("ALL", "VNQ")]["netmhcpan_4_2f_ba_pr"] == pytest.approx(3.2, abs=1e-3)

    # Plain -no-flank, 4.2b, and 4.1b assign uniform peptide-only scores across all contexts
    for ctx_key in (("ALL", "VNQ"), ("", "VNQ"), ("GGG", "TTT")):
        assert by_flank[ctx_key]["netmhcpan_4_2f_el_no_flank"] == pytest.approx(0.25, abs=1e-4)
        assert by_flank[ctx_key]["netmhcpan_4_2b_el"] == pytest.approx(0.07, abs=1e-4)
        assert by_flank[ctx_key]["netmhcpan_4_1b_el"] == pytest.approx(0.06, abs=1e-4)

    # Resume reuses 100% of rows without spawning a single extra DTU subprocess
    n_calls_before = len(calls)
    predict_proteome(
        output_dir=out_dir,
        sequences=sequences,
        alleles=["HLA-A*02:01"],
        predictors=predictors,
        lengths=[len(CLASS_I_PEP)],
        flank_length=None,
        translation_model="none",
        accept_noncommercial=True,
        backend="local",
        resume=True,
        live_progress=False,
    )
    calls_after = (fake_pan_bundle / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(calls_after) == n_calls_before

    # Report loader & column detector surface all versioned + no-flank predictors cleanly
    wide_rep, _ = _load_archive_as_best_allele_wide(out_dir)
    schema = detect_proteome_columns(wide_rep.columns)
    assert "netmhcpan_4_2c_el" in schema["predictors"]
    assert "netmhcpan_4_2f_el" in schema["predictors"]
    assert "netmhcpan_4_2f_el_no_flank" in schema["predictors"]
    assert "netmhcpan_4_2f_ba" in schema["predictors"]
    assert schema["predictors"]["netmhcpan_4_2f_el"]["label"] == "NetMHCpan 4.2f EL"
    assert schema["predictors"]["netmhcpan_4_2f_el_no_flank"]["label"] == "NetMHCpan 4.2f EL (no-flank)"


def test_proteome_class2_compares_pan_minor_versions_and_flanks(
    fake_pan_bundle: Path,
    tmp_path: Path,
):
    sequences = {
        "prot_all": "LLPLLALL" + CLASS_II_PEP + "LCGAAA",
        "prot_ggg": "GGGGG" + CLASS_II_PEP + "TTTTT",
    }
    out_dir = tmp_path / "class2_pan_archive"
    predictors = [
        "NetMHCIIpan43h",
        "netmhciipan43k-static-el",
        "netmhciipan-4.3k-ba",
        "netmhciipan43k-static-el-no-flank",
    ]
    archive = predict_proteome(
        output_dir=out_dir,
        sequences=sequences,
        alleles=["HLA-DRB1*01:01"],
        predictors=predictors,
        class2_lengths=[len(CLASS_II_PEP)],
        flank_length=None,
        translation_model="none",
        accept_noncommercial=True,
        backend="local",
        live_progress=False,
    )
    assert isinstance(archive, ProteomeArchive)
    assert archive.manifest["flank_length"] == 3

    calls = [
        json.loads(line)
        for line in (fake_pan_bundle / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    calls_by_spec = [(c["name"], c["context"], c["ba"], c["inptype"]) for c in calls]
    # 4.3h uses legacy -inptype 1 -context (with -1 placeholder); 4.3k uses -inptype 2 -context
    assert ("netMHCIIpan-4.3h", True, False, "1") in calls_by_spec
    assert ("netMHCIIpan-4.3k-static", True, False, "2") in calls_by_spec
    assert ("netMHCIIpan-4.3k", True, True, "2") in calls_by_spec
    assert ("netMHCIIpan-4.3k-static", False, False, "1") in calls_by_spec

    flat = materialize_sample_table(out_dir, alleles=["HLA-DRB1*01:01"])
    target = flat.loc[flat["peptide"] == CLASS_II_PEP].copy()
    assert len(target) == 2

    by_flank = {
        (str(r["n_flank"]), str(r["c_flank"])): r
        for r in target.to_dict(orient="records")
    }
    assert by_flank[("ALL", "LCG")]["netmhciipan_4_3h_el"] == pytest.approx(0.60, abs=1e-4)
    assert by_flank[("GGG", "TTT")]["netmhciipan_4_3h_el"] == pytest.approx(0.25, abs=1e-4)
    assert by_flank[("ALL", "LCG")]["netmhciipan_4_3k_static_el"] == pytest.approx(0.70, abs=1e-4)
    assert by_flank[("GGG", "TTT")]["netmhciipan_4_3k_static_el"] == pytest.approx(0.35, abs=1e-4)
    assert by_flank[("ALL", "LCG")]["netmhciipan_4_3k_ba"] == pytest.approx(345.0, abs=0.1)
    assert by_flank[("ALL", "LCG")]["netmhciipan_4_3k_ba_pr"] == pytest.approx(3.45, abs=1e-3)
    assert by_flank[("ALL", "LCG")]["netmhciipan_4_3k_static_el_no_flank"] == pytest.approx(0.30, abs=1e-4)
    assert by_flank[("GGG", "TTT")]["netmhciipan_4_3k_static_el_no_flank"] == pytest.approx(0.30, abs=1e-4)


def test_single_pinned_netmhcpan_release_works_with_dsl_ranking_and_cli_dry_run(
    fake_pan_bundle: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    sequences = {
        "prot_all": "LLPLLALL" + CLASS_I_PEP + "VNQHLC",
        "prot_ggg": "GGGGG" + CLASS_I_PEP + "TTTTT",
    }
    out_dir = tmp_path / "ranked_42f"
    # Generic presentation['netmhcpan'].rank aliases cleanly when one pinned release is present
    archive = predict_proteome(
        output_dir=out_dir,
        sequences=sequences,
        alleles=["HLA-A*02:01"],
        predictors=["netmhcpan-4.2f-el"],
        lengths=[len(CLASS_I_PEP)],
        flank_length=None,
        translation_model="none",
        rank_expr="presentation['netmhcpan'].rank.inv_rank(0.01)",
        accept_noncommercial=True,
        backend="local",
        live_progress=False,
    )
    assert isinstance(archive, ProteomeArchive)
    ranks = archive.rankings()
    assert ranks is not None and not ranks.empty
    pep_ranks = ranks.loc[ranks["peptide"] == CLASS_I_PEP].reset_index(drop=True)
    # Better-scoring ALL/VNQ context ranks strictly ahead of GGG/TTT context
    assert pep_ranks.loc[0, "n_flank"] == "ALL"
    assert pep_ranks.loc[0, "rank_score"] > pep_ranks.loc[1, "rank_score"]

    # Explicit release-specific DSL identifier works too
    archive2 = predict_proteome(
        output_dir=out_dir,
        sequences=sequences,
        alleles=["HLA-A*02:01"],
        predictors=["netmhcpan-4.2f-el"],
        lengths=[len(CLASS_I_PEP)],
        flank_length=None,
        translation_model="none",
        rank_expr="presentation['netmhcpan_4_2f'].rank.inv_rank(0.01)",
        accept_noncommercial=True,
        backend="local",
        resume=True,
        live_progress=False,
    )
    assert isinstance(archive2, ProteomeArchive)
    ranks2 = archive2.rankings()
    assert ranks2 is not None
    assert ranks2["rank_score"].tolist() == pytest.approx(ranks["rank_score"].tolist())

    # CLI --dry-run-json accepts mixed Class I + Class II versioned launchers and auto-promotes flanks
    fasta_path = tmp_path / "mini.fa"
    fasta_path.write_text(f">p1\nLLPLLALL{CLASS_II_PEP}LCG\n", encoding="utf-8")
    rc = proteome_cli_main([
        "--proteome-fasta", str(fasta_path),
        "--alleles", "HLA-A*02:01", "HLA-DRB1*01:01",
        "--predictors", "netMHCpan-4.2c", "netmhcpan42f-el", "netmhciipan43k-static-el", "netmhcpan-4.2f-el-no-flank",
        "--flank-length", "auto",
        "--translation-model", "none",
        "--accept-noncommercial",
        "--backend", "local",
        "--dry-run-json",
        "--output-dir", str(tmp_path / "cli_plan"),
    ])
    assert rc == 0
    plan_json = json.loads(capsys.readouterr().out)
    assert plan_json["flank_length"] == 3
    by_name = {p["name"]: p for p in plan_json["predictors"]}
    assert by_name["netmhcpan-4.2c"]["program_name"] == "netMHCpan-4.2c"
    assert by_name["netmhcpan-4.2c"]["uses_flanking_sequences"] is True
    assert by_name["netmhcpan-4.2f-el"]["program_name"] == "netMHCpan-4.2f"
    assert by_name["netmhcpan-4.2f-el"]["uses_flanking_sequences"] is True
    assert by_name["netmhcpan-4.2f-el-no-flank"]["uses_flanking_sequences"] is False
    assert by_name["netmhciipan-4.3k-static-el"]["program_name"] == "netMHCIIpan-4.3k-static"
    assert by_name["netmhciipan-4.3k-static-el"]["mhc_class"] == "II"
    assert by_name["netmhciipan-4.3k-static-el"]["uses_flanking_sequences"] is True

    # plan_proteome_run summary includes 3N/3C flanks and exact launcher labels
    plan = plan_proteome_run(
        sequences={"p1": f"LLPLLALL{CLASS_II_PEP}LCG"},
        alleles=["HLA-A*02:01", "HLA-DRB1*01:01"],
        predictors=["netmhcpan42f-el", "netmhciipan43k-static-el"],
        flank_length=None,
        translation_model="none",
        accept_noncommercial=True,
        backend="local",
    )
    summary = plan.format_summary()
    assert "3N/3C flanks" in summary
    assert "netMHCpan-4.2f" in summary
    assert "netMHCIIpan-4.3k-static" in summary
