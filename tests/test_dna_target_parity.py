"""Tests for DNA-only target-space parity without Isovar/BAM (#705)."""

from dataclasses import dataclass
import gzip

import orfdata
import pyensembl
import pytest
import varcode
from mhctools import RandomBindingPredictor

import topiary
from topiary import (
    APPROXIMATED,
    MEASURED,
    Column,
    ProteinFragment,
    TopiaryPredictor,
    apply_filter,
    fragments_from_fasta,
    fragments_from_named_sequences,
    fragments_from_ncorf_variants,
    fragments_from_oncoref_bundle,
    fragments_from_variants,
    load_cohort_proxy_expression,
)


def _find_stopped_uorf_on_grch38(gene_name="PRAME"):
    """Find a real, complete stopped ORF in a GRCh38 transcript exon for testing."""
    from isovar.genetic_code import translate_cdna

    genome = pyensembl.ensembl_grch38
    gene = genome.genes_by_name(gene_name)[0]
    stops = {"TAA", "TAG", "TGA"}
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}

    for tx in sorted(gene.transcripts, key=lambda t: t.id):
        if not tx.complete or tx.biotype != "protein_coding":
            continue
        for exon in tx.exons:
            # Scan exon genomic span in transcript orientation for ATG ... stop (12-30 aa)
            s_off = tx.spliced_offset(exon.start if tx.strand == "+" else exon.end)
            e_off = tx.spliced_offset(exon.end if tx.strand == "+" else exon.start)
            if e_off < s_off:
                s_off, e_off = e_off, s_off
            exon_seq = tx.sequence[s_off : e_off + 1]
            for start_rel in range(0, len(exon_seq) - 36):
                if exon_seq[start_rel : start_rel + 3] != "ATG":
                    continue
                for length in range(36, min(90, len(exon_seq) - start_rel + 1), 3):
                    orf_nt = exon_seq[start_rel : start_rel + length]
                    internal_stops = any(
                        orf_nt[i : i + 3] in stops for i in range(3, length - 3, 3)
                    )
                    if not internal_stops and orf_nt[-3:] in stops:
                        protein_seq, has_stop = translate_cdna(orf_nt)
                        if not has_stop or "*" in protein_seq or len(protein_seq) < 11:
                            continue
                        if tx.strand == "+":
                            b_start = exon.start + start_rel
                            b_end = b_start + length - 1
                            mut_pos = b_start + 12  # codon 5, base 1
                        else:
                            b_end = exon.end - start_rel
                            b_start = b_end - length + 1
                            mut_pos = b_end - 12
                        ref_tx_base = tx.sequence[tx.spliced_offset(mut_pos)]
                        ref_genomic = ref_tx_base if tx.strand == "+" else comp[ref_tx_base]
                        # Choose a guaranteed missense (non-stop, AA-changing) alt allele.
                        chosen_alt = None
                        for alt_g in ("A", "C", "G", "T"):
                            if alt_g == ref_genomic:
                                continue
                            alt_tx = alt_g if tx.strand == "+" else comp[alt_g]
                            mut_nt = orf_nt[:12] + alt_tx + orf_nt[13:]
                            mut_prot, mut_stop = translate_cdna(mut_nt)
                            if (
                                mut_stop
                                and len(mut_prot) == len(protein_seq)
                                and mut_prot != protein_seq
                            ):
                                chosen_alt = alt_g
                                break
                        if chosen_alt is None:
                            continue
                        rec = orfdata.ORFRecord(
                            orf_id=f"test_uorf_{gene.name}",
                            gene_id=gene.id,
                            gene_name=gene.name,
                            transcript_id=tx.id,
                            contig=tx.contig,
                            strand=tx.strand,
                            coding_blocks=((b_start, b_end),),
                            protein_sequence=protein_seq,
                            biotype="uORF",
                            ribosome_studies=(),
                            peptides=(),
                            genome_build=genome.reference_name,
                            species="human",
                            taxon_id=9606,
                            source="test_uorf_catalog",
                        )
                        variant = varcode.Variant(
                            tx.contig, mut_pos, ref_genomic, chosen_alt, genome=genome
                        )
                        return genome, tx, rec, variant
    raise AssertionError(f"No stopped single-exon ORF found in {gene_name}")


@dataclass
class _MockSequenceBundle:
    identity: str
    manifest: dict
    _records: list[dict]

    def records(self):
        return iter(self._records)

    def segments(self, min_length=8):
        return iter([])


def test_paired_orf_initiation_report_includes_silent_and_lost_starts(tmp_path):
    import csv
    import json
    from isovar.orf_start import initiation_prediction

    genome, tx, rec, missense = _find_stopped_uorf_on_grch38("PRAME")
    assert tx.id == "ENST00000398741" and tx.strand == "-"
    catalog = orfdata.ORFCatalog(records=(rec,), metadata={
        "genome_build": genome.reference_name, "species": "human",
        "taxon_id": 9606, "source": "test_uorf_catalog",
    })
    calls = [
        varcode.Variant("22", 22548443, "A", "C", genome),  # -3, protein unchanged
        varcode.Variant("22", 22548440, "T", "C", genome),  # start lost
        varcode.Variant("22", 22548437, "T", "C", genome),  # +4, protein changed
        missense,  # outside the model window
    ]
    report = topiary.VariantReport()
    fragments = fragments_from_variants(calls, nc_orf_catalog=catalog, variant_report=report)
    path = tmp_path / "variants.tsv.gz"
    report.write(path)
    with gzip.open(path, "rt") as stream:
        records = [json.loads(row["orf_outcomes"]) for row in csv.DictReader(stream, delimiter="\t")]
    assert records == [row["orf_outcomes"] for row in report.rows()]
    (silent,), (lost,), (changed,), (outside,) = records
    assert silent["initiation_efficiency"] == 75
    assert silent["baseline_initiation_efficiency"] == 43
    assert silent["initiation_efficiency_delta"] == 32
    assert lost["effect_type"] == "StartLoss" and lost["initiation_efficiency_delta"] is None
    assert "initiation_efficiency" not in lost
    assert changed["initiation_efficiency_delta"] == 17
    assert outside["initiation_efficiency_delta"] == 0

    coding = [f for f in fragments if f.source_type == "variant:ncorf_reference"]
    assert [f.annotations["initiation_efficiency"] for f in coding] == [60, 43]
    # Both upstream representations must give the same fields for the same context.
    rna = initiation_prediction("TCTTTGATGAG", 6)
    assert topiary.initiation_annotations(rna).items() <= coding[1].annotations.items()
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
    frame = TopiaryPredictor(models=model).predict_from_fragments(coding)
    assert set(frame.initiation_efficiency_delta) == {0, 17}
    selected = apply_filter(frame, Column("initiation_efficiency_delta") > 0)
    assert set(selected.initiation_efficiency) == {60}


def test_unbound_orf_stays_in_report_without_replacing_the_coding_effect():
    from dataclasses import replace

    genome, _, record, missense = _find_stopped_uorf_on_grch38()
    mismatch = replace(record, protein_sequence="A" + record.protein_sequence[1:])
    catalog = orfdata.ORFCatalog([mismatch], metadata={
        "genome_build": genome.reference_name, "species": "human",
        "taxon_id": 9606, "source": record.source,
    })
    live = missense.effects(extra_orfs=catalog, raise_on_error=False)
    failure, = live.orf_annotations
    assert failure.reference is None and failure.unresolved_reason
    for effects in (live, varcode.EffectCollection.from_json(live.to_json())):
        report = topiary.VariantReport()
        fragments = topiary.fragments_from_effects(effects, 11, variant_report=report)
        assert [f.fragment_id for f in fragments] == [
            f.fragment_id for f in topiary.fragments_from_effects(missense.effects(), 11)
        ]
        row, = report.rows()
        outcome, = row["orf_outcomes"]
        assert outcome["orf_id"] == record.orf_id
        assert outcome["unresolved_reason"] == failure.unresolved_reason
        assert "variant:ncorf_reference" not in row["fragment_sources"]


def test_joint_orf_models_with_the_same_name_are_separate_targets():
    from dataclasses import replace
    from types import SimpleNamespace

    genome, tx, record, missense = _find_stopped_uorf_on_grch38()
    other = replace(record, source="another_catalog")
    tumor = varcode.Variant("22", 22548437, "T", "C", genome)
    calls = varcode.VariantCollection([tumor, missense])
    live = calls.effects(
        extra_orfs=[record.bind(tx), other.bind(tx)],
        phase_resolver=SimpleNamespace(in_cis=lambda *args, **kwargs: True),
    )
    assert len(live.orf_annotations) == 6  # Two singles and a joint effect per model.
    for effects in (live, varcode.EffectCollection.from_json(live.to_json())):
        report = topiary.VariantReport()
        fragments = topiary.fragments_from_effects(effects, 11, variant_report=report)
        ordinary, first, second = topiary.unique_fragments(fragments)
        assert "orf_id" not in ordinary.annotations
        assert first.sequence == second.sequence and first.fragment_id != second.fragment_id
        assert {f.annotations["orf_source"] for f in (first, second)} == {record.source, other.source}
        for fragment in (first, second):
            assert fragment.target_intervals == [(1, 2), (4, 5)]
            assert set(fragment.annotations["phased_variants"]) == {v.short_description for v in calls}
        rows = list(report.rows())
        assert len(rows) == 2
        for row in rows:
            assert set(row["fragment_ids"]) == {f.fragment_id for f in fragments}
            assert {r["orf_source"] for r in row["orf_outcomes"]} == {record.source, other.source}


def test_catalog_preserves_both_phase_baselines_for_one_protein(tmp_path):
    genome, _, rec, _ = _find_stopped_uorf_on_grch38("PRAME")
    catalog = orfdata.ORFCatalog(records=(rec,), metadata={
        "genome_build": genome.reference_name, "species": "human",
        "taxon_id": 9606, "source": "test_uorf_catalog",
    })
    tumor = varcode.Variant("22", 22548437, "T", "C", genome)
    inherited = varcode.Variant("22", 22548443, "A", "C", genome)
    context = varcode.GermlineContext.from_variants([inherited])
    direct_report = topiary.VariantReport()
    combined_report = topiary.VariantReport()
    direct = fragments_from_ncorf_variants(
        [tumor], catalog, germline_variants=[inherited], variant_report=direct_report,
    )
    combined = fragments_from_variants(
        [tumor], nc_orf_catalog=catalog, germline=context, variant_report=combined_report,
    )
    coding = [f for f in combined if f.source_type == "variant:ncorf_reference"]
    assert len(coding) == 2 and coding[0].sequence == coding[1].sequence
    assert len({f.fragment_id for f in coding}) == 2
    assert [f.annotations for f in coding] == [f.annotations for f in direct]
    records = next(combined_report.rows())["orf_outcomes"]
    assert records == next(direct_report.rows())["orf_outcomes"]
    assert {r["phase"][0][1]: (r["baseline_initiation_efficiency"], r["initiation_efficiency_delta"])
            for r in records} == {"cis": (75, 19), "trans": (43, 17)}
    saved = tmp_path / "phased.tsv.gz"
    topiary.write_fragments(coding, saved)
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[8],
    ))
    frame = predictor.predict_from_fragments(topiary.read_fragments(saved))
    assert set(frame.initiation_efficiency_delta) == {17, 19}


def test_dna_only_ncorf_fragments_from_variants_without_bam():
    _genome, _tx, rec, variant = _find_stopped_uorf_on_grch38("PRAME")
    catalog = orfdata.ORFCatalog(
        records=(rec,),
        metadata={
            "genome_build": _genome.reference_name,
            "species": "human",
            "taxon_id": 9606,
            "source": "test_uorf_catalog",
        },
    )

    # Direct DNA-only ncORF translation via varcode.predict_orf_effects.
    nc_frags = fragments_from_ncorf_variants(
        [variant],
        catalog,
        sample_name="DNA_S1",
    )
    assert len(nc_frags) == 1
    frag = nc_frags[0]
    assert frag.source_type == "variant:ncorf_reference"
    assert frag.sample_name == "DNA_S1"
    assert frag.annotations["sequence_source"] == "varcode_translation"
    assert frag.annotations["orf_id"] == rec.orf_id
    assert frag.annotations["orf_biotype"] == "uORF"
    assert frag.target_intervals is not None and len(frag.target_intervals) == 1
    assert frag.reference_sequence is not None
    assert len(frag.reference_sequence) == len(frag.sequence)
    assert frag.sequence != frag.reference_sequence
    # No BAM -> never fabricate RNA read counts.
    assert frag.n_rna_alt_reads is None
    assert frag.n_rna_alt_fragments is None

    # Composed through fragments_from_variants(..., alignment_file=None, nc_orf_catalog=...)
    cohort = load_cohort_proxy_expression("SKCM")
    combined = fragments_from_variants(
        [variant],
        alignment_file=None,
        nc_orf_catalog=catalog,
        include_nc_orf_candidates=True,
        gene_expression=cohort,
        sample_name="DNA_S1",
    )
    nc_in_combined = [f for f in combined if f.source_type == "variant:ncorf_reference"]
    assert len(nc_in_combined) == 1
    assert nc_in_combined[0].provenance_of("gene_expression") == APPROXIMATED
    assert nc_in_combined[0].annotations["gene_expression_cancer_code"] == "SKCM"

    # Without nc_orf_catalog, include_nc_orf_candidates without BAM still fails loudly.
    with pytest.raises(TypeError, match="include_nc_orf_candidates"):
        fragments_from_variants([variant], alignment_file=None, include_nc_orf_candidates=True)

    # SV RNA options without BAM fail loudly.
    with pytest.raises(TypeError, match="sv_variants"):
        fragments_from_variants([variant], alignment_file=None, sv_variants=["sv1"])


def test_fragments_from_oncoref_bundle_supports_multispecies_policies_and_expression_gating():
    bundle = _MockSequenceBundle(
        identity="reference-mouse-test-p4",
        manifest={"species": "mouse", "bundle_id": "reference-mouse-test-p4"},
        _records=[
            {
                "record_id": "ENSMUSP000001",
                "sequence": "MERRRLWGSIQSRYISMSVWTSPRRLVELAGQS",
                "shared_sequence": "allow",
                "sequence_sha256": "abc123",
                "occurrences": [
                    {
                        "gene_id": "ENSMUSG000001",
                        "gene_symbol": "Prame",
                        "transcript_id": "ENSMUST000001.2",
                        "shared_sequence": "allow",
                        "direct_target_candidate": True,
                        "cancer_antigen_candidate": True,
                        "reproductive_antigen_candidate": True,
                        "decision_ids": ["ENT_PRAME"],
                    }
                ],
            },
            {
                "record_id": "ENSMUSP000002",
                "sequence": "MAAAABBBBCCCCDDDDEEEEFFFFGGGGHHHH",
                "shared_sequence": "exclude",
                "sequence_sha256": "def456",
                "occurrences": [
                    {
                        "gene_id": "ENSMUSG000002",
                        "gene_symbol": "Myh6",
                        "transcript_id": "ENSMUST000002.1",
                        "shared_sequence": "exclude",
                        "direct_target_candidate": True,
                        "cancer_antigen_candidate": False,
                        "reproductive_antigen_candidate": False,
                    }
                ],
            },
            {
                "record_id": "ENSMUSP000003",
                "sequence": "MTTTTVVVVWWWWYYYYAAAABBBBCCCCDDDD",
                "shared_sequence": "allow",
                "sequence_sha256": "ghi789",
                "occurrences": [
                    {
                        "gene_id": "ENSMUSG000003",
                        "gene_symbol": "Magea2",
                        "transcript_id": "ENSMUST000003.1",
                        "shared_sequence": "allow",
                        "direct_target_candidate": False,
                        "cancer_antigen_candidate": True,
                        "reproductive_antigen_candidate": False,
                    }
                ],
            },
        ],
    )

    # Default direct_cta omits Unsafe ("exclude") Myh6 and non-direct Magea2.
    direct = fragments_from_oncoref_bundle(bundle, sample_name="M1")
    assert len(direct) == 1
    assert direct[0].gene == "Prame"
    assert direct[0].gene_id == "ENSMUSG000001"
    assert direct[0].transcript_id == "ENSMUST000001"
    assert direct[0].source_type == "cta"
    assert direct[0].annotations["species"] == "mouse"
    assert direct[0].annotations["oncoref_bundle_id"] == "reference-mouse-test-p4"
    assert direct[0].annotations["oncoref_shared_sequence_role"] == "allow"

    # cancer_antigen policy includes both allowed Prame and Magea2 (still omits Unsafe Myh6).
    ca = fragments_from_oncoref_bundle(bundle, target_policy="cancer_antigen")
    assert {f.gene for f in ca} == {"Prame", "Magea2"}

    # Expression gating keeps only expressed CTAs with measured provenance.
    gated = fragments_from_oncoref_bundle(
        bundle,
        target_policy="cancer_antigen",
        expression={"ENSMUSG000001": 35.0, "ENSMUSG000003": 0.1},
        min_expression=1.0,
    )
    assert [f.gene for f in gated] == ["Prame"]
    assert gated[0].gene_expression == pytest.approx(35.0)
    assert gated[0].provenance_of("gene_expression") == MEASURED


def test_fragments_from_oncoref_bundle_preserves_aa21_selenocysteine():
    bundle = _MockSequenceBundle(
        identity="reference-aa21-test",
        manifest={"species": "human", "alphabet": "AA21", "bundle_id": "reference-aa21-test"},
        _records=[
            {
                "record_id": "ENSP00000354171",
                "sequence": "MERRRLWGSIQSRYIUMSVWTSPRRLVELAGQS",
                "shared_sequence": "allow",
                "sequence_sha256": "seleno123",
                "occurrences": [
                    {
                        "gene_id": "ENSG00000167468",
                        "gene_symbol": "SELENO_CTA",
                        "transcript_id": "ENST00000354171.12",
                        "shared_sequence": "allow",
                        "direct_target_candidate": True,
                    }
                ],
            }
        ],
    )
    frags = fragments_from_oncoref_bundle(bundle, sample_name="S1")
    assert len(frags) == 1
    assert frags[0].sequence == "MERRRLWGSIQSRYIUMSVWTSPRRLVELAGQS"
    assert "U" in frags[0].sequence
    assert frags[0].annotations["oncoref_bundle_id"] == "reference-aa21-test"


def test_fragments_from_oncoref_bundle_preserves_par_y_and_dotted_record_id_927():
    bundle = _MockSequenceBundle(
        identity="reference-par-y-test",
        manifest={"species": "human", "bundle_id": "reference-par-y-test"},
        _records=[
            {
                "record_id": "ENSP00000369423_X",
                "sequence": "MERRRLWGSIQSRYISMSVWTSPRRLVELAGQS",
                "shared_sequence": "allow",
                "occurrences": [
                    {
                        "gene_id": "ENSG00000182378",
                        "gene_symbol": "PLCXD1",
                        "transcript_id": "ENST00000369423.7",
                        "shared_sequence": "allow",
                        "direct_target_candidate": True,
                    },
                    {
                        "gene_id": "ENSG00000182378_PAR_Y",
                        "gene_symbol": "PLCXD1",
                        "transcript_id": "ENST00000369423.7_PAR_Y",
                        "shared_sequence": "allow",
                        "direct_target_candidate": True,
                    },
                ],
            },
            {
                "record_id": "rec.001.v2",
                "sequence": "MTTTTVVVVWWWWYYYYAAAABBBBCCCCDDDD",
                "shared_sequence": "allow",
                "occurrences": [
                    {
                        "gene_id": "CUSTOM_GENE",
                        "gene_symbol": "CUSTOM",
                        "shared_sequence": "allow",
                        "direct_target_candidate": True,
                    }
                ],
            },
        ],
    )
    frags = fragments_from_oncoref_bundle(bundle)
    by_gene_id = {f.gene_id: f.transcript_id for f in frags}
    assert by_gene_id == {
        "ENSG00000182378": "ENST00000369423",
        "ENSG00000182378_PAR_Y": "ENST00000369423_PAR_Y",
        "CUSTOM_GENE": "rec.001.v2",
    }


def test_fragments_from_named_sequences_and_fasta_for_viral_targets(tmp_path):
    named = fragments_from_named_sequences(
        {"HPV16_E6": "MHQKRTAMFQDPQERPRKLPQLCTELQTTI", "HPV16_E7": "MHGDTPTLHEYMLDLQPETTDLYCYEQLND"},
        source_type="viral:hpv16",
        species="hpv16",
        sample_name="P1",
    )
    assert len(named) == 2
    assert all(f.source_type == "viral:hpv16" for f in named)
    assert all(f.sample_name == "P1" for f in named)
    assert all(f.annotations["species"] == "hpv16" for f in named)
    assert named[0].annotations["source_sequence_name"] == "HPV16_E6"

    fasta_gz = tmp_path / "hpv16.fa.gz"
    with gzip.open(fasta_gz, "wt", encoding="utf-8") as handle:
        handle.write(">HPV16_E6\nMHQKRTAMFQDPQERPRKLPQLCTELQTTI\n>HPV16_E7\nMHGDTPTLHEYMLDLQPETTDLYCYEQLND\n")
    from_fa = fragments_from_fasta(
        fasta_gz,
        source_type="viral:hpv16",
        species="hpv16",
        sample_name="P1",
    )
    assert len(from_fa) == 2
    assert [f.sequence for f in from_fa] == [f.sequence for f in named]
    assert all(f.annotations["sequence_source"] == "fasta" for f in from_fa)
    assert all(f.annotations["fasta_file"] == "hpv16.fa.gz" for f in from_fa)


def test_composed_dna_only_multimodal_pipeline_scores_all_target_classes_without_bam():
    _genome, _tx, rec, variant = _find_stopped_uorf_on_grch38("PRAME")
    catalog = orfdata.ORFCatalog(
        records=(rec,),
        metadata={
            "genome_build": _genome.reference_name,
            "species": "human",
            "taxon_id": 9606,
            "source": "test_uorf_catalog",
        },
    )

    # 1. DNA-only ncORF + canonical variants
    var_frags = fragments_from_variants(
        [variant],
        alignment_file=None,
        nc_orf_catalog=catalog,
        sample_name="DNA_MULTI",
    )
    # 2. OncoRef bundle CTA
    bundle = _MockSequenceBundle(
        identity="human-bundle-test",
        manifest={"species": "human", "bundle_id": "human-bundle-test"},
        _records=[
            {
                "record_id": "ENSP_PRAME",
                "sequence": "MERRRLWGSIQSRYISMSVWTSPRRLVELAGQS",
                "shared_sequence": "allow",
                "occurrences": [
                    {
                        "gene_id": "ENSG00000185686",
                        "gene_symbol": "PRAME",
                        "transcript_id": "ENST00000398741",
                        "shared_sequence": "allow",
                        "direct_target_candidate": True,
                    }
                ],
            }
        ],
    )
    cta_frags = fragments_from_oncoref_bundle(bundle, sample_name="DNA_MULTI")
    # 3. Viral protein
    viral_frags = fragments_from_named_sequences(
        {"HPV16_E7": "MHGDTPTLHEYMLDLQPETTDLYCYEQLND"},
        source_type="viral:hpv16",
        species="hpv16",
        sample_name="DNA_MULTI",
    )

    all_frags = [*var_frags, *cta_frags, *viral_frags]
    assert all(isinstance(f, ProteinFragment) for f in all_frags)

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*02:01"],
            default_peptide_lengths=[9],
        )
    )
    df = predictor.predict_from_fragments(all_frags)
    source_types = set(df["source_type"])
    assert "variant:ncorf_reference" in source_types
    assert "cta" in source_types
    assert "viral:hpv16" in source_types
    assert "n_rna_alt_reads" not in df.columns

    viral_only = apply_filter(df, Column("source_type").eq("viral:hpv16"))
    assert not viral_only.empty
    assert set(viral_only["source_type"]) == {"viral:hpv16"}


def test_dna_target_parity_top_level_exports():
    for name in (
        "fragments_from_fasta",
        "fragments_from_named_sequences",
        "fragments_from_ncorf_variants",
        "fragments_from_oncoref_bundle",
    ):
        assert hasattr(topiary, name)
