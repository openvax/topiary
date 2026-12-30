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

import pytest
from mhctools import NetMHCpan
from pyensembl import ensembl_grch37
from topiary import TopiaryPredictor
from topiary.protein_inputs import protein_scan_flank_lengths
from varcode import Variant, VariantCollection

from .common import eq_

pytestmark = pytest.mark.netmhc

# GRCh37 missense SNVs: LOXL4 p.V263M (chr10:100018900 C>T) and
# PRRG4 p.G116S (chr11:32861682 G>A).
variants = VariantCollection(
    [
        Variant(contig=10, start=100018900, ref="C", alt="T", genome=ensembl_grch37),
        Variant(contig=11, start=32861682, ref="G", alt="A", genome=ensembl_grch37),
    ]
)

alleles = ["A02:01", "a0204", "B*07:02", "HLA-B14:02", "HLA-C*07:02", "hla-c07:01"]

@pytest.fixture(scope="module")
def mhc_model():
    return NetMHCpan(alleles=alleles, default_peptide_lengths=[9])


def test_epitope_prediction_without_padding(mhc_model):
    output_without_padding = TopiaryPredictor(
        mhc_model=mhc_model, only_novel_epitopes=True
    ).predict_from_variants(variants=variants)
    # one prediction for each variant * number of alleles
    # mhctools >= 4.52.34 enables NetMHCpan 4.2 protein-flank context (-context),
    # shifting one borderline binder across the 500 nM cutoff (4 vs 5 without context).
    strong_binders = output_without_padding[output_without_padding.affinity <= 500]
    expected_strong = 4 if getattr(mhc_model, "uses_flanking_sequences", False) else 5
    eq_(len(strong_binders), expected_strong)
    # new API: verify kind column exists and has expected values
    assert "kind" in output_without_padding.columns
    assert "pMHC_affinity" in output_without_padding["kind"].values


def test_epitope_prediction_with_invalid_padding(mhc_model):
    with pytest.raises(ValueError):
        TopiaryPredictor(
            mhc_model=mhc_model, padding_around_mutation=7
        ).predict_from_variants(variants=variants)


def test_epitope_prediction_with_zero_padding_uses_the_minimum(mhc_model):
    """Zero padding is not invalid — it asks for the minimum (#363).

    This test was a copy of the one above, passing 7 as well, so nothing
    covered 0. Falsy padding means "work out what the epitope lengths need":
    8 for 9-mers, so the mutation keeps a full window either side.
    """
    predictor = TopiaryPredictor(mhc_model=mhc_model, padding_around_mutation=0)
    flank_pad = max(protein_scan_flank_lengths(mhc_model) or (0, 0))
    assert predictor.candidate_padding == 8
    assert predictor.padding_around_mutation == 8 + flank_pad
    assert not predictor.predict_from_variants(variants=variants).empty


def test_epitope_prediction_with_valid_padding(mhc_model):
    predictor = TopiaryPredictor(
        mhc_model=mhc_model, padding_around_mutation=8, only_novel_epitopes=True
    )
    output_with_padding = predictor.predict_from_variants(variants=variants)
    # 6 alleles * 2 mutations * 9 distinct windows = 108 affinity predictions
    # NetMHCpan 4.1+ also emits presentation rows, so total is 2x
    affinity_preds = output_with_padding[output_with_padding.kind == "pMHC_affinity"]
    eq_(len(affinity_preds), 108)
