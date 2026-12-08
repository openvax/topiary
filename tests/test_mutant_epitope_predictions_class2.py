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
from mhctools import NetMHCIIpan
from pyensembl import ensembl_grch37
from topiary import TopiaryPredictor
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

alleles = ["HLA-DPA1*01:05/DPB1*100:01", "DRB10102"]

@pytest.fixture(scope="module")
def mhc_model():
    return NetMHCIIpan(alleles=alleles, default_peptide_lengths=[15, 16])


def test_netmhcii_pan_epitopes(mhc_model):
    epitope_predictions = TopiaryPredictor(
        mhc_model=mhc_model, only_novel_epitopes=True
    ).predict_from_variants(variants=variants)

    # expect (15 + 16 mutant peptides) * (2 alleles) * 2 variants =
    # 124 total epitope predictions
    eq_(len(epitope_predictions), 124)
    unique_alleles = set(epitope_predictions.allele)
    assert len(unique_alleles) == 2, "Expected 2 unique alleles, got %s" % (
        unique_alleles,
    )
    unique_lengths = set(epitope_predictions.peptide_length)
    assert unique_lengths == {
        15,
        16,
    }, "Expected epitopes of length 15 and 16 but got lengths %s" % (unique_lengths,)
