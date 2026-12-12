"""flatten_cellchat_db: native CellChatDB tables -> flattened resource table."""
import pandas as pd
import pytest

from sctidy.communication._cellchat_native import flatten_cellchat_db
from sctidy.communication.cellchat import validate_resource


def database():
    interaction = pd.DataFrame(
        {'ligand': ['L1', 'L2', 'L3'], 'receptor': ['R1_R2', 'R3', 'R4'],
         'pathway_name': ['P1', 'P1', 'P2'],
         'agonist': ['ag', '', ''], 'antagonist': ['', '', ''],
         'co_A_receptor': ['', 'coA', ''], 'co_I_receptor': ['', '', '']},
        index=['L1_R1_R2', 'L2_R3', 'L3_R4'])
    complex_ = pd.DataFrame({'subunit_1': ['R1'], 'subunit_2': ['R2'], 'subunit_3': ['']}, index=['R1_R2'])
    cofactor = pd.DataFrame({'cofactor1': ['G1', 'G3'], 'cofactor2': ['G2', '']}, index=['ag', 'coA'])
    return {'tables': {'interaction': interaction, 'complex': complex_, 'cofactor': cofactor}}


def test_complexes_and_cofactors_resolved():
    got = flatten_cellchat_db(database())
    assert got['interaction_id'].tolist() == ['L1_R1_R2', 'L2_R3', 'L3_R4']
    first = got.iloc[0]
    assert first['receptor_subunits'] == ['R1', 'R2'] and first['ligand_subunits'] == []
    assert first['agonist'] == ['G1', 'G2']
    assert got.iloc[1]['co_A_receptor'] == ['G3']
    pd.testing.assert_frame_equal(got, validate_resource(got))


def test_genes_drop_unmeasured_interactions_and_cofactor_members():
    genes = ['L1', 'R1', 'R2', 'G1', 'L2']  # R3 (L2_R3) and L3/R4 not measured
    got = flatten_cellchat_db(database(), genes=pd.Index(genes))
    assert got['interaction_id'].tolist() == ['L1_R1_R2']
    assert got.iloc[0]['agonist'] == ['G1']


def test_pathways():
    assert flatten_cellchat_db(database(), pathways='P2')['interaction_id'].tolist() == ['L3_R4']
    assert len(flatten_cellchat_db(database(), pathways=['P1', 'P2'])) == 3
    with pytest.raises(ValueError, match='absent'):
        flatten_cellchat_db(database(), pathways=['nope'])
    with pytest.raises(ValueError, match='no interaction'):
        flatten_cellchat_db(database(), pathways=['P2'], genes=['L3'])
    with pytest.raises(TypeError):
        flatten_cellchat_db(pd.DataFrame())
