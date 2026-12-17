"""Synthetic OrgDb builder/query integration; no real research data or network."""
import copy
import socket
import sqlite3
import warnings

import numpy as np
import pandas as pd
import importlib.util
import pytest

from sctidy.core import gene_annotation_db as annotation
from sctidy.stats.overrepresentation import add_enrichment_gene_symbols as annotate
from sctidy.stats.overrepresentation import enrich_gene_sets as ora

needs_gseapy = pytest.mark.skipif(importlib.util.find_spec('gseapy') is None, reason='optional gseapy backend not installed')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("network forbidden")
    monkeypatch.setattr(socket, "socket", fail)
    monkeypatch.setattr(socket, "create_connection", fail)


@pytest.fixture
def databases(tmp_path, monkeypatch):
    paths = {}
    for species, taxid, schema, suffix in [
        ("hsa", "9606", "HUMAN_DB", "H"),
        ("mmu", "10090", "MOUSE_DB", "M"),
    ]:
        source = tmp_path / f"{species}-source.sqlite"
        target = tmp_path / f"{species}.sqlite"
        with sqlite3.connect(source) as con:
            con.executescript("""
                CREATE TABLE metadata(name TEXT, value TEXT);
                CREATE TABLE genes(_id INTEGER, gene_id TEXT);
                CREATE TABLE gene_info(_id INTEGER, gene_name TEXT, symbol TEXT);
                CREATE TABLE ensembl(_id INTEGER, ensembl_id TEXT);
            """)
            con.executemany("INSERT INTO metadata VALUES (?, ?)",
                            [("TAXID", taxid), ("DBSCHEMA", schema)])
            con.executemany("INSERT INTO genes VALUES (?, ?)",
                            [(1, "1"), (2, "2"), (3, "0"), (4, "4"), (5, "5")])
            # Builder sorts candidates; insertion order deliberately differs.
            con.executemany("INSERT INTO gene_info VALUES (?, ?, ?)",
                            [(1, "one", "Z" + suffix), (1, "one", "A" + suffix),
                             (1, "one", "A" + suffix), (2, "two", "B" + suffix),
                             (3, "zero", "ZERO" + suffix), (4, "null", None),
                             (5, "blank", " ")])
        annotation.build_gene_annotation_db(source, target, species={"hsa": "human", "mmu": "mouse"}[species],
                                           source_version="synthetic")
        paths[species] = target
    monkeypatch.setattr(annotation, "_internal_db_path", lambda species: paths[species])
    return paths


@pytest.mark.parametrize("species,suffix", [("human", "H"), ("mouse", "M")])
def test_collection_positions_candidates_and_nonmutation(databases, species, suffix):
    table = pd.DataFrame({"genes": [("2", "1", "2", "0", "missing", None, pd.NA, ""),
                                    ["1", "4", "5"], (), [], None, pd.NA, np.nan],
                          "p_value": [0.01, 0.2, 1, 1, 1, 1, 1]},
                         index=pd.Index([3, 3, 1, 2, 2, 4, 0], name="row"))
    table.attrs = {"analysis": {"method": "ORA", "options": [1]}}
    original = copy.deepcopy(table)
    with pytest.warns(UserWarning, match="3 ENTREZID") as records:
        result = annotate(table, species=species)
    assert len(records) == 1
    assert type(result) is pd.DataFrame and result is not table
    assert result.gene_symbols.iloc[0] == ("B" + suffix, "A" + suffix + ";Z" + suffix,
                                           "B" + suffix, "ZERO" + suffix, "missing", None, pd.NA, "")
    assert result.gene_symbols.iloc[1] == ["A" + suffix + ";Z" + suffix, "4", "5"]
    assert result.gene_symbols.iloc[2:4].tolist() == [(), []]
    assert result.gene_symbols.iloc[4] is None
    assert result.gene_symbols.iloc[5] is pd.NA
    assert np.isnan(result.gene_symbols.iloc[6])
    pd.testing.assert_frame_equal(table, original)
    pd.testing.assert_frame_equal(result.drop(columns="gene_symbols"), original)
    assert result.attrs == original.attrs
    result.loc[1, "p_value"] = 99
    result.attrs["analysis"]["options"].append(2)
    pd.testing.assert_frame_equal(table, original)
    assert table.attrs == original.attrs


@pytest.mark.parametrize("dtype", [object, "string", "category"])
def test_slash_strings_and_exact_namespace(databases, dtype):
    table = pd.DataFrame({"geneID": pd.Series(
        ["2 / 1/2/0", "", "   ", None, "001/AH/ENSG1/4/5", "1//2/"], dtype=dtype)})
    with pytest.warns(UserWarning, match="5 ENTREZID") as records:
        result = annotate(table, gene_id_column="geneID", gene_symbol_column="SYMBOL", species='human')
    assert len(records) == 1
    assert result.SYMBOL.iloc[:3].tolist() == ["BH/AH;ZH/BH/ZEROH", "", ""]
    assert pd.isna(result.SYMBOL.iloc[3])
    assert result.SYMBOL.iloc[4:].tolist() == ["001/AH/ENSG1/4/5", "AH;ZH//BH/"]
    pd.testing.assert_frame_equal(result.drop(columns="SYMBOL"), table)


@pytest.mark.parametrize("values", [[], [None, pd.NA, np.nan], [(), [], None], ["", "  ", None],
                                    [(None, pd.NA, ""), [np.nan, " "]]])
def test_empty_or_missing_never_queries(monkeypatch, values):
    def fail(*args, **kwargs):
        raise AssertionError("database must not be queried")
    monkeypatch.setattr(annotation, "convert_gene_ids", fail)
    table = pd.DataFrame({"genes": pd.Series(values, dtype=object)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = annotate(table, species='human')
        empty = annotate(pd.DataFrame(), species='human')
    assert result.shape == (len(values), 2)
    assert empty.shape == (0, 1)
    assert empty.columns.tolist() == ["gene_symbols"]
    if len(values) == 3 and isinstance(values[0], tuple):
        assert result.gene_symbols.tolist() == [(), [], None]


@pytest.mark.parametrize("values,error", [
    ([("1",), "2"], ValueError), ([[], ""], ValueError),
    ([1], TypeError), ([0], TypeError), ([False], TypeError),
    ([[1]], TypeError), ([("1", ["2"])], TypeError),
    ([{"1"}], TypeError), ([{"id": "1"}], TypeError),
    ([np.array(["1"])], TypeError), ([b"1"], TypeError),
])
def test_invalid_values_before_query(monkeypatch, values, error):
    def fail(*args, **kwargs):
        raise AssertionError("query before validation")
    monkeypatch.setattr(annotation, "convert_gene_ids", fail)
    with pytest.raises(error):
        annotate(pd.DataFrame({"genes": values}), species='human')


@pytest.mark.parametrize("table,kwargs,error,match", [
    ([], {}, TypeError, "DataFrame"),
    (pd.DataFrame({"genes": [()]}), {"species": "hsa"}, ValueError, "use species='human'"),
    (pd.DataFrame(), {"species": None}, ValueError, "species"),
    (pd.DataFrame(), {"species": []}, ValueError, "species"),
    (pd.DataFrame(), {"gene_id_column": " "}, ValueError, "column"),
    (pd.DataFrame(), {"gene_symbol_column": 1}, ValueError, "column"),
    (pd.DataFrame({"x": [1]}), {}, ValueError, "Missing"),
    (pd.DataFrame(columns=["gene_symbols"]), {}, ValueError, "already exists"),
    (pd.DataFrame({"genes": [()]}), {"gene_symbol_column": "genes"}, ValueError, "already exists"),
    (pd.DataFrame(columns=["genes", "genes"]), {}, ValueError, "duplicate"),
    (pd.DataFrame(columns=["x", "x"]), {}, ValueError, "duplicate"),
    (pd.DataFrame(columns=pd.MultiIndex.from_tuples([("genes", "a")])), {}, ValueError, "flat"),
])
def test_invalid_tables_and_options(monkeypatch, table, kwargs, error, match):
    def fail(*args, **kwargs):
        raise AssertionError("query before validation")
    monkeypatch.setattr(annotation, "convert_gene_ids", fail)
    with pytest.raises(error, match=match):
        annotate(table, **{'species': 'human', **kwargs})


def test_explicit_entrez_single_query(databases, monkeypatch):
    original = annotation.convert_gene_ids
    calls = []
    def capture(ids, **kwargs):
        calls.append((ids, kwargs))
        return original(ids, **kwargs)
    monkeypatch.setattr(annotation, "convert_gene_ids", capture)
    annotate(pd.DataFrame({"genes": [("1", "2", "1"), ("2", "0")]}), species='human')
    assert calls == [(["1", "2", "0"], {"species": "human", "from_type": "ENTREZID"})]


@needs_gseapy
def test_ora_annotation_pipeline(databases):
    from sctidy.core.pipeline import exec_pipeline
    query, sets, background = ["2", "1"], {"hit": ["1", "2"], "zero": ["3"]}, ["1", "2", "3", "0"]
    original = ora(query, gene_sets=sets, background=background, min_gene_set_size=1)
    namespace = dict(query=query, sets=sets, background=background, ora=ora, annotate=annotate)
    exec_pipeline("result = query >>> ora(gene_sets=sets, background=background, min_gene_set_size=1) >>> annotate(species='human')",
                  namespace=namespace)
    result = namespace["result"]
    assert result.gene_symbols.tolist() == [("BH", "AH;ZH"), ()]
    pd.testing.assert_frame_equal(result.drop(columns="gene_symbols"), original)


def test_database_failure_is_not_hidden(tmp_path, monkeypatch):
    monkeypatch.setattr(annotation, "_internal_db_path", lambda species: tmp_path / "missing.sqlite")
    table = pd.DataFrame({"genes": [("1",)]})
    with pytest.raises(FileNotFoundError):
        annotate(table, species='human')
    assert table.columns.tolist() == ["genes"]
