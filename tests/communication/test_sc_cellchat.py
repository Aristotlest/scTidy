"""Independent regression tests for the native sc_cellchat implementation.

The expected score below is written from the CellChat R function definitions
(an extract kept with the local validation artefacts, SCTIDY_VALIDATION_DIR) and
is deliberately not delegated to implementation helpers.
"""
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sctidy.communication import cellchat as cc


GENES = ["L", "R", "L1", "L2", "R1", "R2", "A", "I", "Ag", "Ant"]


def resource(rows=None, index=None):
    if rows is None:
        rows = [
            dict(interaction_id="edge-main", ligand="L", receptor="R",
                 ligand_subunits="L1|L2", receptor_subunits="R1|R2",
                 agonist="Ag", antagonist="Ant", co_A_receptor="A",
                 co_I_receptor="I", pathway_name="P1"),
        ]
    out = pd.DataFrame(rows, index=index)
    return out


def registered_adata(x, groups=("g1", "g1", "g2", "g2"), *, sparse_x=False,
                     var_names=GENES, raw=None):
    x = np.asarray(x)
    matrix = sparse.csr_matrix(x) if sparse_x else x.copy()
    a = ad.AnnData(matrix, obs=pd.DataFrame({"group": list(groups)}),
                   var=pd.DataFrame(index=var_names))
    a.uns["sctidy"] = {"sources": {"X": {"kind": "normalized"}}}
    if raw is not None:
        raw_a = ad.AnnData(np.asarray(raw, dtype=float),
                           var=pd.DataFrame(index=GENES))
        a.raw = raw_a
        a.uns["sctidy"]["sources"]["raw"] = {"kind": "normalized"}
    return a


def expected_score(avg, row, genes, kh, n):
    """Hand-computed CellChat score: LR Hill, cofactors, then modifiers."""
    def expr(side):
        names = row[side + "_subunits"] or [row[side]]
        values = np.asarray([avg[:, genes[g]] for g in names], float)
        return values[0] if len(values) == 1 else np.exp(np.mean(np.log(values), axis=0))

    ligand, receptor = expr("ligand"), expr("receptor")
    for g in row["co_A_receptor"]:
        receptor = receptor * (1.0 + avg[:, genes[g]])
    for g in row["co_I_receptor"]:
        receptor = receptor / (1.0 + avg[:, genes[g]])
    lr = ligand[:, None] * receptor[None, :]
    score = lr**n / (kh**n + lr**n)
    for col, activating in (("agonist", True), ("antagonist", False)):
        factor = np.ones(avg.shape[0])
        for g in row[col]:
            q = avg[:, genes[g]]
            h = q**n / (kh**n + q**n)
            factor *= (1.0 + h) if activating else (1.0 - h)
        score *= factor[:, None] * factor[None, :]
    return score


def test_full_hand_score_complex_both_sides_cofactors_hill_modifiers():
    row = cc.validate_resource(resource()).iloc[0]
    gene_index = {g: i for i, g in enumerate(GENES)}
    avg = np.array([
        [0.8, 0.0, 0.4, 0.9, 0.3, 0.6, 0.2, 0.1, 0.7, 0.5],
        [0.2, 0.0, 0.5, 0.2, 0.8, 0.4, 0.4, 0.3, 0.1, 0.9],
    ])
    got = cc._score(avg, row, gene_index, Kh=0.7, n=2)
    want = expected_score(avg, row, gene_index, kh=0.7, n=2)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    # Both directions must use agonist and antagonist group factors.
    assert not np.isclose(got[0, 1], got[1, 0])


def test_interaction_order_does_not_change_scores_or_mutate_resource():
    rows = [
        dict(interaction_id="complex", ligand="L", receptor="R", ligand_subunits="L1|L2",
             receptor_subunits="", agonist="Ag", antagonist="Ant",
             co_A_receptor="A", co_I_receptor="I", pathway_name="P"),
        dict(interaction_id="simple", ligand="L", receptor="R", ligand_subunits="",
             receptor_subunits="", agonist="", antagonist="", co_A_receptor="",
             co_I_receptor="", pathway_name="P"),
    ]
    x = np.arange(40, dtype=float).reshape(4, 10) + 1
    a = registered_adata(x)
    r = resource(rows, index=["custom-a", "custom-b"])
    before = r.copy(deep=True)
    first = cc.infer_cellchat_communication(a, source="X", groupby="group",
                                             species="human", resource=r, n_boot=2, random_seed=4)
    second = cc.infer_cellchat_communication(a, source="X", groupby="group",
                                              species="human", resource=r.iloc[::-1], n_boot=2, random_seed=4)
    for interaction_id in ("complex", "simple"):
        p1 = first["interactions"].query("interaction_id == @interaction_id").sort_values(["source", "target"]).prob.to_numpy()
        p2 = second["interactions"].query("interaction_id == @interaction_id").sort_values(["source", "target"]).prob.to_numpy()
        np.testing.assert_allclose(p1, p2)
    pd.testing.assert_frame_equal(r, before)


def test_permuted_group_averages_are_computed_once_per_permutation(monkeypatch):
    rows = [dict(interaction_id=f"i{k}", ligand="L", receptor="R", ligand_subunits="",
                 receptor_subunits="", agonist="", antagonist="", co_A_receptor="",
                 co_I_receptor="", pathway_name="P") for k in range(5)]
    rng = np.random.default_rng(3)
    a = registered_adata(rng.random((6, 10)), groups=("g1", "g1", "g1", "g2", "g2", "g2"))
    kwargs = dict(source="X", groupby="group", species="human", resource=resource(rows),
                  n_boot=4, random_seed=2)
    calls = []
    original = cc._group_average
    monkeypatch.setattr(cc, "_group_average", lambda *args: calls.append(1) or original(*args))
    got = cc.infer_cellchat_communication(a, **kwargs)
    # One observed aggregation plus one per permutation, shared by all interactions.
    assert len(calls) == 1 + 4
    labels = a.obs["group"].to_numpy()
    groups = sorted(set(labels))
    x = a.X / a.X.max()
    stream = np.random.default_rng(2)
    perms = np.column_stack([stream.permutation(6) for _ in range(4)])
    avg = original(x, labels, groups, "triMean")
    fraction = np.array([3, 3]) / 6
    weight = np.outer(fraction, fraction)
    genes = {g: i for i, g in enumerate(GENES)}
    row = cc.validate_resource(resource(rows)).iloc[0]
    obs = cc._score(avg, row, {"L": genes["L"], "R": genes["R"]}, 0.5, 1) * weight
    hits = sum(cc._score(original(x, labels[perms[:, b]], groups, "triMean"), row,
                         {"L": genes["L"], "R": genes["R"]}, 0.5, 1) * weight > obs
               for b in range(4))
    table = got["interactions"].query("interaction_id == 'i0'").set_index(["source", "target"])
    for si, s in enumerate(groups):
        for ti, t in enumerate(groups):
            assert table.loc[(s, t), "p_value"] == (1.0 if obs[si, ti] == 0 else hits[si, ti] / 4)


def test_integer_normalized_matrix_and_custom_resource_index():
    rows = [dict(interaction_id="x", ligand="L", receptor="R", pathway_name="Path")]
    a = registered_adata(np.array([[1] * 10, [2] * 10, [3] * 10, [4] * 10], dtype=int))
    got = cc.infer_cellchat_communication(a, source="X", groupby="group", species="mouse",
                                          resource=resource(rows, index=[99]), n_boot=1)
    assert got["interactions"].interaction_id.tolist() == ["x"] * 4
    assert got["provenance"]["species"] == "mouse"


def test_raw_source_uses_raw_axis_not_current_var_axis():
    current = np.ones((4, 2))
    raw = np.zeros((4, 10)); raw[:, GENES.index("L")] = 3; raw[:, GENES.index("R")] = 2
    a = registered_adata(current, var_names=["other1", "other2"], raw=raw)
    # Current X lacks the remaining raw genes, while raw contains the selected axis.
    got = cc.infer_cellchat_communication(a, source="raw", groupby="group", species="human",
                                          resource=resource([dict(interaction_id="x", ligand="L", receptor="R", pathway_name="P")]), n_boot=1)
    assert len(got["interactions"]) == 4


@pytest.mark.parametrize("kwargs", [
    {"species": "rat"}, {"n_boot": True}, {"n_boot": 0}, {"n_boot": 1.5},
    {"kh": np.nan}, {"kh": 0}, {"hill_n": np.inf}, {"hill_n": -1},
    {"aggregator": "median"}, {"threshold": np.nan},
    {"kh": True}, {"hill_n": True}, {"threshold": True},
    {"threshold": -0.1}, {"threshold": 1.1}, {"random_seed": True},
    {"random_seed": -1}, {"random_seed": 1.5}, {"max_memory_bytes": True},
    {"max_memory_bytes": np.nan}, {"max_memory_bytes": 0}, {"max_memory_bytes": 1.5},
])
def test_invalid_parameters_are_rejected(kwargs):
    args = dict(source="X", groupby="group", species="human", resource=resource(), n_boot=1)
    args.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        cc.infer_cellchat_communication(registered_adata(np.ones((4, 10))), **args)


@pytest.mark.parametrize("bad", [None, "", "  ", np.nan, ["L", "L"], [1]])
def test_resource_ids_and_gene_fields_are_strict(bad):
    rows = [dict(interaction_id=bad, ligand="L", receptor="R", pathway_name="P")]
    with pytest.raises((ValueError, TypeError)):
        cc.validate_resource(resource(rows))


@pytest.mark.parametrize("axis,bad", [
    ("cell_duplicate", "c1"), ("cell", ""), ("cell", " "),
    ("gene_duplicate", "L"), ("gene", ""), ("gene", " "),
    ("group", ""), ("group", "  "), ("group", None), ("group", 3),
])
def test_duplicate_and_nonblank_metadata_ids_and_groups_rejected(axis, bad):
    a = registered_adata(np.ones((4, 10)))
    if axis == "cell_duplicate":
        a.obs_names = ["c1", "c1", "c2", "c3"]
    elif axis == "cell":
        a.obs_names = [bad] + list(a.obs_names[1:])
    elif axis == "gene_duplicate":
        a.var_names = ["L"] * 10
    elif axis == "gene":
        a.var_names = list(a.var_names[:-1]) + [bad]
    else:
        a.obs.iloc[0, a.obs.columns.get_loc("group")] = bad
    # Use only L/R so rejecting a blank unused gene cannot be explained by
    # a resource-gene mismatch.
    r = resource([dict(interaction_id="lr", ligand="L", receptor="R", pathway_name="P")])
    with pytest.raises(ValueError):
        cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=r, n_boot=1)


@pytest.mark.parametrize("kind", ["bool", "nan", "negative", "inf"])
def test_expression_values_rejected(kind):
    x = np.ones((4, 10))
    if kind == "bool": x = x.astype(bool)
    if kind == "nan": x[0, 0] = np.nan
    if kind == "negative": x[0, 0] = -1
    if kind == "inf": x[0, 0] = np.inf
    with pytest.raises(ValueError):
        cc.infer_cellchat_communication(registered_adata(x), source="X", groupby="group",
                                        species="human", resource=resource(), n_boot=1)


def test_sparse_dense_equivalence_and_input_protection():
    x = np.arange(40, dtype=float).reshape(4, 10) + 1
    dense = registered_adata(x)
    sp = registered_adata(x, sparse_x=True)
    before = dense.copy()
    d = cc.infer_cellchat_communication(dense, source="X", groupby="group", species="human", resource=resource(), n_boot=3, random_seed=19)
    s = cc.infer_cellchat_communication(sp, source="X", groupby="group", species="human", resource=resource(), n_boot=3, random_seed=19)
    np.testing.assert_allclose(d["interactions"].prob, s["interactions"].prob)
    np.testing.assert_array_equal(dense.X, before.X)
    pd.testing.assert_frame_equal(dense.obs, before.obs)
    pd.testing.assert_frame_equal(dense.var, before.var)
    assert dense.uns == before.uns


def test_memory_budget_guards_permutations_and_lr_tensors_before_toarray(monkeypatch):
    x = sparse.csr_matrix(np.ones((8, 10)))
    a = registered_adata(x.toarray(), groups=["g1"] * 4 + ["g2"] * 4, sparse_x=True)
    many = resource([dict(interaction_id=f"x{i}", ligand="L", receptor="R", pathway_name="P") for i in range(30)])
    with pytest.raises(MemoryError):
        cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=many,
                                        n_boot=100, max_memory_bytes=1)
    called = False
    original = sparse.csr_matrix.toarray
    def forbidden(self, *args, **kwargs):
        nonlocal called
        called = True
        return original(self, *args, **kwargs)
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    with pytest.raises(MemoryError):
        cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=many,
                                        n_boot=100, max_memory_bytes=1)
    assert not called


def test_population_size_scales_probability_and_preserves_fixed_seed_pvalues():
    x = np.tile(np.arange(1, 11, dtype=float), (5, 1))
    a = registered_adata(x, groups=("small", "large", "large", "large", "small"))
    kwargs = dict(source="X", groupby="group", species="human", resource=resource(), n_boot=5, random_seed=13)
    legacy = cc.infer_cellchat_communication(a, **kwargs, population_size=False)
    sized = cc.infer_cellchat_communication(a, **kwargs)
    assert cc.infer_cellchat_communication(a, **kwargs)["provenance"]["population_size"] is True
    scale = np.outer([2 / 5, 3 / 5], [2 / 5, 3 / 5]).ravel()
    np.testing.assert_allclose(sized["interactions"].prob, legacy["interactions"].prob * np.tile(scale, 1))
    np.testing.assert_array_equal(sized["interactions"].p_value, legacy["interactions"].p_value)
    assert sized["provenance"]["population_size"] is True


def test_minimum_cells_filters_at_boundary_after_inference_and_keeps_pvalues():
    a = registered_adata(np.ones((4, 10)), groups=("small", "small", "large", "large"))
    kwargs = dict(source="X", groupby="group", species="human", resource=resource(), n_boot=2, random_seed=4)
    baseline = cc.infer_cellchat_communication(a, **kwargs)
    filtered = cc.infer_cellchat_communication(a, **kwargs, min_cells_per_group=2)
    assert (filtered["interactions"].prob == 0).all()
    np.testing.assert_array_equal(filtered["interactions"].p_value, baseline["interactions"].p_value)
    assert len(filtered["interactions"]) == len(baseline["interactions"])
    assert filtered["provenance"]["min_cells_per_group"] == 2


@pytest.mark.parametrize("bad", [True, 1.0, 0, -1, "2"])
def test_new_options_are_strictly_validated(bad):
    a = registered_adata(np.ones((4, 10)))
    kwargs = dict(source="X", groupby="group", species="human", resource=resource(), n_boot=1)
    with pytest.raises((ValueError, TypeError)):
        cc.infer_cellchat_communication(a, **kwargs, min_cells_per_group=bad)


def test_permutation_seed_and_group_size_are_explicit_and_reproducible():
    x = np.tile(np.arange(1, 11, dtype=float), (7, 1))
    a = registered_adata(x, groups=("small", "large", "large", "large", "small", "small", "large"))
    r1 = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=resource(), n_boot=7, random_seed=13)
    r2 = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=resource(), n_boot=7, random_seed=13)
    r3 = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=resource(), n_boot=7, random_seed=14)
    pd.testing.assert_frame_equal(r1["interactions"], r2["interactions"])
    assert r1["group_sizes"].n_cells.tolist() == [3, 4]
    assert r3["provenance"]["seed"] == 14
    # Constant expression has tied bootstrap scores under every seed.
    np.testing.assert_array_equal(r1["interactions"].p_value, np.zeros(4))


def test_pathway_equality_is_included_but_network_strictly_excludes_equality():
    rows = [dict(interaction_id="x", ligand="L", receptor="R", pathway_name="P")]
    a = registered_adata(np.ones((4, 10)))
    result = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human",
                                              resource=resource(rows), n_boot=1, threshold=0.0)
    # Native CellChat pathway aggregation uses p <= thresh, whereas network
    # significance is p < thresh. This assertion intentionally exposes drift.
    p = result["interactions"].p_value
    assert (p == 0).all()
    assert result["pathways"].prob.sum() > 0
    assert result["network"].weight.sum() == 0


def test_summary_helpers_return_protected_copies():
    a = registered_adata(np.ones((4, 10)))
    result = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human", resource=resource(), n_boot=1)
    pathways = cc.summarize_cellchat_pathways(result)
    network = cc.summarize_cellchat_network(result)
    pathways.iloc[:, -1] = 999
    network.iloc[:, -1] = 999
    assert not (result["pathways"].iloc[:, -1] == 999).any()
    assert not (result["network"].iloc[:, -1] == 999).any()


@pytest.mark.parametrize("allocation", ["permutations", "lr_tensors"])
def test_memory_plan_counts_each_dimension_before_densifying(monkeypatch, allocation):
    # Byte budgets isolate the omitted dimensions without allocating large data.
    # 8 cells x 2 genes: 128 bytes expression, 32 bytes averages, 96 bytes
    # legacy scratch estimate. 8 permutations alone require 512 more bytes.
    nlr, nboot, budget_bytes = (1, 8, 600) if allocation == "permutations" else (20, 1, 1000)
    a = registered_adata(np.ones((8, 2)), groups=["a"] * 4 + ["b"] * 4,
                         var_names=["L", "R"], sparse_x=True)
    r = resource([dict(interaction_id=f"lr{i}", ligand="L", receptor="R", pathway_name="P") for i in range(nlr)])
    def forbidden(*args, **kwargs):
        pytest.fail("memory guard must run before sparse toarray")
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    with pytest.raises(MemoryError):
        cc.infer_cellchat_communication(a, source="X", groupby="group", species="human",
                                        resource=r, n_boot=nboot, max_memory_bytes=budget_bytes)


def test_valid_fractional_memory_budget_is_not_truncated_to_zero():
    a = registered_adata(np.ones((4, 10)))
    result = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human",
                                             resource=resource(), n_boot=2, max_memory_bytes=52429)
    assert len(result["interactions"]) == 4


def test_global_max_includes_nonresource_gene_and_full_manual_score():
    # The unused gene sets the global scale to 20, not the signaling max of 8.
    x = np.array([[2, 8, 2, 8, 2, 8, 4, 2, 6, 2, 20],
                  [8, 2, 8, 2, 8, 2, 2, 4, 2, 6, 10]], dtype=float)
    a = registered_adata(x, groups=["a", "b"], var_names=GENES + ["unused"])
    got = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human",
                                          resource=resource(), n_boot=2, kh=0.5, hill_n=2,
                                          population_size=False)
    avg = x[:, :10] / 20
    row = cc.validate_resource(resource()).iloc[0]
    want = expected_score(avg, row, {g: i for i, g in enumerate(GENES)}, 0.5, 2)
    np.testing.assert_allclose(got["interactions"].prob.to_numpy().reshape(2, 2), want)


def test_direct_score_must_not_mutate_average_receptor_view():
    row = cc.validate_resource(resource([dict(interaction_id="lr", ligand="L", receptor="R",
         co_A_receptor="A", co_I_receptor="I", pathway_name="P")])).iloc[0]
    avg = np.arange(1, 21, dtype=float).reshape(2, 10) / 20
    before = avg.copy()
    cc._score(avg, row, {g: i for i, g in enumerate(GENES)}, 0.5, 1)
    np.testing.assert_array_equal(avg, before)


def test_permutations_preserve_group_sizes_and_match_independent_pvalues(monkeypatch):
    x = np.array([[1, 9], [2, 3], [8, 1], [6, 7], [3, 4]], dtype=float)
    labels = np.array(["b", "a", "a", "a", "b"])
    a = registered_adata(x, groups=labels, var_names=["L", "R"])
    r = resource([dict(interaction_id="lr", ligand="L", receptor="R", pathway_name="P")])
    seen = []
    original = cc._group_average
    def capture(values, shuffled, groups, method):
        seen.append(np.asarray(shuffled).copy())
        return original(values, shuffled, groups, method)
    monkeypatch.setattr(cc, "_group_average", capture)
    got = cc.infer_cellchat_communication(a, source="X", groupby="group", species="human",
                                          resource=r, n_boot=7, random_seed=13, aggregator="mean",
                                          population_size=False)
    rng = np.random.default_rng(13)
    expected_labels = [labels[rng.permutation(5)] for _ in range(7)]
    for observed, expected in zip(seen[1:], expected_labels, strict=True):
        np.testing.assert_array_equal(observed, expected)
        assert sorted(observed) == sorted(labels)
    def score_for(lab):
        means = np.array([np.mean(x[lab == group], axis=0) for group in ["b", "a"]]) / 9
        lr = np.outer(means[:, 0], means[:, 1])
        return lr / (0.5 + lr)
    observed = score_for(labels)
    pvalue = sum((score_for(lab) > observed).astype(int) for lab in expected_labels) / 7
    np.testing.assert_allclose(got["interactions"].prob.to_numpy().reshape(2, 2), observed)
    np.testing.assert_allclose(got["interactions"].p_value.to_numpy().reshape(2, 2), pvalue)


@pytest.mark.parametrize("allocation", ["permutations", "lr_tensors"])
def test_whole_mb_memory_guard_cannot_be_satisfied_by_rounding(monkeypatch, allocation):
    # Whole-MB budgets independently expose missing dimensions: unlike the
    # byte-budget test these cannot pass merely because int(budget) becomes 0.
    if allocation == "permutations":
        nc, ng, nlr, nboot = 9000, 2, 1, 16
    else:
        nc, ng, nlr, nboot = 10, 10, 800, 2
    labels = [f"g{i % ng}" for i in range(nc)]
    a = registered_adata(np.ones((nc, 2)), groups=labels, var_names=["L", "R"], sparse_x=True)
    r = resource([dict(interaction_id=f"lr{i}", ligand="L", receptor="R", pathway_name="P") for i in range(nlr)])
    def forbidden(*args, **kwargs):
        pytest.fail("budget omits permutations or the full LR probability/p-value tensors")
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    with pytest.raises(MemoryError):
        cc.infer_cellchat_communication(a, source="X", groupby="group", species="human",
                                        resource=r, n_boot=nboot, max_memory_bytes=1024 ** 2)


def test_protected_metadata_rng_and_layer_are_not_mutated():
    a = registered_adata(np.arange(40, dtype=float).reshape(4, 10) + 1)
    a.layers["norm"] = a.X.copy()
    a.uns["sctidy"]["sources"]["layer:norm"] = {"kind": "normalized"}
    a.uns["sctidy"]["defaults"] = {"source": "X", "idents": "group"}
    a.uns["protected"] = {"nested": [1, 2, 3]}
    a.obsm["X_umap"] = np.arange(8).reshape(4, 2)
    before = a.copy()
    rng_before = np.random.get_state()
    cc.infer_cellchat_communication(a, source="layer:norm", groupby="group", species="human",
                                    resource=resource(), n_boot=2, random_seed=1)
    rng_after = np.random.get_state()
    assert rng_before[0] == rng_after[0] and rng_before[2:] == rng_after[2:]
    np.testing.assert_array_equal(rng_before[1], rng_after[1])
    np.testing.assert_array_equal(a.X, before.X)
    np.testing.assert_array_equal(a.layers["norm"], before.layers["norm"])
    np.testing.assert_array_equal(a.obsm["X_umap"], before.obsm["X_umap"])
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    assert a.uns == before.uns
