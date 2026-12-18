"""Installed Monocle3 R oracle for the native SimplePPT numerical core."""
from __future__ import annotations

from tests import _oracle
from tests import _paths
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.monocle3_trajectory import fit_monocle3_simpleppt

R = _paths.RSCRIPT


def _as_read_table(a):
    # read.table(header = FALSE) + as.matrix() gave a double matrix with colnames V1..Vn.
    return pd.DataFrame(a, columns=[f"V{i + 1}" for i in range(a.shape[1])])


def _r_oracle(tmp_path, x, c, *, maxiter, eps, gamma, sigma):
    if not Path(R).is_file():
        pytest.skip("the installed R oracle is unavailable")
    res = _oracle.run_r(
        """
args <- commandArgs(trailingOnly=TRUE)
X <- as.matrix(sctidy_in("X"))
C0 <- as.matrix(sctidy_in("C0"))
f <- get("calc_principal_graph", asNamespace("monocle3"))
sctidy_out("source", deparse(f))
sctidy_out("version", as.character(packageVersion("monocle3")))
z <- f(X, C0, maxiter=as.integer(args[1]), eps=as.numeric(args[2]),
       L1.gamma=as.numeric(args[3]), L1.sigma=as.numeric(args[4]), verbose=FALSE)
sctidy_out("C", z$C)
sctidy_out("W", z$W * 1)
sctidy_out("P", z$P)
sctidy_out("objs", z$objs)
sctidy_out("session", c(paste0("monocle3=", as.character(packageVersion("monocle3"))),
             paste(capture.output(sessionInfo()), collapse="\n")))
""",
        inputs={"X": _as_read_table(x), "C0": _as_read_table(c)},
        args=(maxiter, eps, gamma, sigma), packages={"monocle3": "1.4.27"},
        timeout=120, workdir=tmp_path,
    )
    out = res.outputs
    # writeLines() artefact of the deparsed R source, byte for byte.
    source_file = tmp_path / "r-source.R"
    source_file.write_bytes(("\n".join(out["source"]) + "\n").encode("utf-8"))
    return {
        "C": np.asarray(out["C"]), "W": np.asarray(out["W"]),
        "P": np.asarray(out["P"]), "objs": np.asarray(out["objs"]),
        "session": "\n".join(out["session"]) + "\n",
        "source": source_file.read_text(encoding="utf-8"),
        "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
        "monocle3_package_version": str(out["version"][0]).strip(),
    }


@pytest.mark.parametrize(
    "x,c",
    [
        (np.array([[0., 0.], [1., .2], [2., -.1], [3., 0.]]),
         np.array([[0., .1], [3., .1]])),
        (np.array([[0., 0.], [.8, .05], [1.6, 0.], [1., 1.], [1., 2.]]),
         np.array([[0., 0.], [1., 0.], [1., 2.]])),
    ],
)
def test_simpleppt_matches_installed_monocle3_iterations(tmp_path, x, c):
    """Compare evaluated R iterations; R's returned C is post-update and offset by one."""
    gamma, sigma, eps, n = .7, .8, 1e-14, 3
    r = _r_oracle(tmp_path, x.T, c.T, maxiter=n, eps=eps, gamma=gamma, sigma=sigma)
    py_eval = fit_monocle3_simpleppt(x, c, max_iter=n, tol=eps,
                                     gamma=gamma, sigma=sigma)
    _oracle.compare("objective", r["objs"], py_eval["objective"], rtol=1e-7, atol=1e-8)
    _oracle.compare("membership", r["P"], py_eval["membership"], rtol=1e-7, atol=1e-8)
    _oracle.compare("adjacency", r["W"], py_eval["adjacency"], rtol=1e-7, atol=1e-8)
    # calc_principal_graph returns C after the final update, unlike the aligned
    # Python result. Evaluate one additional Python step for that same C.
    py_next = fit_monocle3_simpleppt(x, c, max_iter=n + 1, tol=eps,
                                     gamma=gamma, sigma=sigma)
    _oracle.compare("centers", r["C"], py_next["centers"].T, rtol=1e-7, atol=1e-8)


def test_simpleppt_convergence_and_max_iter_boundary(tmp_path):
    x = np.array([[0., 0.], [.5, .01], [1., 0.], [1., 1.], [1., 2.]])
    c = np.array([[0., 0.], [1., 0.], [1., 2.]])
    gamma, sigma, eps = .5, .3, 1e-5
    for name, maxiter, expect_converged in (
        ("maxiter", 2, False), ("converged", 100, True),
    ):
        run_dir = tmp_path / name
        run_dir.mkdir()
        r = _r_oracle(run_dir, x.T, c.T, maxiter=maxiter, eps=eps,
                      gamma=gamma, sigma=sigma)
        py = fit_monocle3_simpleppt(x, c, max_iter=maxiter, tol=eps,
                                    gamma=gamma, sigma=sigma)
        objectives = np.atleast_1d(r["objs"])
        assert len(objectives) == py["diagnostics"]["iterations"]
        assert py["diagnostics"]["converged"] == expect_converged
        assert py["diagnostics"]["stop_reason"] == (
            "tolerance" if expect_converged else "max_iter"
        )
        relative_diff = np.abs(np.diff(objectives)) / np.abs(objectives[:-1])
        # R stops strictly below eps, before updating C on that iteration.
        assert np.all(relative_diff[:-1] >= eps)
        if expect_converged:
            assert 1 < len(objectives) < maxiter
            assert relative_diff[-1] < eps
            aligned_centers = py["centers"]
        else:
            assert len(objectives) == maxiter
            assert relative_diff[-1] >= eps
            # Exhaustion returns post-update C, one Python evaluation ahead.
            aligned_centers = fit_monocle3_simpleppt(
                x, c, max_iter=maxiter + 1, tol=eps,
                gamma=gamma, sigma=sigma,
            )["centers"]
        _oracle.compare(f"{name}:objective", objectives, py["objective"], rtol=1e-7, atol=1e-8)
        _oracle.compare(f"{name}:membership", r["P"], py["membership"], rtol=1e-7, atol=1e-8)
        _oracle.compare(f"{name}:adjacency", r["W"], py["adjacency"], rtol=1e-7, atol=1e-8)
        _oracle.compare(f"{name}:centers", r["C"], aligned_centers.T, rtol=1e-7, atol=1e-8)
        assert np.all(np.diff(py["objective"]) <= 1e-8)


def test_oracle_provenance_is_pinned_in_artifact(tmp_path):
    """Pin the deparsed function for monocle3 package 1.4.27, not R itself."""
    x = np.array([[0., 0.], [1., .2], [2., -.1], [3., 0.]])
    c = np.array([[0., .1], [3., .1]])
    r = _r_oracle(tmp_path, x.T, c.T, maxiter=2, eps=1e-14,
                  gamma=.7, sigma=.8)
    assert r["monocle3_package_version"] == "1.4.27"
    assert "monocle3=1.4.27" in r["session"]
    assert "R version" in r["session"]
    assert "generate_centers(X, W, P, L1.gamma)" in r["source"]
    source = (tmp_path / "r-source.R").read_bytes()
    assert r["source_sha256"] == hashlib.sha256(source).hexdigest()
    # Other package/source versions require explicit review of the oracle contract.
    assert r["source_sha256"] == (
        "ca665a16ee64886194e67c7d0960b7d9cd606950f945fd9ee492cf97c97d76cd"
    )


def test_loop_closure_link_matrix_matches_compute_partitions(tmp_path):
    """connect_tips link matrix: Holm over represented levels, as R compute_partitions."""
    if not Path(R).is_file():
        pytest.skip("the installed R oracle is unavailable")
    import igraph as ig
    from sctidy.trajectory._monocle3_core import _partition_q_matrix, search_nn_matrix
    rng = np.random.default_rng(3)
    t = rng.uniform(.1, 2 * np.pi - .1, 400)
    points = np.c_[np.cos(t), np.sin(t)] + rng.normal(0, .08, (400, 2))
    # Principal node IDs 1..13 with node 7 unrepresented (dropped, as in R factor levels).
    membership = np.digitize(t, np.linspace(.1, 2 * np.pi - .1, 13)[1:-1]) + 1
    membership[membership >= 7] += 1
    idx = search_nn_matrix(points, points, k=26, nn_control={"method": "nn2", "metric": "euclidean"})["nn.idx"] - 1
    edges = [(i, int(j)) for i in range(len(idx)) for j in idx[i, 1:]]
    q, levels = _partition_q_matrix(ig.Graph(n=len(points), edges=edges), membership - 1)
    np.testing.assert_array_equal(levels + 1, np.unique(membership))
    assert 7 not in levels + 1
    res = _oracle.run_r(
        """
e <- as.matrix(sctidy_in("edges")); m <- as.integer(sctidy_in("membership"))
g <- igraph::graph_from_edgelist(e, directed = FALSE)
cp <- get("compute_partitions", asNamespace("monocle3"))
sctidy_out("q", cp(g, igraph::make_clusters(g, membership = m), qval_thresh = 0.05)$cluster_mat)
""",
        inputs={"edges": np.asarray(edges, dtype=np.int64) + 1, "membership": membership.astype(np.int64)},
        packages={"monocle3": "1.4.27"}, timeout=120, workdir=tmp_path,
    ).outputs
    want = _oracle.to_float(res["q"])
    assert want.shape == q.shape
    np.testing.assert_allclose(q, want, rtol=1e-10, atol=1e-300)
