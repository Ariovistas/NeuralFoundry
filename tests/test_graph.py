import pytest

from neuralfoundry.errors import GraphCompileError
from neuralfoundry.graph import analyze, build_module, conv_out, mlp_graph


def g(nodes, output, head="binary"):
    return {"nodes": nodes, "output": output, "head": head}


def test_plan_conv_example_448_params():
    # plan S04: 32x32 RGB, k=3, p=1, s=1, Cout=16 -> 16x32x32 and 448 params with bias
    graph = g([{"id": "x", "op": "Input"},
               {"id": "conv", "op": "Conv2d", "in": ["x"], "out_channels": 16, "kernel_size": 3, "padding": 1},
               {"id": "flat", "op": "Flatten", "in": ["conv"]},
               {"id": "out", "op": "Linear", "in": ["flat"], "out_features": 1}], "out")
    rep = analyze(graph, [3, 32, 32])
    conv = next(layer for layer in rep["layers"] if layer["id"] == "conv")
    assert conv["shape"] == ["N", 16, 32, 32] and conv["params"] == 448
    assert conv_out(32, 3, 2, 1) == 16


def test_mlp_estimate_matches_runtime_and_dry_run():
    graph = mlp_graph([8, 4])
    module, rep = build_module(graph, [5], seed=0)
    assert rep["params"] == (5 * 8 + 8) + (8 * 4 + 4) + (4 + 1)
    assert sum(p.numel() for p in module.parameters()) == rep["params"]
    assert "match" in rep["dry_run"]


def test_residual_and_concat_shapes():
    ok = g([{"id": "x", "op": "Input"},
            {"id": "a", "op": "Linear", "in": ["x"], "out_features": 6},
            {"id": "b", "op": "Linear", "in": ["x"], "out_features": 6},
            {"id": "s", "op": "Add", "in": ["a", "b"]},
            {"id": "c", "op": "Concat", "in": ["s", "x"]},
            {"id": "o", "op": "Linear", "in": ["c"], "out_features": 1}], "o")
    rep = analyze(ok, [4])
    assert [layer["shape"] for layer in rep["layers"] if layer["id"] == "c"] == [["N", 10]]
    build_module(ok, [4], seed=1)


@pytest.mark.parametrize("graph, message", [
    (g([{"id": "x", "op": "Input"}, {"id": "a", "op": "Linear", "in": ["x"], "out_features": 3},
        {"id": "b", "op": "Linear", "in": ["x"], "out_features": 4}, {"id": "s", "op": "Add", "in": ["a", "b"]},
        {"id": "o", "op": "Linear", "in": ["s"], "out_features": 1}], "o"), "equal shapes"),
    (g([{"id": "x", "op": "Input"}, {"id": "a", "op": "Linear", "in": ["b"], "out_features": 3},
        {"id": "b", "op": "Linear", "in": ["a"], "out_features": 3}], "b"), "cycle"),
    (g([{"id": "x", "op": "Input"}, {"id": "e", "op": "Lambda", "in": ["x"], "code": "__import__('os')"}], "e"),
     "unsupported op"),
    (g([{"id": "x", "op": "Input"}, {"id": "o", "op": "Linear", "in": ["x"], "out_features": 3}], "o"), "head"),
    (g([{"id": "x", "op": "Input"}, {"id": "h", "op": "Linear", "in": ["x"], "out_features": 2000},
        {"id": "o", "op": "Linear", "in": ["h"], "out_features": 1}], "o"), "parameter budget"),
    (g([{"id": "x", "op": "Input"}, {"id": "o", "op": "Linear", "in": ["missing"], "out_features": 1}], "o"),
     "unknown node"),
    (g([{"id": "x", "op": "Input"}, {"id": "o", "op": "Linear", "in": ["x"], "out_features": 1}], "o", "softmax"),
     "head"),
])
def test_bad_graphs_are_compile_errors(graph, message):
    with pytest.raises(GraphCompileError, match=message):
        analyze(graph, [600])


def test_node_limit():
    nodes = [{"id": "x", "op": "Input"}] + [{"id": f"r{i}", "op": "ReLU", "in": ["x" if i == 0 else f"r{i-1}"]}
                                            for i in range(40)]
    with pytest.raises(GraphCompileError, match="limit"):
        analyze(g(nodes, "r39"), [1])
