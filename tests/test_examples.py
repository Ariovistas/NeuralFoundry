"""The files in examples/ are documentation: keep them valid."""
import json
from pathlib import Path

import pytest

from neuralfoundry import search
from neuralfoundry.compiler import normalize_spec
from neuralfoundry.forecast import parse_series
from neuralfoundry.graph import analyze

EX = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("name,shape", [("mlp_graph.json", (15,)), ("residual_graph.json", (15,)),
                                        ("cnn_graph.json", (3, 32, 32))])
def test_example_graphs_compile(name, shape):
    rep = analyze(json.loads((EX / name).read_text()), list(shape))
    assert rep["params"] > 0


@pytest.mark.parametrize("name", ["logistic_spec.json", "mlp_spec.json", "forest_spec.json", "leaky_spec.json"])
def test_example_specs_normalize(name):
    s = normalize_spec(json.loads((EX / name).read_text()))
    assert s["model"]["kind"] in ("logistic", "graph", "forest")


@pytest.mark.parametrize("name,family", [("search_space_mlp.json", "mlp"), ("search_space_forest.json", "forest")])
def test_example_search_spaces(name, family):
    assert search.validate_space(family, json.loads((EX / name).read_text()))


def test_example_series_parses():
    _, values, cadence = parse_series((EX / "daily_series.csv").read_text())
    assert len(values) == 365 and cadence == 86400
