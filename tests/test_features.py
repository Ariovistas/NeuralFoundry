import numpy as np
import pytest

from neuralfoundry.errors import InputInvalid
from neuralfoundry.features import apply_transform, fit_transform_state

SCHEMA = {"fields": [{"name": "x", "dtype": "numeric", "role": "feature"},
                     {"name": "c", "dtype": "categorical", "role": "feature"}]}
RAW = {"x": ["1", "", "3", "100"], "c": ["a", "b", "a", "zzz"]}
TRAIN = np.array([0, 1, 2])


def test_golden_fit_on_train_rows():
    st = fit_transform_state(RAW, SCHEMA, ["x", "c"], TRAIN)
    num, cat = st["steps"]
    assert num["median"] == 2.0                      # median of 1 and 3, missing excluded
    assert num["mean"] == pytest.approx(2.0)         # filled [1, 2, 3]
    assert num["std"] == pytest.approx(np.std([1, 2, 3]))
    assert num["missing_indicator"] is True
    assert cat["levels"] == ["a", "b"]               # sorted training levels; 'zzz' is test-only
    assert [f["name"] for f in st["feature_map"]] == ["x", "x__is_missing", "c=a", "c=b", "c=__unknown__"]


def test_unknown_category_goes_to_explicit_bucket():
    st = fit_transform_state(RAW, SCHEMA, ["x", "c"], TRAIN)
    X, diag = apply_transform(st, RAW, np.array([3]))
    assert X[0].tolist()[2:] == [0.0, 0.0, 1.0]
    assert diag["unknown_categories"] == {"c": 1}


def test_holdout_values_do_not_change_fit_statistics():
    a = fit_transform_state(RAW, SCHEMA, ["x", "c"], TRAIN)
    perturbed = {"x": ["1", "", "3", "-99999"], "c": ["a", "b", "a", "new"]}
    b = fit_transform_state(perturbed, SCHEMA, ["x", "c"], TRAIN)
    assert a["state_hash"] == b["state_hash"]


def test_missing_column_is_a_contract_error():
    st = fit_transform_state(RAW, SCHEMA, ["x", "c"], TRAIN)
    with pytest.raises(InputInvalid, match="missing required columns"):
        apply_transform(st, {"x": ["1"]})


def test_columns_are_matched_by_name_not_order():
    st = fit_transform_state(RAW, SCHEMA, ["x", "c"], TRAIN)
    reordered = {"c": RAW["c"], "x": RAW["x"]}
    assert np.array_equal(apply_transform(st, RAW)[0], apply_transform(st, reordered)[0])
