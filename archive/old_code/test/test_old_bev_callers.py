"""Moved from test_evaluate_learned_bev.py on 2026-12-01; needs evaluate_icp_bev / evaluate_ecc_bev back in the package."""
import importlib

import pytest

from orbbec_bev_odometry.evaluate_learned_bev import _trajectory_metrics


@pytest.mark.parametrize("name", ["evaluate_icp_bev", "evaluate_ecc_bev"])
def test_existing_callers_share_helper_and_can_serialize_summary(name):
    module = importlib.import_module("orbbec_bev_odometry." + name)
    assert module._trajectory_metrics is _trajectory_metrics
    summary = {"trajectory": module._trajectory_metrics([
        _row(0, 1), _row(3, 4),
    ])}
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
