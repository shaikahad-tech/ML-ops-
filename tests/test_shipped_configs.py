from pathlib import Path

import pytest

from mlops.config import Config

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name", ["default.yaml", "ci.yaml"])
def test_shipped_configs_are_valid_and_have_threshold(name):
    cfg = Config.from_yaml(ROOT / "configs" / name)
    assert cfg.model.decision_threshold == 0.5
    assert cfg.data.random_state == cfg.seed
    assert cfg.model.random_state == cfg.seed
