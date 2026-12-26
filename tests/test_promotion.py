from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from mlops import train as train_module
from mlops.config import Config


class FakeClient:
    tracking_uri = "file:/tmp/mlruns-test"

    def __init__(self):
        self.tags = []

    def set_model_version_tag(self, name, version, key, value):
        self.tags.append((name, version, key, value))


def _setup(monkeypatch, metrics):
    client = FakeClient()
    aliases = []
    monkeypatch.setattr(train_module, "MlflowClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(
        train_module, "_version_for_alias", lambda *args: SimpleNamespace(version="7")
    )
    monkeypatch.setattr(train_module, "evaluate_model_uri", lambda *args, **kwargs: metrics)
    monkeypatch.setattr(train_module, "_registry_write_lock", lambda uri: nullcontext())
    monkeypatch.setattr(train_module, "_set_model_alias", lambda *args: aliases.append(args))
    return client, aliases


def test_promotion_passes_gates_and_sets_champion(monkeypatch):
    client, aliases = _setup(
        monkeypatch, {"roc_auc": 0.9, "f1": 0.8, "pr_auc": 0.85, "brier_score": 0.1, "ece": 0.05}
    )
    result = train_module.promote_model(Config(), "unused.csv")
    assert result["alias"] == "champion"
    assert aliases and aliases[0][2] == "champion"
    assert any(tag[2] == "promotion_metrics" for tag in client.tags)


@pytest.mark.parametrize("metrics", [{"roc_auc": 0.2, "f1": 0.9}, {"roc_auc": None, "f1": 0.9}])
def test_promotion_rejects_failed_or_undefined_auc(monkeypatch, metrics):
    _client, aliases = _setup(monkeypatch, metrics)
    with pytest.raises(ValueError, match="Promotion rejected"):
        train_module.promote_model(Config(), "unused.csv")
    assert aliases == []
