from pathlib import Path

import yaml

from mlops.cli import main


def test_cli_data_and_drift_round_trip(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"data": {"n_samples": 100}, "seed": 7}), encoding="utf-8")
    assert main(["data", "--config", str(config), "--output-dir", str(tmp_path)]) == 0
    train = tmp_path / "data" / "train.csv"
    test = tmp_path / "data" / "test.csv"
    assert train.exists() and test.exists()
    report = tmp_path / "drift.json"
    assert (
        main(["drift", "--reference", str(train), "--current", str(test), "--output", str(report)])
        == 0
    )
    assert report.exists()


def test_cli_promotion_requires_explicit_alias_direction():
    assert main(["promote", "--data", "unused.csv"]) == 2
    assert main(["promote", "--data", "unused.csv", "--alias", "champion"]) == 2
    assert (
        main(
            [
                "promote",
                "--data",
                "unused.csv",
                "--source-alias",
                "candidate",
            ]
        )
        == 2
    )
