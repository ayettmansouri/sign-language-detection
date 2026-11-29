"""Validation du jeu de donnees : fuite (data leakage), labels, desequilibre."""

from src.data.dataset import resolved_data_yaml, validate_dataset
from src.utils.synthetic import make_yolo_dataset


def test_clean_dataset_is_ok(tmp_path):
    report = validate_dataset(make_yolo_dataset(tmp_path))
    assert report["ok"], report["errors"]
    assert report["leakage"]["duplicates_across_splits"] == 0
    assert report["splits"]["train"]["images"] == 8


def test_leakage_is_detected(tmp_path):
    report = validate_dataset(make_yolo_dataset(tmp_path, leak=True))
    assert report["leakage"]["duplicates_across_splits"] == 1
    assert any("FUITE" in w for w in report["warnings"])


def test_invalid_label_is_an_error(tmp_path):
    yaml_path = make_yolo_dataset(tmp_path)
    (tmp_path / "train" / "labels" / "train_000.txt").write_text("99 0.5 0.5 0.2 0.2\n")
    report = validate_dataset(yaml_path)
    assert not report["ok"]


def test_resolved_yaml_uses_absolute_paths(tmp_path):
    import yaml

    resolved = resolved_data_yaml(make_yolo_dataset(tmp_path / "d"), tmp_path / "out")
    cfg = yaml.safe_load(resolved.read_text())
    assert cfg["train"].startswith("/") or ":" in cfg["train"]
    assert cfg["nc"] == 3
