"""Tests for YOLO fine-tuning dataset generator."""

from pathlib import Path

import yaml

from scripts.train import create_sample_yolo_dataset


def test_create_sample_yolo_dataset(tmp_path: Path):
    data_yaml = create_sample_yolo_dataset(tmp_path / "ds", num_train=4, num_val=2)
    assert data_yaml.exists()

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["names"] == {0: "person", 1: "car", 2: "truck"}

    train_imgs = list((tmp_path / "ds" / "images" / "train").glob("*.jpg"))
    train_lbls = list((tmp_path / "ds" / "labels" / "train").glob("*.txt"))
    val_imgs = list((tmp_path / "ds" / "images" / "val").glob("*.jpg"))
    assert len(train_imgs) == 4
    assert len(train_lbls) == 4
    assert len(val_imgs) == 2

    # Verify normalized YOLO coordinates are strictly in (0, 1]
    first_lbl = train_lbls[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(first_lbl) >= 2
    parts = first_lbl[0].split()
    assert len(parts) == 5
    for val in map(float, parts[1:]):
        assert 0.0 < val <= 1.0
