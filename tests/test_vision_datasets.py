from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from outils.vision.datasets import (
    audit_yolo_dataset,
    export_yolo_crops,
    filter_yolo_dataset_classes,
    prepare_classification_splits,
    prepare_ozfish_classification,
    validate_yolo_dataset,
)


class DatasetUtilityTests(unittest.TestCase):
    def test_validate_yolo_dataset_respects_yaml_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "images/train").mkdir(parents=True)
            (root / "images/val").mkdir(parents=True)
            config = {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "nc": 2,
                "names": ["plastic", "metal"],
            }
            yaml_path = root / "data.yaml"
            yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            result = validate_yolo_dataset(yaml_path)
            self.assertEqual(result["nc"], 2)
            self.assertEqual(result["names"][0], "plastic")

    def test_export_yolo_crops_keeps_original_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val", "test"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
                Image.new("RGB", (100, 80), (120, 80, 40)).save(
                    root / split / "images" / "sample.jpg"
                )
                (root / split / "labels" / "sample.txt").write_text(
                    "0 0.5 0.5 0.6 0.6\n1 0.25 0.25 0.2 0.2\n",
                    encoding="utf-8",
                )
            config = {
                "path": ".",
                "train": "train/images",
                "val": "val/images",
                "test": "test/images",
                "nc": 2,
                "names": ["fish", "crab"],
            }
            yaml_path = root / "data.yaml"
            yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            output = root / "crops"
            counts = export_yolo_crops(
                yaml_path, output, include_classes=["fish"]
            )
            self.assertEqual(counts["train"], 1)
            self.assertEqual(counts["val"], 1)
            self.assertEqual(counts["test"], 1)
            self.assertTrue((output / "train/fish").is_dir())
            self.assertFalse((output / "train/crab").exists())

    def test_classification_split_copies_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            for class_name in ("plastic", "metal"):
                class_dir = source / class_name
                class_dir.mkdir(parents=True)
                for index in range(20):
                    Image.new("RGB", (24, 24), (index, 50, 90)).save(
                        class_dir / f"{index}.jpg"
                    )
            counts = prepare_classification_splits(
                source, root / "splits", val_size=0.2, test_size=0.2
            )
            self.assertEqual(sum(counts.values()), 40)
            self.assertEqual(len(list((root / "splits/train").rglob("*.jpg"))), counts["train"])
            self.assertEqual(len(list(source.rglob("*.jpg"))), 40)


    def test_filter_yolo_classes_reindexes_and_writes_yaml(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
                Image.new("RGB", (100, 80), (80, 100, 120)).save(
                    root / split / "images" / "scene.jpg"
                )
                (root / split / "labels" / "scene.txt").write_text(
                    "0 0.5 0.5 0.5 0.5\n1 0.3 0.3 0.2 0.2\n",
                    encoding="utf-8",
                )
            yaml_path = root / "data.yaml"
            yaml_path.write_text(yaml.safe_dump({
                "path": ".",
                "train": "train/images",
                "val": "val/images",
                "nc": 2,
                "names": ["fish", "crab"],
            }), encoding="utf-8")
            filtered_yaml = filter_yolo_dataset_classes(
                yaml_path, root / "filtered", ["crab"]
            )
            filtered = validate_yolo_dataset(filtered_yaml)
            self.assertEqual(filtered["names"], {0: "crab"})
            label_files = list((root / "filtered/train/labels").glob("*.txt"))
            self.assertEqual(len(label_files), 1)
            self.assertTrue(label_files[0].read_text(encoding="utf-8").startswith("0 "))


    def test_audit_yolo_counts_classes_and_invalid_boxes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "val"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
                Image.new("RGB", (100, 80), (80, 100, 120)).save(
                    root / split / "images" / "scene.jpg"
                )
                (root / split / "labels" / "scene.txt").write_text(
                    "0 0.5 0.5 0.5 0.5\n"
                    "1 1.5 0.5 0.5 0.5\n"
                    "bad row\n",
                    encoding="utf-8",
                )
            yaml_path = root / "data.yaml"
            yaml_path.write_text(yaml.safe_dump({
                "path": ".",
                "train": "train/images",
                "val": "val/images",
                "nc": 2,
                "names": ["fish", "crab"],
            }), encoding="utf-8")
            report = audit_yolo_dataset(yaml_path, root / "audit.json")
            self.assertEqual(report["totals"]["images"], 2)
            self.assertEqual(report["totals"]["objects"], 2)
            self.assertEqual(report["totals"]["invalid_boxes"], 2)
            self.assertEqual(report["totals"]["invalid_rows"], 2)
            self.assertTrue((root / "audit.json").is_file())


    def test_ozfish_split_keeps_video_groups_disjoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "ozfish_images"
            images.mkdir()
            metadata = root / "ozfish_metadata.csv"
            with metadata.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=["uid", "file_name", "family", "genus", "species"]
                )
                writer.writeheader()
                uid = 0
                for label in ("Acanthuridae", "Lutjanidae", "Scaridae"):
                    for group_index in range(20):
                        filename = f"{label}_{group_index:02d}.avi.100.png"
                        Image.new("RGB", (32, 32), (group_index, 40, 90)).save(
                            images / filename
                        )
                        writer.writerow({
                            "uid": uid, "file_name": filename, "family": label,
                            "genus": f"genus_{label}", "species": f"species_{label}",
                        })
                        uid += 1
            output = root / "classification"
            report = prepare_ozfish_classification(
                images, metadata, output, label_level="family",
                min_groups_per_class=3, seed=7,
            )
            self.assertEqual(set(report["classes"]), {
                "Acanthuridae", "Lutjanidae", "Scaridae"
            })
            for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
                self.assertFalse(
                    set(report["video_groups"][first])
                    & set(report["video_groups"][second])
                )
            for split in ("train", "val", "test"):
                self.assertTrue(all(
                    report["class_counts"][split][label] > 0
                    for label in report["classes"]
                ))


if __name__ == "__main__":
    unittest.main()
