import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from viper_osr.config import load_config
from viper_osr.data import (
    COLUMNS, ClassSplit, InputTransform, PairedDataset, exposure_summary, paired_samples,
    verify_paired_images,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cohort = self.root / "cohort.csv"
        self.manifest = self.root / "manifest.parquet"
        self.split = self.root / "split.json"
        a, b, c, d = (f"n{i:08d}" for i in range(4))
        self.spec = {
            "known_train": [b, a], "known_validation": [a], "known_test": [b],
            "unknown_validation": [d], "unknown_test": [c], "unknown_difficulty": {c: "hard"},
        }
        self.split.write_text(json.dumps(self.spec), encoding="utf-8")
        self.classes = ClassSplit.from_json(self.split)
        self.rows = []
        self.assignments = []
        for i, (source, index, cls, phase) in enumerate([
            ("a", 0, a, "known_train"), ("a", 1, a, "known_train"),
            ("b", 0, b, "known_train"), ("c", 0, a, "known_validation"),
            ("d", 0, b, "known_test"), ("e", 0, c, "unknown_test"),
            ("f", 0, d, "unknown_validation"),
        ]):
            iid = f"{source}__box_{index:02d}"
            original = self.root / f"{source}.png"
            foreground = self.root / f"{iid}.png"
            Image.new("L", (20, 10), 100 + ord(source)).save(original)
            Image.new("RGB", (10, 10), (i + 1, 100, 20)).save(foreground)
            self.rows.append(dict(
                instance_id=iid, source_image_id=source,
                source_split="train" if source in {"a", "b"} else "validation",
                box_idx=index, wnid=cls, disposition="PASS", active_membership=True,
                bbox_image_path=original.name, final_image_path=foreground.name,
                source_image_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                final_image_sha256=hashlib.sha256(foreground.read_bytes()).hexdigest(),
            ))
            self.assignments.append({"instance_id": iid, "partition": phase})
        self.rewrite()

    def rewrite(self):
        with self.cohort.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("instance_id", "partition"))
            writer.writeheader()
            writer.writerows(self.assignments)
        if self.manifest.suffix == ".parquet":
            pq.write_table(pa.Table.from_pylist(self.rows), self.manifest)
        else:
            with self.manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(self.rows)

    def samples(self):
        return paired_samples(self.manifest, self.cohort, self.classes, self.root, self.root)

    def test_parquet_rgb_pairing_geometry_and_mapping(self):
        samples = self.samples()
        config = load_config("VIT-E01") | {"mean": [0, 0, 0], "std": [1, 1, 1], "resolution": 16}
        transform = InputTransform(config)
        original, fg = [
            PairedDataset(samples, ("known_train",), condition, transform)
            for condition in ("original", "foreground")
        ]
        self.assertEqual(len(original), len(fg))
        self.assertEqual(len(original), 3)
        self.assertEqual(original[0]["instance_id"], fg[0]["instance_id"])
        self.assertEqual(original[0]["label"], 1)
        self.assertEqual(original[2]["label"], 0)
        self.assertEqual(original[1]["box_idx"], 1)
        self.assertEqual(original[0]["source_image_id"], original[1]["source_image_id"])
        expected = original[0]["image"]
        self.assertEqual(tuple(expected.shape), (3, 16, 16))
        self.assertEqual(int(torch.count_nonzero(expected[:, :4])), 0)
        self.assertEqual(int(torch.count_nonzero(expected[:, 4:12])), 3 * 8 * 16)
        torch.testing.assert_close(expected[0], expected[1])
        torch.testing.assert_close(expected, original[0]["image"])
        torch.testing.assert_close(expected, original[1]["image"])
        self.assertFalse(torch.equal(fg[0]["image"], fg[1]["image"]))
        self.assertEqual(exposure_summary(samples)["multi_instance_sources"], 1)
        unknown = PairedDataset(samples, ("unknown_test",), "original", transform)[0]
        self.assertEqual((unknown["label"], unknown["difficulty"]), (-1, "hard"))

    def test_verify_images_checks_declared_byte_provenance(self):
        samples = self.samples()
        self.assertEqual(verify_paired_images(samples), 13)
        Image.new("L", (20, 10), 20).save(samples[0].original)
        with self.assertRaisesRegex(ValueError, "Image SHA-256 mismatch"):
            verify_paired_images(samples)

    def test_csv_projection_also_loads(self):
        self.manifest = self.root / "fixture.csv"
        self.rewrite()
        self.assertEqual(len(self.samples()), 7)

    def test_source_group_leakage_rejected(self):
        self.assignments[1]["partition"] = "known_validation"
        self.rewrite()
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            self.samples()

    def test_duplicate_content_leakage_rejected(self):
        self.rows[4]["source_image_sha256"] = self.rows[0]["source_image_sha256"]
        self.rewrite()
        with self.assertRaisesRegex(ValueError, "identical source digest"):
            self.samples()

    def test_unknown_training_labels_rejected(self):
        self.assignments[5]["partition"] = "known_train"
        self.rewrite()
        with self.assertRaisesRegex(ValueError, "not allowed in known_train"):
            self.samples()

    def test_shared_unknown_validation_test_class_rejected(self):
        self.spec["unknown_validation"] = self.spec["unknown_test"]
        self.split.write_text(json.dumps(self.spec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            ClassSplit.from_json(self.split)

    def test_noneligible_missing_and_invalid_manifest(self):
        self.rows[0]["disposition"] = "REJECTED"
        self.rewrite()
        with self.assertRaisesRegex(ValueError, "inactive"):
            self.samples()
        self.rows[0]["disposition"] = "PASS"
        self.rewrite()
        (self.root / self.rows[0]["final_image_path"]).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing paired image"):
            self.samples()
        self.manifest = self.root / "bad.csv"
        self.manifest.write_text("bad_header\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing columns"):
            self.samples()
