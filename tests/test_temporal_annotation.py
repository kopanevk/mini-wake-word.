from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from temporal_annotation_common import (
    load_annotation_samples,
    load_frozen_fa_negative_ids,
    load_frozen_test_positive_ids,
    sha256_file,
    wav_header_duration,
)


ROOT = Path(__file__).resolve().parents[1]


def load_importer_module():
    path = ROOT / "scripts" / "import_temporal_annotations.py"
    spec = importlib.util.spec_from_file_location("phase1e_importer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TemporalAnnotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = load_annotation_samples(ROOT)

    def test_inventory_is_exactly_frozen_train_and_validation_positives(self) -> None:
        counts = {
            split: sum(sample.split == split for sample in self.samples)
            for split in ("TRAIN", "VALIDATION")
        }
        self.assertEqual(counts, {"TRAIN": 65, "VALIDATION": 19})
        self.assertEqual(len({sample.utterance_id for sample in self.samples}), 84)
        self.assertEqual([sample.sample_number for sample in self.samples], list(range(1, 85)))

    def test_annotation_ids_do_not_intersect_final_positive_test(self) -> None:
        annotation_ids = {sample.utterance_id for sample in self.samples}
        test_positive_ids = load_frozen_test_positive_ids(ROOT)
        self.assertEqual(annotation_ids & test_positive_ids, set())
        self.assertEqual(annotation_ids & load_frozen_fa_negative_ids(ROOT), set())

    def test_annotation_cache_has_only_84_byte_identical_wavs(self) -> None:
        audio_dir = ROOT / "artifacts" / "temporal_annotation" / "audio"
        observed_files = set(audio_dir.glob("*.wav"))
        expected_files = {
            ROOT / "artifacts" / "temporal_annotation" / sample.audio_filename
            for sample in self.samples
        }
        self.assertEqual(observed_files, expected_files)
        for sample in self.samples:
            with self.subTest(utterance_id=sample.utterance_id):
                source = ROOT / sample.source_audio_path
                destination = ROOT / "artifacts" / "temporal_annotation" / sample.audio_filename
                self.assertEqual(sha256_file(destination), sha256_file(source))
                self.assertAlmostEqual(wav_header_duration(destination), sample.audio_duration_sec, places=6)

    def test_generated_manifest_and_html_reference_exact_inventory(self) -> None:
        output_dir = ROOT / "artifacts" / "temporal_annotation"
        manifest = json.loads((output_dir / "annotation_manifest.json").read_text(encoding="utf-8"))
        expected_ids = [sample.utterance_id for sample in self.samples]
        self.assertEqual([row["utterance_id"] for row in manifest], expected_ids)
        self.assertEqual(len({row["audio_filename"] for row in manifest}), 84)
        html_text = (output_dir / "index.html").read_text(encoding="utf-8")
        for sample in self.samples:
            self.assertIn(sample.utterance_id, html_text)
            self.assertIn(sample.audio_filename, html_text)
        for test_id in load_frozen_test_positive_ids(ROOT):
            self.assertNotIn(test_id, html_text)
        for required_ui_token in (
            "audio controls",
            "audio.currentTime",
            "SET START",
            "SET END",
            "NEXT UNREVIEWED",
            "alisa_temporal_annotations.csv",
            "localStorage",
            "0.75×",
            "1.0×",
            "1.25×",
            "keyword_duration_sec",
        ):
            self.assertIn(required_ui_token, html_text)

    def test_importer_rejects_final_test_id(self) -> None:
        importer = load_importer_module()
        sample = self.samples[0]
        forbidden_id = next(iter(load_frozen_test_positive_ids(ROOT)))
        row = {
            "utterance_id": forbidden_id,
            "split": sample.split,
            "transcription": sample.transcription,
            "audio_filename": sample.audio_filename,
            "audio_duration_sec": f"{sample.audio_duration_sec:.6f}",
            "keyword_start_sec": "0.100000",
            "keyword_end_sec": "0.600000",
            "keyword_duration_sec": "0.500000",
            "status": "LABELED",
            "comment": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=importer.CSV_COLUMNS)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "final TEST ID is forbidden"):
                importer.read_and_validate(path, self.samples, {forbidden_id})

    def test_importer_validates_bounds_without_correcting_timestamps(self) -> None:
        importer = load_importer_module()
        sample = self.samples[0]
        row = {
            "utterance_id": sample.utterance_id,
            "split": sample.split,
            "transcription": sample.transcription,
            "audio_filename": sample.audio_filename,
            "audio_duration_sec": f"{sample.audio_duration_sec:.6f}",
            "keyword_start_sec": "0.400000",
            "keyword_end_sec": "0.300000",
            "keyword_duration_sec": "-0.100000",
            "status": "LABELED",
            "comment": "",
        }
        with self.assertRaisesRegex(ValueError, "0 <= start < end"):
            importer.validate_row(row, sample)


if __name__ == "__main__":
    unittest.main()
