from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_script("build_annotation_consistency_audit", "build_annotation_consistency_audit.py")
comparator = load_script("compare_annotation_consistency", "compare_annotation_consistency.py")


class AnnotationConsistencyAuditTests(unittest.TestCase):
    def test_selection_is_deterministic_and_balanced(self) -> None:
        rows = builder.load_annotations(ROOT)
        first = builder.select_rows(rows)
        second = builder.select_rows(list(reversed(rows)))
        self.assertEqual(
            [row["utterance_id"] for row in first],
            [row["utterance_id"] for row in second],
        )
        self.assertEqual(sum(row["split"] == "TRAIN" for row in first), 10)
        self.assertEqual(sum(row["split"] == "VALIDATION" for row in first), 10)

    def test_blind_outputs_contain_no_old_annotation_timestamps(self) -> None:
        manifest = json.loads(
            (ROOT / "artifacts" / "annotation_audit" / "selection.json").read_text(
                encoding="utf-8"
            )
        )
        forbidden = {
            "audio_duration_sec",
            "keyword_start_sec",
            "keyword_end_sec",
            "keyword_duration_sec",
        }
        for item in manifest["items"]:
            self.assertTrue(forbidden.isdisjoint(item))
        html = (ROOT / "artifacts" / "annotation_audit" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("keyword_start_sec", html)
        self.assertNotIn('"keyword_end_sec"', html)
        self.assertNotIn("keyword_duration_sec", html)

    def test_all_selected_audio_paths_exist(self) -> None:
        manifest = json.loads(
            (ROOT / "artifacts" / "annotation_audit" / "selection.json").read_text(
                encoding="utf-8"
            )
        )
        paths = [
            ROOT / "artifacts" / "annotation_audit" / item["audio_src"]
            for item in manifest["items"]
        ]
        self.assertEqual(len(paths), 20)
        self.assertEqual(len({path.resolve() for path in paths}), 20)
        self.assertTrue(all(path.is_file() for path in paths))

    def test_endpoint_summary_and_frozen_decision_boundaries(self) -> None:
        summary = comparator.endpoint_summary([float(value) for value in range(20)])
        self.assertEqual(summary["count"], 20)
        self.assertEqual(summary["median_ms"], 9.5)
        self.assertEqual(summary["count_le_40_ms"], 20)

        criterion = builder.CRITERION
        boundary = {
            "median_ms": 50.0,
            "p90_ms": 100.0,
            "count_gt_150_ms": 2,
        }
        self.assertEqual(
            comparator.apply_frozen_criterion(boundary, criterion), "ANNOTATIONS_OK"
        )
        for key, bad_value in (
            ("median_ms", 50.001),
            ("p90_ms", 100.001),
            ("count_gt_150_ms", 3),
        ):
            suspect = dict(boundary)
            suspect[key] = bad_value
            self.assertEqual(
                comparator.apply_frozen_criterion(suspect, criterion),
                "ANNOTATIONS_SUSPECT",
            )


if __name__ == "__main__":
    unittest.main()
