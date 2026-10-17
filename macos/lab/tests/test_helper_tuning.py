"""Reject speed comparisons with changed inputs, sources, settings or failed checks."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_tuning
from test_legacy_comparisons import tuning_records


class TuningTests(unittest.TestCase):
    def records(self):
        return tuning_records()

    def test_matched_percentages_use_the_current_control(self):
        records, order = self.records()
        for row in benchmark_tuning.compare(records, order, "depth", repeats=1):
            self.assertAlmostEqual(row["vs_control"]["1"]["generation_increase_percent"], 25)
            self.assertEqual(len(row["control_passes"]), 2)

    def test_unfair_or_incomplete_data_is_rejected(self):
        original, order = self.records()
        mutations = (
            lambda r: r[1]["settings"].update(draft_threads=6),
            lambda r: r[1]["selected_engine"].update(same=False),
            lambda r: r[1]["cases"][0].update(prompt_sha256="changed"),
            lambda r: r[1]["cases"][0].update(output_tokens=64),
            lambda r: r[1]["cases"].pop(),
            lambda r: r[1]["cached_cases"].pop(),
            lambda r: r[1]["checks"][0].update(passed=False),
            lambda r: r[1]["memory"].update(guard="swap limit"),
        )
        for mutation in mutations:
            records = copy.deepcopy(original)
            mutation(records)
            with self.assertRaises(ValueError):
                benchmark_tuning.compare(records, order, "depth", repeats=1)

    def test_preparation_does_not_load_the_model(self):
        with patch.object(benchmark_tuning, "snapshot", return_value={}), \
             patch.object(benchmark_tuning, "print_snapshot"), patch.object(benchmark_tuning, "run") as run:
            benchmark_tuning.main([])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
