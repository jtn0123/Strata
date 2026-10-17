"""Prospective N15 analysis retains slow replies and requires independent repeated brackets."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import qualification_sampling as sampling
from test_prompt_chunks import bracket


class SamplingTests(unittest.TestCase):
    def rounds(self):
        return [dict(round_id=f'round-{r}', arms=bracket()) for r in range(3)]

    def test_one_slow_reply_remains_visible_without_setting_the_median(self):
        rounds = self.rounds()
        rounds[0]['arms'][1]['cases'][0]['wall_s'] = 40
        row = sampling.summarize(rounds)['rows'][0]
        self.assertEqual(row['samples_per_arm'], 6)
        self.assertEqual(row['candidate']['wall_s'], 4)
        self.assertEqual(row['candidate_tail']['maximum_wall_s'], 40)
        self.assertEqual(row['candidate_tail']['slow_reply_count'], 1)
        self.assertFalse(sampling.summarize(rounds)['qualified'])

    def test_repeated_regressions_move_the_median(self):
        rounds = self.rounds()
        for result in rounds:
            for arm in result['arms'][1:3]:
                arm['cases'][0]['wall_s'] = 6
        row = sampling.summarize(rounds)['rows'][0]
        self.assertLess(row['changes']['total_time_reduction_percent'], 0)

    def test_short_duplicated_or_output_changed_evidence_is_rejected(self):
        original = self.rounds()
        for mutate in (lambda rows: rows.pop(),
                       lambda rows: rows[1].update(round_id='round-0'),
                       lambda rows: [arm['cases'][0]['response'].update(text='changed') for arm in rows[1]['arms']],
                       lambda rows: rows[1]['arms'][1]['cases'][0]['response'].update(text='changed'),
                       lambda rows: rows[1]['arms'][1]['cases'].pop()):
            rows = copy.deepcopy(original)
            mutate(rows)
            with self.assertRaises(ValueError):
                sampling.summarize(rows)


if __name__ == '__main__':
    unittest.main()
