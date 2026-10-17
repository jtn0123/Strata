"""Q2 proofs bind the tester, full check inventory and the engine before and after checking."""
import copy
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_q2 as trial


class Q2ProofTests(unittest.TestCase):
    def fixture(self):
        engine = dict(engine='q2-masked', directory='vendor/fixture', artifacts={'llama-server': 'a' * 64})
        checks = [dict(name=name, command=['tester'], passed=True, counts=[[2, 2]], exit_code=0,
                       peak_rss_bytes=1024, system_swap_growth_bytes=0, guard=None, monitor_error=None,
                       live_samples=1, final_observation=dict(pressure_level=1))
                  for name in ('q2-matvec-and-experts', 'q4-control')]
        return engine, checks

    def run_proof(self, folder, changed=False, fail=False):
        engine, checks = self.fixture()
        (folder / 'bench/features').mkdir(parents=True)
        (folder / 'vendor/fixture/build/bin').mkdir(parents=True)
        binary = folder / 'vendor/fixture/build/bin/test-backend-ops'
        binary.write_bytes(b'fixture tester')
        def check(*args, **kwargs):
            if changed:
                binary.write_bytes(b'changed tester')
            if fail:
                raise RuntimeError('GPU fixture failed')
            return checks.pop(0)
        with ExitStack() as stack:
            stack.enter_context(patch.object(trial, 'ROOT', folder))
            stack.enter_context(patch.object(trial, 'verify_engine', return_value=engine))
            stack.enter_context(patch.object(trial, 'check_case', side_effect=check))
            trial.main()
        return json.loads(next((folder / 'bench/features').glob('*/checks.json')).read_text())

    def test_proof_records_tester_identity_and_final_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self.run_proof(Path(tmp))
        self.assertEqual(record['status'], 'passed')
        self.assertEqual(record['tester_sha256'], record['tester_sha256_after'])
        self.assertEqual(record['engine'], record['engine_after'])

    def test_changed_tester_fails_and_saves_rejected_proof(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                self.run_proof(folder, changed=True)
            record = json.loads(next((folder / 'bench/features').glob('*/checks.json')).read_text())
            self.assertEqual(record['status'], 'failed')

    def test_missing_or_swapping_check_cannot_be_used_as_a_prerequisite(self):
        engine, checks = self.fixture()
        record = dict(schema=2, status='passed', engine=engine, engine_after=engine,
                      tester_sha256='b' * 64, tester_sha256_after='b' * 64, checks=checks)
        mutations = [lambda p: p['checks'].pop(), lambda p: p['checks'][0].update(passed=1),
                     lambda p: p['checks'][0].update(system_swap_growth_bytes=1),
                     lambda p: p.update(tester_sha256_after='c' * 64),
                     lambda p: p['checks'][0].update(counts=[[1, 2]]),
                     lambda p: p.pop('tester_sha256')]
        for mutate in mutations:
            value = copy.deepcopy(record)
            mutate(value)
            with self.assertRaises(ValueError):
                trial.validate_proof(value, engine, 'b' * 64)
        trial.validate_proof(record, engine, 'b' * 64)


if __name__ == '__main__':
    unittest.main()
