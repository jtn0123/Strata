"""Legacy helper verification owns children, delegates the app lease and saves every failed result."""
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_helper_tuning as trial
from test_profile_verifier import Child
from test_legacy_comparisons import run_evidence


class HelperVerifierTests(unittest.TestCase):
    def test_runtime_discovery_requires_the_owned_pid_and_a_contained_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / 'bench/runtime/active.json'
            active.parent.mkdir(parents=True)
            with patch.object(trial, 'ROOT', root):
                self.assertIsNone(trial.owned_runtime(None))
                self.assertIsNone(trial.owned_runtime(Child()))
                active.write_text(json.dumps(dict(pid=0, log_directory='bench/runtime/other')))
                self.assertIsNone(trial.owned_runtime(Child()))
                for directory in (True, '../outside'):
                    active.write_text(json.dumps(dict(pid=Child.pid, log_directory=directory)))
                    with self.assertRaises(ValueError):
                        trial.owned_runtime(Child())

    def test_integration_requires_one_new_nonempty_passing_receipt_and_successful_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / 'bench/results'
            results.mkdir(parents=True)
            with patch.object(trial, 'ROOT', root):
                with self.assertRaises(RuntimeError):
                    trial.integration_evidence(set(), 0)
                path = results / 'one-flash-integration.json'
                for checks in ([], [{'passed': False}], [{'passed': 1}]):
                    path.write_text(json.dumps(dict(checks=checks)))
                    with self.assertRaises(ValueError):
                        trial.integration_evidence(set(), 0)
                path.write_text(json.dumps(dict(checks=[{'passed': True}])))
                with self.assertRaises(RuntimeError):
                    trial.integration_evidence(set(), 1)
                self.assertEqual(trial.integration_evidence(set(), 0)['checks_passed'], 1)
                with self.assertRaises(RuntimeError):
                    trial.integration_evidence({path}, 0)

    def test_cleanup_attempts_both_children_and_keeps_the_original_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'bench/features/owned'
            folder.mkdir(parents=True)
            output = folder / 'verification.json'
            record = dict(status='failed', error='original check failure')
            children = (Child(), Child())
            with patch.object(trial, 'ROOT', root), \
                    patch.object(trial, 'owned_runtime', side_effect=ValueError('bad runtime')), \
                    patch.object(trial, 'stop_owned', side_effect=[RuntimeError('cleanup fixture'), None]) as stop:
                trial.finalize(record, folder, output, children[1], children[0], None, False, 'mtp-shared')
            saved = json.loads(output.read_text())
            self.assertEqual(stop.call_count, 2)
            self.assertEqual(saved['error'], 'original check failure')
            self.assertEqual(saved['status'], 'failed')
            self.assertEqual(len(saved['cleanup_errors']), 3)

    def test_optional_confidence_is_included_in_the_launcher_command(self):
        command = trial.launch_command(3, 8, 'mtp-mma', .4, 'on', 'stock')
        self.assertEqual(command[-2:], ['--draft-p-min', '0.4'])

    def test_default_only_plans_and_run_child_can_acquire_the_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'bench').mkdir()
            calls = []
            def check(*args):
                with (root / 'bench/.lock').open('w') as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    calls.append(args)
            with patch.object(trial, 'ROOT', root), patch.object(trial, 'check', side_effect=check), \
                    patch.object(sys, 'argv', ['verify_helper_tuning.py']):
                trial.main()
                self.assertEqual(calls, [])
            with patch.object(trial, 'ROOT', root), patch.object(trial, 'check', side_effect=check), \
                    patch.object(sys, 'argv', ['verify_helper_tuning.py', '--run', '--depths', '3']):
                trial.main()
            self.assertEqual(len(calls), 1)

    def execute(self, root, postflight_failure=False, early_failure=False, hang=0, changed_engine=False):
        for name in ('bench/features', 'bench/results', 'bench/runtime/owned', 'config'):
            (root / name).mkdir(parents=True, exist_ok=True)
        (root / 'config/models.json').write_text(json.dumps(dict(flash={}, mtp_shared_packed_q3={})))
        runtime = root / 'bench/runtime/owned'
        (runtime / 'command.json').write_text('[]')
        memory = run_evidence('mtp-shared', 50)['memory']
        (runtime / 'memory-summary.json').write_text(json.dumps(memory))
        launcher, integration = Child(hang=hang), Child()
        integration.communicate = lambda timeout: ('integration fixture\n', None)
        def spawn(command, **kwargs):
            if 'scripts/run.py' in command:
                (root / 'bench/runtime/active.json').write_text(json.dumps(
                    dict(pid=launcher.pid, log_directory='bench/runtime/owned')))
                return launcher
            integration.returncode = 0
            (root / 'bench/results/owned-flash-integration.json').write_text(json.dumps(dict(checks=[{'passed': True}])))
            if postflight_failure:
                (runtime / 'command.json').unlink()
            return integration
        def ready(*args, **kwargs):
            if early_failure:
                raise RuntimeError('readiness fixture failed')
        def legacy_run(*args, **kwargs):
            spawn(['scripts/verify_integration.py'])
            return SimpleNamespace(returncode=0, stdout='fixture')
        error = None
        with ExitStack() as stack:
            for name, value in dict(ROOT=root, verify_engine=lambda name: {'fixture': True},
                                    assert_no_model_server=lambda: None, wait_ready=ready).items():
                stack.enter_context(patch.object(trial, name, value))
            if changed_engine:
                stack.enter_context(patch.object(trial, 'verify_engine', side_effect=[{'fixture': True}, {'changed': True}]))
            stack.enter_context(patch.object(trial.subprocess, 'Popen', side_effect=spawn))
            stack.enter_context(patch.object(trial.subprocess, 'run', side_effect=legacy_run))
            try:
                trial.check(3, 8)
            except BaseException as caught:
                error = caught
        files = list((root / 'bench/results').glob('*-app-*.json'))
        self.assertEqual(len(files), 1, 'Every outcome must save its app-proof receipt')
        return error, json.loads(files[0].read_text()), launcher

    def test_success_is_published_after_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            error, record, child = self.execute(Path(tmp))
        self.assertIsNone(error)
        self.assertEqual(record['status'], 'passed')
        self.assertEqual(child.poll(), 0)
        self.assertEqual(record['exit_code'], 0)

    def test_failed_postflight_keeps_failed_receipt_and_reaps_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            error, record, child = self.execute(Path(tmp), postflight_failure=True)
        self.assertIsNotNone(error)
        self.assertEqual(record['status'], 'failed')
        self.assertIn('command.json', record['error'])
        self.assertEqual(child.poll(), 0)

    def test_readiness_failure_still_discovers_owned_runtime_and_kills_stuck_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            error, record, child = self.execute(Path(tmp), early_failure=True, hang=1)
        self.assertIn('readiness fixture failed', str(error))
        self.assertEqual(record['status'], 'failed')
        self.assertIn('memory', record)
        self.assertEqual(child.poll(), -9)
        self.assertIn('kill', child.calls)

    def test_a_changed_engine_or_forced_kill_cannot_pass_after_good_answers(self):
        for change in (dict(changed_engine=True), dict(hang=1)):
            with tempfile.TemporaryDirectory() as tmp:
                error, record, child = self.execute(Path(tmp), **change)
            self.assertIsNotNone(error)
            self.assertEqual(record['checks_passed'], 1)
            self.assertEqual(record['status'], 'failed')
            self.assertIsNotNone(child.poll())

    def test_invalid_depths_are_rejected_before_any_launch(self):
        with patch.object(sys, 'argv', ['verify_helper_tuning.py', '--depths', '0']), \
                patch.object(trial, 'check') as check:
            with self.assertRaises(SystemExit):
                trial.main()
            check.assert_not_called()


if __name__ == '__main__':
    unittest.main()
