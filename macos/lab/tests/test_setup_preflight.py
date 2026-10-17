"""Read-only setup planning validates small metadata and never reads model bytes."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import setup_preflight as setup
import provision


class SetupPreflightTests(unittest.TestCase):
    def fixture(self, root):
        (root/'config').mkdir(); (root/'patches').mkdir()
        runtime = {'llama_cpp': {'revision': 'a'*40, 'repository': 'https://example.com/llama.git'},
                   'strata_macos': {'revision': 'b'*40, 'repository': 'https://example.com/shell.git'},
                   'build_flags': ['-DGGML_METAL=ON']}
        (root/'config/runtime.json').write_text(json.dumps(runtime))
        patch = b'fixture patch\n'; (root/'patches/kept.patch').write_bytes(patch)
        manifest = dict(base_revision='a'*40, directory='vendor/kept', patch='patches/kept.patch',
                        patch_sha256=hashlib.sha256(patch).hexdigest(), source_diff_sha256='c'*64,
                        modified_files=['src/model.cpp'], features=['mtp-shared'])
        (root/'config/m5_small_stack_experiment.json').write_text(json.dumps(manifest))
        spec = dict(path='model.gguf', size_bytes=123, sha256='d'*64)
        (root/'config/models.json').write_text(json.dumps({'flash': {'files': [spec]},
            'mtp_shared_packed_q3': {'files': [spec], 'derived': {'required_engine': 'mtp-shared'}}}))
        for requirements, lock in setup.LOCKS:
            (root/requirements).write_text('fixture==1.0\n')
            (root/lock).write_text('fixture==1.0 \\\n    --hash=sha256:'+'e'*64+'\n')

    def collect(self, root):
        with patch.object(setup.platform, 'system', return_value='Darwin'), \
             patch.object(setup.platform, 'machine', return_value='arm64'), \
             patch.object(setup.metadata, 'version', return_value='1.0'), \
             patch.object(setup.shutil, 'which', return_value='/fixture/tool'):
            return setup.inspect_setup(root)

    def test_fresh_directory_has_valid_configuration_but_no_launch_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            result = self.collect(root)
        self.assertEqual(result['configuration_status'], 'passed')
        self.assertFalse(result['ready_to_launch'])
        self.assertFalse(result['model_bytes_read'])
        self.assertEqual(sum(row['status']=='warning' for row in result['checks']), 2)
        self.assertTrue(any('not verified' in row['detail'] for row in result['checks']))

    def test_existing_models_use_stat_only_and_wrong_size_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            model = root/'models/flash/model.gguf'; model.parent.mkdir(parents=True); model.write_bytes(b'x')
            original = Path.open
            def guarded(path, *args, **kwargs):
                if 'models' in path.parts and path.suffix == '.gguf': self.fail('Read model data')
                return original(path, *args, **kwargs)
            with patch.object(Path, 'open', guarded): result = self.collect(root)
        self.assertEqual(result['configuration_status'], 'failed')
        self.assertTrue(any('size mismatch' in row['detail'] for row in result['checks']))

    def test_bad_patch_and_escaping_paths_fail_configuration(self):
        for key, value in [('patch_sha256', 'f'*64), ('base_revision', 'f'*40), ('directory', '../outside'),
                           ('patch', '../outside'), ('modified_files', ['../../bad.cpp'])]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); self.fixture(root)
                path=root/'config/m5_small_stack_experiment.json'; manifest=json.loads(path.read_text());manifest[key]=value
                path.write_text(json.dumps(manifest))
                self.assertEqual(self.collect(root)['configuration_status'], 'failed')

    def test_linked_vendor_directory_is_a_reference_not_a_metadata_read(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
            root=Path(directory);self.fixture(root);(root/'vendor').symlink_to(external)
            self.assertEqual(self.collect(root)['configuration_status'], 'passed')

    def test_missing_config_invalid_pin_and_symlink_escape_are_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            path=root/'config/runtime.json'; path.write_text('{')
            self.assertEqual(self.collect(root)['configuration_status'], 'failed')
            path.unlink()
            self.assertEqual(self.collect(root)['configuration_status'], 'failed')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); self.fixture(root)
            path=root/'config/runtime.json'; value=json.loads(path.read_text());value['llama_cpp']['revision']='main'
            path.write_text(json.dumps(value))
            self.assertEqual(self.collect(root)['configuration_status'], 'failed')
            (root/'patches/kept.patch').unlink();(root/'patches/kept.patch').symlink_to('/etc/hosts')
            self.assertEqual(self.collect(root)['configuration_status'], 'failed')

    def test_lock_rejects_missing_hash_duplicate_and_unpinned_options(self):
        for content in ['fixture==1.0\n', 'fixture>=1.0\n', '--extra-index-url https://example.com\n',
                        'fixture==1.0\n --hash=sha256:'+'e'*64+'\nfixture==1.0\n',
                        'fixture==2.0\n --hash=sha256:'+'e'*64+'\n']:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                root=Path(directory); self.fixture(root);(root/'requirements-ci.lock').write_text(content)
                self.assertEqual(self.collect(root)['configuration_status'], 'failed')

    def test_missing_dependency_is_warning_and_host_mismatch_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root)
            with patch.object(setup.metadata, 'version', side_effect=setup.metadata.PackageNotFoundError):
                with patch.object(setup.platform, 'system', return_value='Linux'):
                    result=setup.inspect_setup(root)
        self.assertEqual(result['configuration_status'], 'failed')
        self.assertTrue(any('not installed' in row['detail'] for row in result['checks']))

    def test_plan_branches_before_strict_preflight_or_any_mutating_action(self):
        for passed in (True, False):
            with self.subTest(passed=passed), patch.object(provision, 'setup_plan', return_value=passed) as plan, \
                 patch.object(provision, 'preflight') as preflight, patch.object(provision, 'run') as run:
                if passed: provision.main(['--plan'])
                else:
                    with self.assertRaises(SystemExit) as error: provision.main(['--plan'])
                    self.assertEqual(error.exception.code, 1)
                plan.assert_called_once_with(provision.ROOT)
                preflight.assert_not_called();run.assert_not_called()

    def test_frozen_locks_allow_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root)
            path=root/'requirements-ci.lock'
            path.write_text('# frozen fixture\n\n'+path.read_text())
            self.assertEqual(self.collect(root)['configuration_status'], 'passed')

    def test_plan_output_and_conflicting_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root)
            result = self.collect(root)
            with patch.object(setup, 'inspect_setup', return_value=result), \
                 patch('sys.stdout', new_callable=io.StringIO) as output:
                self.assertTrue(setup.print_plan(root))
            self.assertFalse(json.loads(output.getvalue())['ready_to_launch'])
        with patch('sys.stderr', new_callable=io.StringIO):
            with self.assertRaises(SystemExit): provision.main(['--plan', '--check-only'])


if __name__ == '__main__': unittest.main()
