"""Real signals against the helper verifier with one tiny owned Python child; no inference or sockets."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import psutil

ROOT = Path(__file__).resolve().parents[1]


class HelperTerminationTests(unittest.TestCase):
    def exercise(self, stopping, publication=False):
        with tempfile.TemporaryDirectory(prefix='strata-helper-stop-') as tmp:
            folder = Path(tmp)
            for relative in ('config', 'bench/features', 'bench/results'):
                (folder / relative).mkdir(parents=True)
            (folder / 'config/models.json').write_text(json.dumps(dict(flash={}, mtp_shared_packed_q3={})))
            marker = folder / 'child.json'
            child_code = ('import json,os,time\nfrom pathlib import Path\n'
                          f'Path({str(marker)!r}).write_text(json.dumps(dict(pid=os.getpid())))\n'
                          'while True: time.sleep(1)\n')
            driver = folder / 'driver.py'
            driver.write_text(f'''import os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0, {str(ROOT / 'scripts')!r})
import verify_helper_tuning as trial
trial.ROOT=Path({str(folder)!r})
trial.verify_engine=lambda name: {{'fixture':True}}
trial.assert_no_model_server=lambda:None
original=subprocess.Popen
def spawn(command,**kwargs):
    child=original([sys.executable,'-c',{child_code!r}],**kwargs)
    if {publication!r}: os.kill(os.getpid(),signal.SIGTERM)
    return child
trial.subprocess.Popen=spawn
def wait(*args,**kwargs):
    while True:time.sleep(.02)
trial.wait_ready=wait
trial.check(3,8)
''')
            process = subprocess.Popen([sys.executable, str(driver)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            owned = None
            try:
                deadline = time.monotonic() + 10
                while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                if not publication:
                    self.assertTrue(marker.exists(), 'Tiny owned launcher failed to start')
                    owned = psutil.Process(json.loads(marker.read_text())['pid'])
                    process.send_signal(stopping)
                process.communicate(timeout=10)
                self.assertNotEqual(process.returncode, 0)
                receipts = list((folder / 'bench/results').glob('*-app-*.json'))
                self.assertEqual(len(receipts), 1)
                record = json.loads(receipts[0].read_text())
                self.assertEqual(record['status'], 'failed')
                self.assertIn('Termination requested', record['error'])
                self.assertIsNotNone(record['exit_code'])
                if owned:
                    self.assertFalse(self.alive(owned), 'Owned child survived verifier termination')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)
                if owned is None and marker.exists():
                    try:
                        candidate = psutil.Process(json.loads(marker.read_text())['pid'])
                        if child_code in candidate.cmdline():
                            owned = candidate
                    except psutil.NoSuchProcess:
                        pass
                if owned and self.alive(owned):
                    self.assertIn(child_code, owned.cmdline())
                    owned.kill()
                    owned.wait(timeout=5)

    @staticmethod
    def alive(process):
        try:
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def test_sigterm_reaps_the_owned_launcher(self):
        self.exercise(signal.SIGTERM)

    def test_sigint_reaps_the_owned_launcher(self):
        self.exercise(signal.SIGINT)

    def test_stop_during_popen_publication_still_reaps_the_launcher(self):
        self.exercise(signal.SIGTERM, publication=True)


if __name__ == '__main__':
    unittest.main()
