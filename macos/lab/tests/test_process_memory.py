"""PID memory observation must remain optional and never substitute the parent."""
import ctypes
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import process_memory as memory
import memory_monitor


class ProcessMemoryTests(unittest.TestCase):
    def query(self, pid, flavor, pointer):
        self.assertEqual((pid, flavor), (4321, 4))
        usage = ctypes.cast(pointer, ctypes.POINTER(memory.RUsageInfoV4)).contents
        usage.ri_phys_footprint = 123456
        usage.ri_lifetime_max_phys_footprint = 234567
        return 0

    def test_reads_requested_pid_and_preserves_unavailable_compression(self):
        with patch.object(memory, 'rusage_query', return_value=self.query):
            row = memory.read_process_memory(4321)
        self.assertEqual(row['pid'], 4321)
        self.assertEqual(row['status'], 'available')
        self.assertEqual(row['footprint_bytes'], 123456)
        self.assertEqual(row['lifetime_peak_footprint_bytes'], 234567)
        self.assertIsNone(row['compressed_bytes'])
        self.assertIn('not exposed', row['compression_note'])

    def test_denied_exited_and_unsupported_reads_are_unavailable_not_zero(self):
        for failure in (PermissionError('denied'), ProcessLookupError('exited'), OSError('unsupported'), AttributeError('symbol')):
            with self.subTest(failure=failure), patch.object(memory, 'rusage_query', side_effect=failure):
                row = memory.read_process_memory(4321)
                self.assertEqual(row['status'], 'unavailable')
                self.assertIsNone(row['footprint_bytes'])
                self.assertIsNone(row['lifetime_peak_footprint_bytes'])
                self.assertTrue(row['error'])

    def test_failed_native_query_and_invalid_pid_do_not_fabricate_a_reading(self):
        with patch.object(memory, 'rusage_query', return_value=lambda *args: -1), patch.object(memory.ctypes, 'get_errno', return_value=3):
            row = memory.read_process_memory(4321)
        self.assertEqual(row['status'], 'unavailable')
        self.assertIn('3', row['error'])
        for pid in (0, -1, True, 2**31, '4321'):
            with self.subTest(pid=pid), patch.object(memory, 'rusage_query') as query:
                self.assertIsNone(memory.read_process_memory(pid)['footprint_bytes'])
                query.assert_not_called()

    def test_library_binding_is_cached_and_non_macos_never_loads_it(self):
        memory.rusage_query.cache_clear()
        self.addCleanup(memory.rusage_query.cache_clear)
        with patch.object(memory.sys, 'platform', 'linux'), patch.object(memory.ctypes, 'CDLL') as load:
            self.assertEqual(memory.read_process_memory(4321)['status'], 'unavailable')
            load.assert_not_called()
        library = SimpleNamespace(proc_pid_rusage=Mock())
        with patch.object(memory.sys, 'platform', 'darwin'), patch.object(memory.ctypes, 'CDLL', return_value=library) as load:
            self.assertIs(memory.rusage_query(), memory.rusage_query())
            load.assert_called_once()
        self.assertEqual(library.proc_pid_rusage.restype, ctypes.c_int)

    def test_observation_failure_does_not_stop_child_or_weaken_guards(self):
        child = Mock(pid=4321)
        child.poll.return_value = None
        unavailable = memory.unavailable(4321, 'fixture denied')
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory_monitor, 'read_process_memory', return_value=unavailable) as read, \
             patch.object(memory_monitor.psutil, 'virtual_memory', return_value=SimpleNamespace(available=123)), \
             patch.object(memory_monitor.psutil, 'swap_memory', return_value=SimpleNamespace(used=10)), \
             patch.object(memory_monitor.psutil, 'disk_io_counters', return_value=None):
            monitor = memory_monitor.Monitor(child, Path(directory)/'memory.jsonl', 0,
                baseline={'available_bytes': 999, 'swap_used_bytes': 0})
            row = monitor.sample(SimpleNamespace(rss=22, vms=33))
            self.assertEqual(row['process_memory'], unavailable)
            self.assertIsNone(monitor.guard)
            child.terminate.assert_not_called()
            self.assertTrue(monitor.swap_guard(row))
            child.terminate.assert_called_once()
            monitor.sample()  # Exit sample must not query a possibly reused PID.
            read.assert_called_once_with(4321)

    def test_summary_tracks_observed_peak_separately_from_lifetime_peak(self):
        child = Mock(pid=4321)
        child.poll.return_value = 0
        rows = [dict(memory.unavailable(4321, None), status='available', footprint_bytes=value,
                     lifetime_peak_footprint_bytes=999) for value in (100, 80)]
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(memory_monitor, 'read_process_memory', side_effect=rows), \
             patch.object(memory_monitor.psutil, 'virtual_memory', return_value=SimpleNamespace(available=123)), \
             patch.object(memory_monitor.psutil, 'swap_memory', return_value=SimpleNamespace(used=0)), \
             patch.object(memory_monitor.psutil, 'disk_io_counters', return_value=None):
            monitor = memory_monitor.Monitor(child, Path(directory)/'memory.jsonl',
                baseline={'available_bytes': 999, 'swap_used_bytes': 0})
            for _ in rows: monitor.sample(SimpleNamespace(rss=22, vms=33))
            result = monitor.finish()
        self.assertEqual(result['process_footprint_samples'], 2)
        self.assertEqual(result['peak_process_footprint_bytes'], 100)
        self.assertEqual(result['process_lifetime_peak_footprint_bytes'], 999)


if __name__ == '__main__': unittest.main()
