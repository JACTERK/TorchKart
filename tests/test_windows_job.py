"""Win32 ownership tests, plus real process-tree checks on native Windows."""

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from src import windows_job


class JobTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.api.CreateJobObjectW.return_value = 123
        self.api.OpenJobObjectW.return_value = 456
        self.api.GetCurrentProcess.return_value = 789
        patcher = patch.object(windows_job, "_kernel32", return_value=self.api)
        patcher.start()
        self.addCleanup(patcher.stop)

    def active_counts(self, values):
        values = iter(values)
        def query(handle, info_class, pointer, size, returned):
            ctypes.cast(pointer, ctypes.POINTER(windows_job.Accounting)).contents.ActiveProcesses = next(values)
            return 1
        self.api.QueryInformationJobObject.side_effect = query

    def test_job_terminates_descendants_on_close_without_breakaway(self):
        flags = []
        def set_info(handle, info_class, pointer, size):
            limits = ctypes.cast(pointer, ctypes.POINTER(windows_job.ExtendedLimits)).contents
            flags.append(limits.BasicLimitInformation.LimitFlags)
            return 1
        self.api.SetInformationJobObject.side_effect = set_info
        job = windows_job.WindowsJob()
        self.assertEqual(flags, [windows_job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE])
        self.assertTrue(job.name.startswith("Local\\TorchKart-"))
        job.close()
        job.close()
        self.api.CloseHandle.assert_called_once_with(123)

    def test_cleanup_waits_until_all_descendants_exit(self):
        job = windows_job.WindowsJob()
        self.active_counts([2, 1, 0])
        with patch.object(windows_job.time, "sleep") as sleep:
            job.terminate_and_wait()
        self.api.TerminateJobObject.assert_called_once_with(123, 1)
        self.assertEqual(sleep.call_count, 2)
        job.close()

    def test_cleanup_timeout_is_reported(self):
        job = windows_job.WindowsJob()
        self.active_counts([1])
        with self.assertRaises(TimeoutError):
            job.terminate_and_wait(timeout=0)
        job.close()

    def test_worker_closes_its_handle_after_assignment(self):
        windows_job.join_job("test-job")
        self.api.OpenJobObjectW.assert_called_once_with(windows_job.JOB_OBJECT_ASSIGN_PROCESS, False, "test-job")
        self.api.AssignProcessToJobObject.assert_called_once_with(456, 789)
        self.api.CloseHandle.assert_called_once_with(456)

    def test_failed_assignment_still_closes_worker_handle(self):
        self.api.AssignProcessToJobObject.side_effect = OSError("assignment denied")
        with self.assertRaises(OSError):
            windows_job.join_job("test-job")
        self.api.CloseHandle.assert_called_once_with(456)


@unittest.skipUnless(os.name == "nt", "Requires native Windows Job Objects")
class NativeWindowsJobTests(unittest.TestCase):
    def test_normal_and_abrupt_workers_leave_no_owned_processes(self):
        sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
        unrelated = subprocess.Popen(sleeper)
        try:
            for exit_code in (0, 7):
                with self.subTest(exit_code=exit_code):
                    job = windows_job.WindowsJob()
                    worker = None
                    try:
                        # Simulate an emulator recovery, then exit leaving both
                        # the replacement and another emulator for the job to reap.
                        code = (
                            "import os, subprocess, sys\n"
                            "from src.windows_job import join_job\n"
                            "join_job(sys.argv[1])\n"
                            "cmd = [sys.executable, '-c', 'import time; time.sleep(60)']\n"
                            "first = subprocess.Popen(cmd)\n"
                            "first.terminate(); first.wait(timeout=5)\n"
                            "subprocess.Popen(cmd)\n"
                            "subprocess.Popen(cmd)\n"
                            "os._exit(int(sys.argv[2]))\n"
                        )
                        worker = subprocess.Popen(
                            [sys.executable, "-c", code, job.name, str(exit_code)],
                            cwd=Path(__file__).resolve().parents[1],
                        )
                        self.assertEqual(worker.wait(timeout=15), exit_code)
                        job.terminate_and_wait()
                        self.assertIsNone(unrelated.poll())
                    finally:
                        job.close()
                        if worker is not None and worker.poll() is None:
                            worker.kill()
                            worker.wait(timeout=5)
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
