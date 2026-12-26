"""Tests for win_pin.py (T-6035): nearest_ancestor, Normal->AboveNormal session pin, start_hidden.ps1, and tie/untie.

    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_win_pin.py
"""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import testroot  # noqa: E402
import win_pin  # noqa: E402

TREE = Path(__file__).resolve().parents[2]
CORES = TREE / "cores.py"
WIN_PIN = Path(__file__).resolve().parent / "win_pin.py"
START_HIDDEN = Path(__file__).resolve().parent / "country" / "start_hidden.ps1"
BENCH_HOLD = Path(__file__).resolve().parent / "ops" / "bench_hold.ps1"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SYNCHRONIZE = 0x00100000
WAIT_OBJECT_0 = 0x00000000


def _run(*args, env=None):
    return subprocess.run(
        [sys.executable, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        creationflags=NO_WINDOW,
    )


def _set_affinity(pid, mask):
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(win_pin.PROCESS_SET_INFORMATION, False, int(pid))
    if not h:
        raise OSError(f"OpenProcess({pid}) failed: {ctypes.get_last_error()}")
    try:
        if not k32.SetProcessAffinityMask(h, ctypes.c_size_t(mask)):
            raise OSError(f"SetProcessAffinityMask({pid}) failed: {ctypes.get_last_error()}")
    finally:
        k32.CloseHandle(h)


def _wait_pid(pid, timeout_ms=30000):
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not h:
        return  # already exited
    try:
        rc = k32.WaitForSingleObject(h, timeout_ms)
        if rc != WAIT_OBJECT_0:
            raise TimeoutError(f"WaitForSingleObject({pid}) returned {rc}")
    finally:
        k32.CloseHandle(h)


class NearestAncestorTest(unittest.TestCase):
    def test_returns_nearest_match_when_two_match(self):
        # Ancestor chain from child upward: session claude.exe (200) before Electron claude.exe (100).
        names = {300: "python.exe", 200: "Claude.EXE", 150: "node.exe", 100: "claude.exe"}
        with mock.patch.object(win_pin.cores, "ancestors", return_value=iter([300, 200, 150, 100])), \
             mock.patch.object(win_pin, "_process_image_name", side_effect=lambda p: names.get(p)):
            self.assertEqual(win_pin.nearest_ancestor("claude.exe", pid=400), 200)

    def test_returns_none_when_no_match(self):
        names = {300: "python.exe", 200: "cmd.exe", 100: "explorer.exe"}
        with mock.patch.object(win_pin.cores, "ancestors", return_value=iter([300, 200, 100])), \
             mock.patch.object(win_pin, "_process_image_name", side_effect=lambda p: names.get(p)):
            self.assertIsNone(win_pin.nearest_ancestor("claude.exe", pid=400))

    def test_pin_session_no_ancestor_is_silent_noop(self):
        with mock.patch.object(win_pin, "nearest_ancestor", return_value=None):
            res = win_pin.pin_session()
        self.assertFalse(res["pinned"])
        if sys.platform == "win32":
            self.assertEqual(res.get("skipped"), "no-ancestor")


@unittest.skipUnless(sys.platform == "win32", "Windows-only process pinning")
class PinProcessWindowsTest(unittest.TestCase):
    def setUp(self):
        testroot.make(self)
        # Clear env overrides so pin_process runs even if the test runner has them set.
        self._env_patch = mock.patch.dict(os.environ, {"TW_NOPIN": "", "TW_CORE_HOLD": ""})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

    def _spawn_waiter(self, extra_flags):
        # Prints its own os.getpid() (not the venv launcher shim's pid), waits for stdin,
        # then spawns a grandchild that prints its own query JSON.
        script = (
            "import os, subprocess, sys; "
            "print(os.getpid(), flush=True); "
            "sys.stdin.readline(); "
            "r = subprocess.run([sys.executable, sys.argv[1], '--query', '--json'], "
            "capture_output=True, text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)); "
            "print(r.stdout.strip(), flush=True)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script, str(WIN_PIN)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=NO_WINDOW | extra_flags,
        )
        self.addCleanup(lambda: proc.kill() if proc.poll() is None else None)
        child_pid = int(proc.stdout.readline().strip())
        return proc, child_pid

    def test_above_normal_pins_normal_child_and_grandchild_inherits(self):
        cap_r = _run(CORES, "cap", "10")
        self.assertEqual(cap_r.returncode, 0, cap_r.stderr)

        proc, child_pid = self._spawn_waiter(win_pin.NORMAL_PRIORITY_CLASS)
        before = win_pin.query_process(child_pid)
        sys_mask = before["system_affinity"]
        total_cores = sys_mask.bit_length()
        # Reset child to full system affinity so pin_process demonstrably narrows it.
        _set_affinity(child_pid, sys_mask)

        res = win_pin.pin_process(child_pid, priority="above_normal", io_priority=None)
        self.assertTrue(res["pinned"], res)

        expected_mask = sum(1 << c for c in win_pin.cores.job_cores(10, total_cores)) & sys_mask
        after = win_pin.query_process(child_pid)
        self.assertEqual(after["affinity"] & 0x3, 0)
        self.assertEqual(after["affinity"], expected_mask)
        self.assertEqual(after["priority_class"], win_pin.ABOVE_NORMAL_PRIORITY_CLASS)

        # Grandchild started afterwards inherits the pinned affinity mask.
        out, err = proc.communicate("go\n", timeout=30)
        self.assertEqual(proc.returncode, 0, err)
        grand = json.loads(out.strip())
        self.assertEqual(grand["affinity"], expected_mask)
        self.assertEqual(grand["affinity"] & 0x3, 0)

    def test_above_normal_does_not_raise_below_normal_child(self):
        cap_r = _run(CORES, "cap", "12")
        self.assertEqual(cap_r.returncode, 0, cap_r.stderr)

        proc, child_pid = self._spawn_waiter(win_pin.BELOW_NORMAL_PRIORITY_CLASS)
        before = win_pin.query_process(child_pid)
        self.assertEqual(before["priority_class"], win_pin.BELOW_NORMAL_PRIORITY_CLASS)
        _set_affinity(child_pid, before["system_affinity"])

        res = win_pin.pin_process(child_pid, priority="above_normal", io_priority=None)
        self.assertTrue(res["pinned"], res)

        after = win_pin.query_process(child_pid)
        self.assertEqual(after["affinity"] & 0x3, 0)
        self.assertEqual(after["priority_class"], win_pin.BELOW_NORMAL_PRIORITY_CLASS)

        proc.communicate("go\n", timeout=30)

    def test_a_build_and_its_child_run_on_every_job_core(self):
        """CLAUDE.md "Sharing CPU cores": no job picks cores of its own, and none runs on Anita's."""
        _run(CORES, "cap", "14")
        script = (
            "import subprocess, sys; sys.path.insert(0, sys.argv[1]); import win_pin; "
            "sys.stdin.readline(); win_pin.pin_self(); win_pin.tie(); "
            "print(win_pin.query_process()['affinity'], flush=True); "
            "subprocess.run([sys.executable, sys.argv[1] + '/win_pin.py', '--query', '--json'], stdout=sys.stdout, creationflags=0x08000000)"
        )
        build = subprocess.Popen([sys.executable, "-c", "import os; print(os.getpid(), flush=True); " + script, str(WIN_PIN.parent)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, creationflags=NO_WINDOW)
        self.addCleanup(lambda: build.kill() if build.poll() is None else None)
        pid = int(build.stdout.readline())
        everything = win_pin.query_process(pid)["system_affinity"]
        _set_affinity(pid, everything)      # this test may itself run on fewer
        own, child = build.communicate("go\n", timeout=30)[0].splitlines()
        want = sum(1 << c for c in win_pin.cores.job_cores(14, everything.bit_length()))
        self.assertEqual((int(own), json.loads(child)["affinity"]), (want, want))
        self.assertEqual(want & 0x3, 0)

    def test_start_hidden_pins_detached_cmd_and_child(self):
        with tempfile.TemporaryDirectory(prefix="tw-start-hidden-") as tmp:
            tmp_path = Path(tmp)
            out_json = tmp_path / "query.json"
            job_cmd = tmp_path / "job.cmd"
            job_cmd.write_text(
                f'@echo off\r\n"{sys.executable}" "{WIN_PIN}" --query --json > "{out_json}"\r\n',
                encoding="ascii",
            )
            r = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(START_HIDDEN),
                    str(job_cmd),
                    "-NoChildren",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=NO_WINDOW,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            m = re.search(r"pid\s+(\d+)\s+rc\s+(\d+)", r.stdout)
            self.assertIsNotNone(m, f"unexpected start_hidden output: {r.stdout!r}")
            pid, rc = int(m.group(1)), int(m.group(2))
            self.assertEqual(rc, 0, f"WMI Create failed: {r.stdout!r}")
            _wait_pid(pid, timeout_ms=30000)

            self.assertTrue(out_json.exists(), "detached .cmd did not write query.json")
            q = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIsNotNone(q.get("affinity"), q)
            self.assertGreater(q["affinity"], 0)
            self.assertEqual(q["affinity"] & 0x3, 0, f"reserved cores 0-1 not clear: {q}")
            self.assertEqual(q["priority_class"], win_pin.BELOW_NORMAL_PRIORITY_CLASS, q)
            self.assertEqual(q["io_priority"], win_pin.IO_PRIORITY_VERY_LOW, q)

    def test_powershell_scripts_parse(self):
        for script in (START_HIDDEN, BENCH_HOLD):
            r = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"[void][ScriptBlock]::Create((Get-Content -Raw -LiteralPath '{script}'))",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=NO_WINDOW,
            )
            self.assertEqual(r.returncode, 0, f"{script.name} parse failed: {r.stderr}")


@unittest.skipUnless(sys.platform == "win32", "Windows jobs")
class TieTest(unittest.TestCase):
    def _sleeper_of(self, calls, end):
        """The pid of a 15 s sleeper started after `calls` by a hidden Python that has then ended."""
        script = (
            "import subprocess, sys; sys.path.insert(0, sys.argv[1]); import win_pin; "
            f"{calls}; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'], creationflags=0x08000000); "
            "print(p.pid, flush=True); sys.stdin.readline(); sys.exit(7)"
        )
        proc = subprocess.Popen([sys.executable, "-c", script, str(WIN_PIN.parent)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True, creationflags=NO_WINDOW)
        pid = int(proc.stdout.readline())
        with self.assertRaises(TimeoutError):
            _wait_pid(pid, timeout_ms=0)
        if end == "kill":
            proc.kill()
            proc.communicate(timeout=10)
        else:
            proc.communicate("go\n", timeout=10)
            self.assertEqual(proc.returncode, 7)
        return pid

    def test_tied_child_ends_with_its_parent(self):
        for calls in ("win_pin.tie()", "win_pin.tie(); win_pin.untie(); win_pin.tie()"):
            for end in ("kill", "exit"):
                with self.subTest(calls=calls, end=end):
                    _wait_pid(self._sleeper_of(calls, end), timeout_ms=2000)

    def test_child_started_after_untie_outlives_its_parent(self):
        pid = self._sleeper_of("win_pin.tie(); win_pin.untie()", "exit")
        with self.assertRaises(TimeoutError):
            _wait_pid(pid, timeout_ms=2000)
        os.kill(pid, signal.SIGTERM)  # known alive here, so the pid is still the sleeper's
        _wait_pid(pid, timeout_ms=2000)


if __name__ == "__main__":
    unittest.main()
