"""Unit tests for tools/ops/restart_serve.py and tools/ops/serve-8800.cmd (T-6084).

Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/test_restart_serve.py
"""
import json
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
OPS = TOOLS / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

import restart_serve  # noqa: E402


class _FakeResp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class RestartServeTest(unittest.TestCase):
    def test_restart_serve_compiles_and_paths_exist(self):
        with tempfile.TemporaryDirectory(prefix="tw-restart-serve-") as tmp:
            pyc = Path(tmp) / "restart_serve.pyc"
            py_compile.compile(str(OPS / "restart_serve.py"), cfile=str(pyc), doraise=True)
            self.assertTrue(pyc.exists())
        self.assertTrue(restart_serve.START_HIDDEN.is_file(), restart_serve.START_HIDDEN)
        self.assertTrue(restart_serve.SERVE_CMD.is_file(), restart_serve.SERVE_CMD)

    def test_serve_cmd_uses_main_tree_and_appends_log(self):
        text = restart_serve.SERVE_CMD.read_text(encoding="utf-8")
        self.assertIn(r'C:\Users\anita\projects\maps', text)
        self.assertIn(r'artifacts\trainworld\ops', text)
        self.assertIn(r'serve-8800.log" 2>&1', text)
        self.assertIn(">>", text)
        self.assertIn(r'"%MAPS%\venv\Scripts\python.exe" serve.py', text)
        # Command line launched by cmd.exe (redirection stripped) must still match serve_pids()'s filter.
        m = re.search(r'("%MAPS%\\venv\\Scripts\\python\.exe"\s+serve\.py)', text)
        self.assertIsNotNone(m)
        self.assertRegex(m.group(1), re.compile(r'"?[^"\s]*python(?:\.exe)?"?\s+serve\.py', re.I))

    def test_serve_pids_matches_only_bare_serve_py(self):
        rows = [
            {"ProcessId": 101, "CommandLine": r'"C:\Python39\python.exe" serve.py'},
            {"ProcessId": 102, "CommandLine": "python serve.py"},
            {"ProcessId": 103, "CommandLine": r'"C:\Python39\python.exe" serve.py --port 8801'},
            {"ProcessId": 104, "CommandLine": r'"C:\Users\anita\projects\maps\venv\Scripts\python.exe" trainworld/tools/watch.py'},
            {"ProcessId": 105, "CommandLine": None},
        ]
        fake_run = subprocess.CompletedProcess([], 0, stdout=json.dumps(rows), stderr="")
        with mock.patch.object(restart_serve.subprocess, "run", return_value=fake_run) as run:
            self.assertEqual(restart_serve.serve_pids(), [101, 102])
        self.assertIn("New-Object Text.UTF8Encoding $false", run.call_args.args[0][-1])
        self.assertEqual(run.call_args.kwargs.get("encoding"), "utf-8")

    def test_main_uses_start_hidden_never_popen(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if cmd[0] == "powershell" and "-Command" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"ProcessId": 4242, "CommandLine": r'"C:\Python39\python.exe" serve.py'}), stderr="")
            if cmd[0] == "taskkill":
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "powershell" and "-File" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="pid 9001 rc 0\n", stderr="")
            raise AssertionError(f"unexpected subprocess.run call: {cmd}")

        with mock.patch.object(restart_serve.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(restart_serve.subprocess, "Popen") as popen, \
             mock.patch.object(restart_serve.time, "sleep"), \
             mock.patch.object(restart_serve.urllib.request, "urlopen", return_value=_FakeResp()) as urlopen:
            rc = restart_serve.main()

        self.assertEqual(rc, 0)
        popen.assert_not_called()
        urlopen.assert_called_once_with("http://localhost:8800/", timeout=2)

        kill_calls = [c for c, _ in calls if c[0] == "taskkill"]
        self.assertEqual(kill_calls, [["taskkill", "/PID", "4242", "/F"]])

        launch_calls = [(c, kw) for c, kw in calls if c[0] == "powershell" and "-File" in c]
        self.assertEqual(len(launch_calls), 1)
        cmd, kw = launch_calls[0]
        self.assertIn(str(restart_serve.START_HIDDEN), cmd)
        self.assertIn(str(restart_serve.SERVE_CMD), cmd)
        self.assertIn("-NoChildren", cmd)
        self.assertEqual(kw.get("creationflags"), restart_serve.CREATE_NO_WINDOW)

    def test_main_fails_fast_when_start_hidden_returns_nonzero_rc(self):
        def fake_run(cmd, **kwargs):
            if cmd[0] == "powershell" and "-Command" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "powershell" and "-File" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="pid 0 rc 2\n", stderr="")
            raise AssertionError(f"unexpected subprocess.run call: {cmd}")

        with mock.patch.object(restart_serve.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(restart_serve.subprocess, "Popen") as popen, \
             mock.patch.object(restart_serve.time, "sleep"), \
             mock.patch.object(restart_serve.urllib.request, "urlopen") as urlopen:
            rc = restart_serve.main()

        self.assertEqual(rc, 1)
        popen.assert_not_called()
        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
