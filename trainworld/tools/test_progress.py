import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import agent_cargo  # noqa: E402
import progress  # noqa: E402


class ProgressTests(unittest.TestCase):
    def test_live_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "output")
            end = Path(folder, "end")
            seen = []

            class Capture(io.StringIO):
                def write(self, text):
                    if text.startswith(progress.MARK + "halfway"):
                        seen.append((path.read_text(), end.exists()))
                    return super().write(text)

            code = """
import pathlib, sys, threading
print('private')
print('progress halfway', flush=True)
threading.Event().wait(2)
pathlib.Path(sys.argv[1]).touch()
"""
            with path.open("w") as log, redirect_stdout(Capture()) as output:
                result = progress.run_child([sys.executable, "-c", code, str(end)], log=log)
            self.assertEqual(result.returncode, 0)
            self.assertTrue(end.exists())
            self.assertEqual(result.stdout, "private\nprogress halfway\n")
            self.assertEqual(seen, [(result.stdout, False)])
            self.assertNotIn("private", output.getvalue())

    def test_silent_child(self):
        with redirect_stdout(io.StringIO()) as output:
            result = progress.run_child([sys.executable, "-c", "import threading; threading.Event().wait(0.85)"],
                                        every=0.5)
        self.assertEqual(result.returncode, 0)
        self.assertIn("still running", output.getvalue())

    def test_echo_replaces_what_the_log_cannot_show(self):
        data = io.BytesIO()
        code = "import sys; sys.stdout.buffer.write('built \\u2713\\n'.encode())"
        with redirect_stdout(io.TextIOWrapper(data, encoding="cp1252", newline="\n")):
            result = progress.run_child([sys.executable, "-c", code], echo=True)
            sys.stdout.flush()
            self.assertIn(b"built ?\n", data.getvalue())
        self.assertEqual(result.stdout, "built \u2713\n")

    def test_counts(self):
        parse = agent_cargo.cargo_progress()
        self.assertEqual(parse("   Compiling example"), "compiling, 1 crate")
        parse("running 3 tests")
        parse("test x ... ok")
        self.assertEqual(parse("test y ... ok"), "tests 2 of 3, 0 failed")
        self.assertEqual(parse("test z ... FAILED"), "tests 3 of 3, 1 failed")

    def test_cargo_heartbeat(self):
        code = """
import threading
print('running 3 tests')
print('test private_x ... ok')
print('test private_y ... ok', flush=True)
threading.Event().wait(0.85)
"""
        with redirect_stdout(io.StringIO()) as output:
            result = progress.run_child([sys.executable, "-c", code], parse=agent_cargo.cargo_progress(), every=0.25)
        self.assertEqual(result.returncode, 0)
        self.assertIn("tests 2 of 3, 0 failed", output.getvalue())
        self.assertNotIn("private_", output.getvalue())
