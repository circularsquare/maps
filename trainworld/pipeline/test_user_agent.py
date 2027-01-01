"""T-8631: no script tells an outside site which project it is for. netget.UA is the line to send. Reads files only."""
import re
import unittest
from pathlib import Path

TW = Path(__file__).resolve().parents[1]
NAMES = re.compile(r"train_?s?world|anita", re.I)
# a line that sets an agent: the header, a UA constant, curl's -A or wget's -U
AGENT = re.compile(r"(?i:user-?agent|\bua\s*=(?!=))|\b(?:curl|wget)\b.*(?<![\w-])-[AU]\b")
OWN_SERVER = "asks only the game's own server"
T8634 = "T-8634 is changing it, and takes netget.UA there"
MAY_NAME = {
    "pipeline/attractions_json.py": T8634,
    "pipeline/attractions_osm.py": T8634,
    "tools/ops/feedback.py": OWN_SERVER,
    "tools/ops/latched.py": OWN_SERVER,
    "tools/ops/restore_game.py": OWN_SERVER,
    "tools/ops/save_health.py": OWN_SERVER,
}


def names_us(line):
    return bool(AGENT.search(line) and NAMES.search(line))


class UserAgent(unittest.TestCase):
    def test_no_agent_names_the_project(self):
        for line in ('headers={"user-agent": "trainworld/1"}', 'UA = "trainworld-l10n"', "ua = {'x': 'anita'}",
                     'wget --user-agent=trainworld', 'curl -A "trainsworld" url', 'wget -U train_world url'):
            self.assertTrue(names_us(line), line)
        self.assertFalse(names_us('UA = {"User-Agent": "python-requests (open data download)"}'))
        bad = []
        for folder in ("pipeline", "tools", "checks"):
            for path in (TW / folder).rglob("*"):
                name = path.relative_to(TW).as_posix()
                if path.suffix not in (".py", ".mjs", ".js", ".sh", ".ps1") or path.name.startswith("test_") \
                        or "node_modules" in path.parts or name in MAY_NAME:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                bad += [f"{name}: {line.strip()}" for line in text.splitlines() if names_us(line)]
        self.assertEqual(bad, [], "send netget.UA")


if __name__ == "__main__":
    unittest.main()
