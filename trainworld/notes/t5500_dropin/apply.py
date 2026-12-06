"""T-5500 edits to files a worker tree can't write (.claude/ is denied to workers; .agents/ is outside the sparse checkout).
Run once from the maps root after the tree lands, then delete this folder:
    venv\\Scripts\\python.exe trainworld/notes/t5500_dropin/apply.py [--check]
Each patch's old text must occur exactly once (or its new text already be there); nothing is written unless every patch
of every file applies. --check says what would happen and writes nothing. test_dropin.py runs the patched files."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def maps_root():
    root = HERE.parents[2]
    return root.parent.parent if root.parent.name == ".tw-trees" else root   # from a tree: the main tree's .agents/


CLAUDE_HOOK = ".claude/hooks/orchestrator.py"
AGY_HOOK = ".agents/hooks/orchestrator_agy.py"
SKILL = ".agents/skills/orchestrate-trainworld/SKILL.md"
PUBLISH = ".claude/skills/publish/SKILL.md"

PATCHES = {
    # 3. "Landing, commits, 8800" moved to the reference doc.
    PUBLISH: [
        ("(trainworld/docs/orchestrator.md \"Landing, commits, 8800\")",
         "(trainworld/docs/orchestrator-ref.md \"Landing, commits, 8800\")"),
    ],
    # 6. Floor blocks: the same reason stays quiet for 5 minutes after it blocked (both orchestrators share floor_block).
    CLAUDE_HOOK: [
        (
            "FLOOR_WINDOW = 1800           # seconds; blocks further apart than this are not consecutive\n",
            "FLOOR_WINDOW = 1800           # seconds; blocks further apart than this are not consecutive\n"
            "FLOOR_COOLDOWN = 300          # seconds the same reason stays quiet after a block: every wakeup and subagent\n"
            "                              # notification starts a turn, and blocking each cost ~8 extra turns (T-5500)\n",
        ),
        (
            "    systemMessage to Anita, so a floor that can't be met doesn't trap the session. A cores.py that can't be read counts\n"
            "    as no spare cores.\"\"\"",
            "    systemMessage to Anita, so a floor that can't be met doesn't trap the session. The same reason is not repeated\n"
            "    within FLOOR_COOLDOWN of its last block. A cores.py that can't be read counts as no spare cores.\"\"\"",
        ),
        (
            "        st = json.loads(state.read_text())\n"
            "        if st.get(\"sig\") == sig and time.time() - st.get(\"at\", 0) < FLOOR_WINDOW:\n"
            "            count = st.get(\"count\", 0)\n",
            "        st = json.loads(state.read_text())\n"
            "        age = time.time() - st.get(\"at\", 0) if st.get(\"sig\") == sig else FLOOR_WINDOW\n"
            "        if age < FLOOR_COOLDOWN:\n"
            "            return None\n"
            "        if age < FLOOR_WINDOW:\n"
            "            count = st.get(\"count\", 0)\n",
        ),
    ],
    AGY_HOOK: [
        # 3. The allowlist from one list, its command families named in the deny reason (no hand-kept copy in the skill).
        (
            "# Narrow allowlist of ONLY BypassSandbox commands confirmed Always-Allowed in Antigravity UI (Anita 2026-12-03).\n"
            "# Anything else with BypassSandbox=true is auto-denied here before it can hang overnight on a UI modal.\n"
            "# Sandboxed commands (BypassSandbox=false) don't use this regex; ask Anita before adding new unsandboxed prefixes.\n"
            "_SHELL_CHAIN_RE = re.compile(r\"[;&|`<>]|\\$\\(\")\n"
            "_ORCH_ALLOW_RE = re.compile(\n"
            "    r\"^\\s*(?:\"\n"
            "    r\"(?:venv[/\\\\]Scripts[/\\\\]python(?:\\.exe)?|python(?:\\.exe)?)\\s+\"\n"
            "    r\"(?:\"\n"
            "    r\"trainworld[/\\\\]tools[/\\\\](?:gemini_agent|gemini_audit|claude_agent|claude_audit|claude_play|agent_cargo)\\.py\\b|\"\n"
            "    r\"\\.tw-trees[/\\\\][a-zA-Z0-9_-]+[/\\\\]trainworld[/\\\\]tools[/\\\\]agent_cargo\\.py\\b|\"\n"
            "    r\"trainworld[/\\\\]tools[/\\\\]ops[/\\\\](?:snap8800|check_resources|next_gemini_orch)\\.py\\b|\"\n"
            "    r\"trainworld[/\\\\]board[/\\\\]watch\\.py\\b\"\n"
            "    r\")|\"\n"
            "    r\"node\\s+trainworld[/\\\\]checks[/\\\\](?:agent-tree|smoke|settings-matrix)\\.mjs\\b|\"\n"
            "    r\"powershell(?:\\.exe)?\\s+(?:-NoProfile\\s+)?(?:-ExecutionPolicy\\s+Bypass\\s+)?-File\\s+trainworld[/\\\\]tools[/\\\\]ops[/\\\\](?:reserve_cores|bench_hold)\\.ps1\\b|\"\n"
            "    r\"schtasks(?:\\.exe)?\\s+/(?:Query|Change)\\s+/TN\\s+\\\"?trainworld orchestrator watchdog\\\"?(?:\\s|$)|\"\n"
            "    r\"git(?:\\.exe)?\\s+(?:-C\\s+\\S+\\s+)?(?:add|commit|rm|worktree\\s+prune)\\b\"\n"
            "    r\")\",\n"
            "    re.I,\n"
            ")\n",
            "# Narrow allowlist of ONLY BypassSandbox commands confirmed Always-Allowed in Antigravity UI (Anita 2026-12-03).\n"
            "# Anything else with BypassSandbox=true is auto-denied here before it can hang overnight on a UI modal, and the deny\n"
            "# reason names these families, so the skill keeps no copy (T-5500). Sandboxed commands (BypassSandbox=false) don't\n"
            "# use this list; ask Anita before adding new unsandboxed prefixes.\n"
            "_SHELL_CHAIN_RE = re.compile(r\"[;&|`<>]|\\$\\(\")\n"
            "_PY = r\"(?:venv[/\\\\]Scripts[/\\\\]python(?:\\.exe)?|python(?:\\.exe)?)\\s+\"\n"
            "_ORCH_ALLOW = [\n"
            "    (\"python trainworld/tools/{gemini_agent,gemini_audit,claude_agent,claude_audit,claude_play,agent_cargo}.py\",\n"
            "     _PY + r\"trainworld[/\\\\]tools[/\\\\](?:gemini_agent|gemini_audit|claude_agent|claude_audit|claude_play|agent_cargo)\\.py\\b\"),\n"
            "    (\"python .tw-trees/<tree>/trainworld/tools/agent_cargo.py\",\n"
            "     _PY + r\"\\.tw-trees[/\\\\][a-zA-Z0-9_-]+[/\\\\]trainworld[/\\\\]tools[/\\\\]agent_cargo\\.py\\b\"),\n"
            "    (\"python trainworld/tools/ops/{snap8800,check_resources,next_gemini_orch}.py\",\n"
            "     _PY + r\"trainworld[/\\\\]tools[/\\\\]ops[/\\\\](?:snap8800|check_resources|next_gemini_orch)\\.py\\b\"),\n"
            "    (\"python trainworld/board/watch.py\", _PY + r\"trainworld[/\\\\]board[/\\\\]watch\\.py\\b\"),\n"
            "    (\"node trainworld/checks/{agent-tree,smoke,settings-matrix}.mjs\",\n"
            "     r\"node\\s+trainworld[/\\\\]checks[/\\\\](?:agent-tree|smoke|settings-matrix)\\.mjs\\b\"),\n"
            "    (\"powershell [-NoProfile] [-ExecutionPolicy Bypass] -File trainworld/tools/ops/{reserve_cores,bench_hold}.ps1\",\n"
            "     r\"powershell(?:\\.exe)?\\s+(?:-NoProfile\\s+)?(?:-ExecutionPolicy\\s+Bypass\\s+)?-File\\s+trainworld[/\\\\]tools[/\\\\]ops[/\\\\]\"\n"
            "     r\"(?:reserve_cores|bench_hold)\\.ps1\\b\"),\n"
            "    ('schtasks /Query|/Change /TN \"trainworld orchestrator watchdog\"',\n"
            "     r\"schtasks(?:\\.exe)?\\s+/(?:Query|Change)\\s+/TN\\s+\\\"?trainworld orchestrator watchdog\\\"?(?:\\s|$)\"),\n"
            "    (\"git [-C <dir>] add|commit|rm|worktree prune\", r\"git(?:\\.exe)?\\s+(?:-C\\s+\\S+\\s+)?(?:add|commit|rm|worktree\\s+prune)\\b\"),\n"
            "]\n"
            "_ORCH_ALLOW_RE = re.compile(r\"^\\s*(?:\" + \"|\".join(rx for _, rx in _ORCH_ALLOW) + \")\", re.I)\n"
            "_ALLOW_TEXT = (\"Allowed unsandboxed: \" + \"; \".join(d for d, _ in _ORCH_ALLOW)\n"
            "               + \". One command per call, no ; & | ` < > or $( ). Anything else runs sandboxed (BypassSandbox false).\")\n",
        ),
        (
            "            \"reason\": \"Unsandboxed command not on the pre-approved orchestrator allowlist (auto-rejected instead of prompting Anita).\",\n",
            "            \"reason\": \"Unsandboxed command not on the pre-approved orchestrator allowlist (auto-rejected instead of prompting \"\n"
            "                      \"Anita). \" + _ALLOW_TEXT,\n",
        ),
        # 5. Thresholds: an injected 100k nudge apart from the Stop hook's forced 200k turn, fast burn at 80k measured from
        # the first reading (a takeover's reading is not burn), and one alert per tool output over BIG_CALL_CHARS.
        (
            "EARLY_AT = 200_000\n"
            "FAST_BURN_AT = 120_000\n",
            "EARLY_AT = 200_000            # the Stop hook's one early check, a whole extra turn\n"
            "NUDGE_AT = 100_000            # PreInvocation's early nudge, injected without a turn (T-5500)\n"
            "FAST_BURN_AT = 80_000\n",
        ),
        (
            "READ_GAP = 300\n"
            "POLL_GAP = 180\n",
            "READ_GAP = 300\n"
            "POLL_GAP = 180\n"
            "BIG_CALL_CHARS = 10_000       # one tool output this long is named once; handoff.py status stays under it\n",
        ),
        (
            "    r\"(?:trainworld|isochrone)[/\\\\](?:app|sim|pipeline|checks|tools)[/\\\\].+\\.(?:ts|tsx|rs|py|mjs|js|css)$\",\n",
            "    r\"(?:(?:trainworld|isochrone)[/\\\\](?:app|sim|pipeline|checks|tools)|\\.(?:claude|agents)[/\\\\]hooks)[/\\\\].+\"\n"
            "    r\"\\.(?:ts|tsx|rs|py|mjs|js|css)$\",\n",
        ),
        (
            "def _load_state(path):\n",
            "def _call_text(tc):\n"
            "    \"\"\"'<tool> <command or path>' of a transcript tool call, whose args are JSON-quoted strings.\"\"\"\n"
            "    if not isinstance(tc, dict):\n"
            "        return \"tool unknown\"\n"
            "    args = tc.get(\"args\") if isinstance(tc.get(\"args\"), dict) else {}\n"
            "    what = next((args[k] for k in (\"CommandLine\", \"Path\", \"AbsolutePath\", \"TargetFile\") if args.get(k)), \"\")\n"
            "    return f\"{tc.get('name') or '?'} {str(what).strip().strip(chr(34))[:90]}\".strip()\n"
            "\n"
            "\n"
            "def _load_state(path):\n",
        ),
        (
            "    age_min = _session_age_mins(tp)\n"
            "    rate_hr = int(tokens * 60.0 / age_min) if age_min >= 3.0 else 0\n",
            "    age_min = _session_age_mins(tp)\n"
            "    changed = False\n"
            "    if tokens and \"base_tokens\" not in st:\n"
            "        st[\"base_tokens\"], st[\"base_at\"], changed = tokens, now, True\n"
            "    grow_min = (now - float(st.get(\"base_at\") or now)) / 60.0\n"
            "    rate_hr = int((tokens - int(st.get(\"base_tokens\") or 0)) * 60.0 / grow_min) if grow_min >= 5.0 else 0\n",
        ),
        (
            "    elif tokens >= EARLY_AT and not st.get(\"early_200k\"):\n"
            "        st[\"early_200k\"] = 1\n"
            "        notes.append(\n"
            "            f\"Context is at {tokens // 1000}k tokens after {int(age_min)} min (~{rate_hr // 1000}k/hr; target 2.5-5 h/session). \"\n",
            "    elif tokens >= NUDGE_AT and not st.get(\"early_nudge\"):\n"
            "        st[\"early_nudge\"] = 1\n"
            "        notes.append(\n"
            "            f\"Context is at {tokens // 1000}k tokens after {int(age_min)} min (~{rate_hr // 1000}k/hr since the first \"\n"
            "            \"reading; target 2.5-5 h/session). \"\n",
        ),
        (
            "    elif tokens >= FAST_BURN_AT and age_min >= 5.0 and rate_hr >= FAST_BURN_RATE_PER_HR and not st.get(\"fast_burn\"):\n"
            "        st[\"fast_burn\"] = 1\n"
            "        notes.append(\n"
            "            f\"Fast context burn: {tokens // 1000}k tokens in {int(age_min)} min (~{rate_hr // 1000}k/hr, on track to miss 2.5-5 h target). \"\n",
            "    elif tokens >= FAST_BURN_AT and rate_hr >= FAST_BURN_RATE_PER_HR and not st.get(\"fast_burn\"):\n"
            "        st[\"fast_burn\"] = 1\n"
            "        notes.append(\n"
            "            f\"Fast context burn: {tokens // 1000}k tokens after {int(age_min)} min, growing ~{rate_hr // 1000}k/hr since \"\n"
            "            \"the first reading (on track to miss the 2.5-5 h target). \"\n",
        ),
        (
            "    for d in window:\n"
            "        t = d.get(\"type\") or \"\"\n"
            "        if t == \"GENERIC\":\n"
            "            content = str(d.get(\"content\") or \"\")\n"
            "            since_user_chars += len(content)\n"
            "            if _READ_CODE_RE.search(content[:400]):\n"
            "                code_read_hit = True\n",
            "    calls, k, big = [], 0, None   # a model step's tool calls; their outputs follow it in order\n"
            "    for d in window:\n"
            "        t = d.get(\"type\") or \"\"\n"
            "        if d.get(\"tool_calls\"):\n"
            "            calls, k = d[\"tool_calls\"], 0\n"
            "        elif t == \"GENERIC\":\n"
            "            content = str(d.get(\"content\") or \"\")\n"
            "            since_user_chars += len(content)\n"
            "            if _READ_CODE_RE.search(content[:400]):\n"
            "                code_read_hit = True\n"
            "            step = d.get(\"step_index\")\n"
            "            if len(content) >= BIG_CALL_CHARS and isinstance(step, int) and step > int(st.get(\"big_step\", -1)):\n"
            "                big = (len(content), step, calls[k] if k < len(calls) else None)\n"
            "            k += 1\n"
            "    if big:\n"
            "        st[\"big_step\"] = big[1]\n"
            "        notes.append(\n"
            "            f\"One tool output was ~{big[0] // 1000}k chars ({_call_text(big[2])}). Ask for less next time: \"\n"
            "            \"`handoff.py status --wake`, verdict lines, `git diff --stat`, or a `research` subagent.\"\n"
            "        )\n",
        ),
        (
            "    if not notes:\n"
            "        return {}\n"
            "    _save_state(state_path, st)\n",
            "    if notes or changed:\n"
            "        _save_state(state_path, st)\n"
            "    if not notes:\n"
            "        return {}\n",
        ),
    ],
    SKILL: [
        (
            "respect `PreInvocation` fast-burn/200k/40k nudges.",
            "respect the `PreInvocation` nudges (100k context, fast burn from 80k, 40k chars of output since her last message, "
            "one tool output over 10k chars).",
        ),
        (
            "Keep 3–10 agents running and `Up next` filled.",
            "Keep the agent count `docs/orchestrator.md` \"Current settings\" gives and `Up next` filled. An unsandboxed command "
            "off the allowlist is refused with the allowed command families in the reason.",
        ),
        (
            "- **Waking up:** Use Antigravity's `schedule` tool (e.g., every 5–10 min while workers run) to check "
            "`handoff.py status`, `reports.py list`, and `gemini_agent.py list`.",
            "- **Waking up:** Use Antigravity's `schedule` tool (e.g., every 5–10 min while workers run) to run "
            "`handoff.py status --wake` (about 10 lines: what changed, agent runs, landing, unread count). Open `reports.py "
            "list`, `gemini_agent.py list` or the full `handoff.py status` only when it shows something to act on. Sandboxed, "
            "its 8800 and process checks can say `unknown`: that is not down, so don't repair on it.",
        ),
    ],
}


def patched(text, patches):
    """text with every (old, new) applied, and the state of each: 'apply', 'done' (new already there) or 'MISSING'."""
    states = []
    for old, new in patches:
        if text.count(old) == 1:
            text, st = text.replace(old, new), "apply"
        elif old not in text and new in text:
            st = "done"
        else:
            st = "MISSING" if old not in text else f"AMBIGUOUS x{text.count(old)}"
        states.append(st)
    return text, states


def read(path):
    """(text with \\n line ends, whether the file used \\r\\n), so a patched file keeps its line ends."""
    raw = path.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw


def main(argv):
    root = maps_root()
    out, bad = {}, False
    for rel, patches in PATCHES.items():
        path = root / rel
        text, crlf = read(path)
        new, states = patched(text, patches)
        print(f"{rel}: {', '.join(states)}")
        bad |= any(s not in ("apply", "done") for s in states)
        if new != text:
            out[path] = new.replace("\n", "\r\n") if crlf else new
    if bad:
        print("not applied: a patch's text is not in its file (changed since T-5500?); nothing written")
        return 1
    if "--check" not in argv:
        for path, text in out.items():
            path.write_bytes(text.encode("utf-8"))
        print(f"wrote {len(out)} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
