# T-6255: a "keep this freeze" mark

Her 12-11 ~23:20: "yeah lets add 'keep this freeze' mark".

## Why

A release builds on one freeze and deploy refuses it once rotated out (`freeze.rotated`: all but the newest KEEP = 3 and
the newest publishable one). So from build to `--verify` the world data orchestrator held every new freeze: no world
runs, joins or queue jobs that freeze (12-11: the v0.5 beta on 20261211-152850 held the queue for hours; one Okinawa
rebuild was the most that could run). The fault is that rotation can't know a release depends on a freeze.

## The simplest model

The mark lives in the freeze's own `manifest.json`, as `kept: {"why": "<text>", "since": "<iso time>"}`. Stored once,
with the thing it marks, so it goes when the freeze goes and nothing has to be kept in sync.

- `freeze.rotated(fs)` also skips every freeze whose manifest has `kept`.
- `freeze.py keep <stamp> "<why>"` sets it (refuses a missing stamp or an empty why). `freeze.py keep <stamp> --off`
  clears it. The manifest is rewritten atomically (temp file and os.replace, as the rest of the file writes);
  `manifest.json` is not in its own `files` list, so `check` is not affected. No lock: rotation reads manifests
  inside `freeze()`, and the race is a keep landing in the same second as a freeze's rotation.
- `freeze.py list` shows `kept: <why>` on a kept freeze.
- No cap on kept freezes: each is hard links (no space). `list` shows them, and the publish skill clears its own.

## Docs

- freeze.py's top: the new command, and the rotation sentence.
- docs/world-run.md "Freeze": "the newest three kept, and the newest publishable one, and any marked kept".
- `.claude/skills/publish/SKILL.md`, the "Build the newest publishable freeze" line: mark it kept with
  `freeze.py keep <stamp> "<version>"` before `freeze.py build`, clear it with `--off` once `--verify` passes.
- docs/orchestrator-world.md: drop any rule that holds freezes during a release, if one is written there.

## Done when

- A unit test: four freezes, the oldest kept, `rotated` removes none of the kept; clearing it lets it rotate.
- `freeze.py keep` on a real stamp shows in `list`, then `--off` clears it (the orchestrator runs this on
  20261211-152850 after landing, then lifts the queue hold).
