# Agent target 3 / hard floor 1 / allow-fewer: patch for .claude/hooks/orchestrator.py (Anita 12-03)

Workers can't edit `.claude/`; the orchestrator applies this in the main tree after the `tasks.py` change lands.

In `floor_block`, replace lines 246-254 (from `free = None if n < tasks.MIN_AGENTS ...` through the `reason = (...)`
of the start branch) with:

```python
    free = None if n < tasks.MIN_AGENTS else tasks.free_cores(str(MAPS))[1]
    allowed = n >= tasks.MIN_AGENTS and bool(tasks.active_allow_fewer(r=r))
    state = STATE_DIR / f"{sid}.floor.json"
    if n < tasks.TARGET_AGENTS and not allowed:
        top = upnext[0] if upnext else None
        sig = f"floor:{top}:{n}"
        start = (f"Start {top} ({titles.get(top, '')}) from Up next now: tasks.py launch, then Agent (docs/orchestrator.md)"
                 if top else "Put a ready in-scope task in Up next and start it (tasks.py upnext add, tasks.py launch)")
        reason = (f"Only {n} agents run on the board (hard floor {tasks.MIN_AGENTS}, no bypass). {start}."
                  if n < tasks.MIN_AGENTS else
                  f"Only {n} agents run on the board (target {tasks.TARGET_AGENTS}). {start}, or if fewer is genuinely "
                  'right say why: tasks.py allow-fewer "<reason>" (clears on launch/release or at '
                  f"{tasks.TARGET_AGENTS} agents).")
    elif tasks.wants_start(n, free, allowed) and upnext:
        top = upnext[0]
        sig = f"start:{top}:{n}"
        reason = (f"{free} cores are free and only {n} agents run. Start {top} ({titles.get(top, '')}) from Up next now: "
                  "tasks.py launch, then Agent (docs/orchestrator.md).")
```

The `elif len(upnext) < tasks.UPNEXT_MIN:` branch and everything after it stay as they are. Below target the block no
longer needs a startable Up next task (that is the point of the target); the existing FLOOR_BLOCKS valve still lets an
unmeetable floor through with a systemMessage to Anita. The `elif tasks.wants_start(n, free, allowed)` branch stays
quiet while a reason stands: `wants_start` gates its spare-cores clause on `not allowed` too (Neon audit 12-03), since
with 1-2 agents more than SPARE_CORES cores are nearly always free and the spare-cores ask would override the reason.

Docstring lines 229-230 of `floor_block` become:

```
      - unless a tasks.py allow-fewer reason stands (never below MIN_AGENTS): fewer than TARGET_AGENTS board agents:
        start the top of Up next, or fill it; or more than SPARE_CORES cores free under MAX_AGENTS: start the top one;
```

and the module docstring line 5 `turn when tasks.wants_start (under MIN_AGENTS agents, ...` reads
`turn when tasks.wants_start (under MIN_AGENTS agents; else, without an allow-fewer reason, under TARGET_AGENTS or spare cores under MAX_AGENTS) and Up next has a`.

`trainworld/board/watch.py` `idle_line` already passes `tasks.active_allow_fewer(r=r)` to `wants_start` in this tree,
so the board's idle nudge follows the same rule.
