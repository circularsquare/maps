# Trees waiting to land (landing agent, 12-30 11:00)

How: docs/orchestrator/landing.md. Conflicts in `changelog/next.json` settle by themselves in `agent-tree.mjs rebase`.

**Stack for a round**: `agent-tree.mjs new stackN <a commit older than master>`, `git apply --3way` each tree's own diff without `changelog/`, `agent-tree.mjs rebase stackN`
(commits it, but only when master has moved past the start), a compile, typecheck and gates. The full Rust run goes to cloud builder A on that exact commit (an ordinary push to `claude/round-<date>-<n>`,
a new name for each push) or to GitHub (`tw/stackN`, at most 20 runs a New York day; plan with 19). Here: WASM, app tests, edit-work big and typical, held saves (`checks/held-saves.mjs --landing`). At most four sim trees.
- edit-work refuses a stack whose app/ or sim/ base is older than master's: rebase it first (the WASM stays valid while sim/ is the same).
- Look at `handoff.py status` for a live run before rebasing a tree. A note's `## Deletes` list needs a `symbols:`, `files:` or `net lines:` line, or `finish` refuses the tree. It also reads the newest report's "Fate:": anything but done refuses `--task` (land with `--left`, never both for one task).
- `finish` can't read a cloud pass yet (task filed). A landing skips the full run when a newer sim/ is on master, so sim changes land together in one `finish`, which then makes one full run here.
- GitHub's runs on 12-30: 19 of 19 used. None more today.
- **Changelog ids**: a tree whose own items carry c-numbers loses those master has used by then. After its rebase, give them ids of their own (`t8232-1`) and put master's back; `finish` prints how many it parked. `--change fix` needs `"fix": true` on its item, feature `false`.
- A new Rust test needs the doc section it checks in the comment above it, or the gates refuse the tree. A fixed `*_LEVEL` must be the tree's own level (T-8432); master is at 133.
- A demand change's figures go with `--market` and the save's own zones, equal to the byte unless the plan says otherwise.
- A joint tree goes with `remove` once all in it is on master: `rebase` it first, or its older base makes it look unlanded.

## Landing now

World data's big run goes on (`bigrun-2`): sim/ and app/ land freely, but nothing touches `pipeline/*.py` outside `real*.py`, nor realauto.json, without its word.

- **Joint round of four**, in this order: t8420m (T-8419 and T-8420, from claude/t-8420), t8435, t8183b (`--left`: crossing marks and cable towers are T-8408, nothing else), t8443. Cloud A passed the whole suite on 6e34974a3, which is what master's sim/ becomes (10cb5226b). Running here on stack143: WASM, app tests, held saves, edit-work; t8435's figures on the big save in stack140.
  t8183b's conflict in docs/ui-map.md is settled in its tree. When t8443 is in, the track lead gets its pictures.

## Next

- **claude/t-8405** (buses' side in real networks, review PASS), once cloud B has merged master (LineInspector.tsx needs `rightHand.value` in the new runSide call).
- **t8314** (sim, app, a save level that counts up by itself): in its Opus reviews; cloud A runs its suite on 0654298c0.
- **t7193m** (T-7193, `--rules-ok a-2026-12-30-13`, level 134, item t7193-1): its agent mends the hover cost at busy stops (+36% on the big player save) in that tree. The cost is `outer_plat_ops`: two full searches for each slower line on every edit.
- **claude/t-8414**: don't land it. The new plan of T-8438 replaces it.
- **T-4248** is worked on in t4248b; tree t4248 stays as it is.

## Not landing

- **T-8290** (closed 12-30: 12 of 340 close pairs came apart, too little for its code).
- **T-8163** (Anita, 12-28: a waypoint goes where you click).

## Later

- worker_allowlist.py still names convert_legacy_saves.mjs, which T-8423 deleted. Harmless.
- trainworld/CLAUDE.md: one line of T-8434 waits for Anita.
- Never remove: t5900, round-bench (the kept trees and why: notes/tree-review.md). `finish` removes a tree when it closes, so landing one of these needs `--keep-tree`.
