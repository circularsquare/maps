# T-8093: text for docs/orchestrator/landing.md, waiting for Anita's OK

The first and third blocks replace lines, the fourth is new.

## 1. The landing agent's commands

Old:

    - Its only command that may commit is `agent-tree.mjs finish`: no other commit, no push, publish, 8800 rebuild or code edits.

New:

    - Its only command that may commit is `agent-tree.mjs finish`: no other commit, no publish, 8800 rebuild or code edits, and no push
      but a `tw/` branch's for the full Rust tests ("Land and archive a tree").

## 2. Full tests before the merge

Old:

    - **A change to how lines, stops or saves work runs the full Rust tests before the merge** (Anita, 12-25: "can run all the tests before merging changes to those";
      twice that night the full run failed after a merge and held up every other landing): `agent_cargo.py test --full` in the rebased tree, after
      the review. When unsure whether a change is one of these, it is. Finished changes may be stacked in one tree's run. If master's sim/ moved meanwhile, run it again.

New:

    - **A change to how lines, stops or saves work runs the full Rust tests before the merge** (Anita, 12-25: "can run all the tests before merging changes to those";
      twice that night the full run failed after a merge and held up every other landing), after the review. Once the tree has had its
      last rebase, push its branch once (`git push origin tw/<name>`), then run `agent_cargo.py test --full` in it: that waits for GitHub's run of the
      same sim/ and uses cores here only when GitHub gives no pass. After another rebase push under a new name
      (`git push origin tw/<name>:refs/heads/tw/<name>-2`), never forced. When unsure whether a change is one of these, it is. Finished changes may be stacked in one tree's run. If master's sim/ moved meanwhile, run it again.

## 3. Full tests after the landing

Old:

    - **A sim/ landing runs the full Rust tests after it is on master** (notes/T-7780.md), in its last tree, unless that exact sim/ already passed them. Tasks, reports and the board
      are done by then. On success `finish` removes the tree as usual. On failure it prints the path and keeps the tree for repairs.

New:

    - **A sim/ landing runs the full Rust tests after it is on master** (notes/T-7780.md), in its last tree, unless that exact sim/ already passed them, here or on
      GitHub: `finish` pushes master to `tw/master-tests` and waits for GitHub's run first. Tasks, reports and the board are done by then. On success `finish` removes the tree as usual. On failure it prints the path and keeps the tree for repairs.

## 4. The daily limit (new, after block 3's item)

    - **GitHub runs the full Rust tests at most 10 times a day** (New York time), counting every push of a `tw/` branch that touches sim/, refused and
      cancelled runs too. The limit is `MAX_RUNS_A_DAY` in `.github/workflows/sim-tests.yml` and changes only on Anita's word.
