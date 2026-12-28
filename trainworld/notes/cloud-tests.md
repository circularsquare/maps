# Full Rust tests, run in the cloud

Newest first. Each commit is checked out unchanged in a clone of its own. rustc 1.99.0, Linux, 4 threads, with the commands
`agent_cargo.py test --full` gives cargo: `cargo test --profile agent --lib`, and the same with `--features demand`. The script itself isn't used,
so its `cargo check` step isn't run either.

`t6565_drawn_crossover_on_running_line_owes_nothing` **passes on this machine** in every run below. It failed by its last digit on the other cloud
builder's machine, with the same rustc; I haven't looked into why.

The tests that pass without testing anything, and the ignored ones, are the same as in `T-8017-cloud-tests.md` on `origin/claude/busy-meitner-43a701`.

## tw/stack2, bd270311494e337dbba21ea4401b87fb65352673 (2026-12-28)

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| With demand | 1768 | 0 | 59 |

No failures. Plain wasn't run on its own: every plain test is also in this build (checked by name against stack1's plain build).

## tw/stack1, b58921fb9e13cae1780c8987e49ff0ddd578864b (2026-12-28)

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1433 | 0 | 42 |
| With demand | 1768 | 0 | 59 |

No failures. Both runs had finished when stack2 was asked for.

## Not run: 3948510fc772fff6b5b1df87be010f52467877bd (origin/master)

Built but not run, since stack1 replaced it. Both builds are kept for trying a failing test on master. It has the same tests by name as both stacks: the round's new
checks are inside tests that were already there.
