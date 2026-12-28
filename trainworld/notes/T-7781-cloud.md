# T-7781 in stack13: full Rust tests, run in the cloud (2026-12-28)

Commit tested: d15789a1f89de1409b3c566b93469565e04f5133 (`tw/stack13`), unchanged, in a clone of its own. It compiles. rustc 1.99.0, Linux,
4 threads: `cargo test --profile agent --lib`, and the same with `--features demand`. One run per suite.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1436 | **1** | 41 |
| With demand | 1772 | **1** | 50 |

The tests that skip are the same 22 as before, none new.

## The failure, the same one in both runs

`track::wasm::tests::route_tests::stop_tiers_follow_the_line_tool`, `route_tests.rs:158`: "click_path second station unused for E".
Expected -1, got **1**.

**On stack12 (d906bd729) it passes**, run alone in the same clone. The test's text is the same in both, so it belongs to T-7781.

**By reading, the test is out of date and the new answer is meant.** T-7781 gives the third number of `click_path` a new meaning (`wasm/click_path.rs`): 1 where the click leaves the line
without a route and no track joins the new stop to the one before or after it (`unjoined`), else -1. E is the test's station on track that joins nothing, so 1 is right by that rule.
The test's other stations before E in its list passed. Line 158 would then expect 1 for E and -1 for the rest.

The test stops at E, the last in the list. What comes after line 158 did not run: the click on E itself, the previews of taking a stop out, and a line with one stop. So another failure may hide there. Nothing was changed here.

## stack13b, with the test fixed (2026-12-28)

Commit tested: b23404e12047ade54279eb7560a70d19b0f6f67b (`tw/stack13b`: T-7781 on master with T-8103, T-8112, T-7779 and T-8089), unchanged, in
a clone of its own, the same way. One run per suite.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures. `stop_tiers_follow_the_line_tool` passes in both runs, to its end. The tests that skip are the same 22 as before, none new.
