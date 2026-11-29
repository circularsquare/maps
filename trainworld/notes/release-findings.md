# Release findings: lower findings left for the release review, one line each (task id, the line, what breaks); cleared after each publish
- T-4510: one of two timed lines released alone, or a pair timed later, averages that pair on weekends only (saves fine).
- T-4214 check (seen in T-4564): after building a route on a new India game the dev page logged "the patched rows differ from the state's: edges 2: cost".
- T-4583: packs after the first state landed unmeasured (its one perf_bench was noisy; neither harness loads a slot as the page's first state). The release perf_bench must show the map sooner and trips no more than a few seconds later, else revert.
- T-4284 stage 5: its one edit_bench (NOISY) had station off built 81 -> 203 ms and end line here 342 -> 553 ms, one sample each; the release's quiet edit_bench must show these back near their old values.
