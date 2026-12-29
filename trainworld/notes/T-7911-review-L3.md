# Reviews of T-7911 landing 3 (0b081a709 on claude/t-7911-l3), 12-29

Neon FIX 2, Astra FIX 4; full texts: artifacts/trainworld/review/t7911-l3-neon.md and t7911-l3-astra.md. Both: the model is the simplest that fits. Sent to cloud builder A at 13:35:

1. A clicked A is stored Pinned on normal lines too (t6543's expected result changes from Auto to Pinned, allowed).
2. A removed platform leaves the list, whatever is left stays chosen (onetrack.rs, platpic.rs).
3. The search without an automatic list also runs under a limit when the first search found no route and wasn't cut; a cut is no answer (cycle.rs, slot_price.rs, vias.rs, turns.rs).
4. end_turn counts every built, connected listed platform; a blueprint partner no longer stops it (turn_end.rs).
5. Conversion: no list without a Terminal; node stations with 3 or more ports keep their turning places; a blueprint second leg keeps two (exception, allowed); a real old save in the test, with a second load and an undo.
6. On exact lines the second search looks at arrivals only.

Left as is: the scan over all lines when a Terminal is switched off; two direct writes on freshly made stops.
Before it lands here: real saves (held saves, the converted ends counted per line), WASM, typecheck, app tests, a game look.
