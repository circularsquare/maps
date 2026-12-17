# T-6668 landing 2: held-saves diagnosis (d6668, 12-17)

Premise tested: every held-save difference on the beta saves is a line the update retry used to repair, now stopped;
anything else (boblovespi L34, Sao Paulo L3, rail loss) would be a fault in the tree.

Evidence (records and code only: held-saves runs are refused during diagnosis, no Rust test covers real saves):
- **L34 "TX" (boblovespi 489/506/511 and copies), L3 "Yellow Line" (Sao Paulo 925), L5 "AX" (boblovespi 511).**
  The T-6705 landing's verdict (held-saves/verdicts/bc0359c0...-948516...json) has the exact mirror image:
  L34 "length 92886.5 -> 58800.4 m, old run 0 33555 m off", L3 "15172.9 -> 12473.3 m, old run 0 2716 m off",
  L5 "old run 1 2196 m off", pinned 12-17 03:43 as `--lines` with why "T-6705: lines stop running far past their last
  stop". notes/T-6705.md: TX turned 17.45 km past Norfolk St before T-6705, and its relay laid a crossover 163.2 m out.
  The tree's numbers and leaving points are identical to the pre-T-6705 route. So the tree loads the route the save
  holds: master's far-end relay ran on these level 80-93 saves only because held-saves sets the update flag; the tree
  gates it to level <= 73. No mend is half done and no turnback is lost. **Expected by the plan** (its done command
  names exactly these lines).
- **Stop counts are unchanged** (verdict `route.stops`: L34 23 = 23, L3 12 = 12, L5 22), so all three are approvable
  with `--pin`. The brief's "changed stop count" is wrong.
- **What actually blocked the finish:** `approveFailures` (held-saves.mjs) throws "Only stopped lines or running lines
  with unchanged stop counts can be approved" on any failure without a line id, and the first entry in the verdict is
  "sao-paulo-day-925: lost 149 m of rail". Rail-loss entries have no approval path at all (`pin --rail` only fills
  missing totals).
- **Rail loss (Sao Paulo 149 m, boblovespi 489 x4 58.1 m, Shanghai day-8 x2 316.9 m).** The reference rail totals were
  pinned 12-16 (wasm a1e25d5226, T-6719) with `set_load_older_update(true)`, so they include the crossovers the
  update retry's free mend laid (`mend_old_cycles` with the `retry` list -> `mend_one` -> `try_turns`, plus their
  joins). In the tree, for levels above 73, load can only lay less: the diff drops the retry term and gates the relay;
  mend and relay only lay track or roll back, nothing deletes saved track. The loss shows exactly on saves with newly
  stopped lines (SP L12/L29, boblovespi-489 L5, Shanghai L11/L13/L19/L20) and not on boblovespi-511, whose L5 still runs.
  58.1 m is one automatic crossover at 4 m spacing (AUTO_XO_V, T-5462): the one the retry laid to mend boblovespi-489
  L5. Relay crossovers from T-6705 are not in the 12-16 total, so they cannot show as loss. **Expected by the plan**,
  not save track. Not proven per crossover for SP and Shanghai (no run allowed); the mechanism has no other source.

Fault: none in the tree. The gap is in the landing tool: a rail loss on a held save cannot be approved.

Next: give agent-tree finish / held-saves an approval for a rail loss on named saves (`--rail <save>` with `--why`, recording the tree's total), then land with `--pin` for L34 (boblovespi 489, 489 (1), 489 (2), 506, 511), L3 (Sao Paulo), L5 (boblovespi 511) and `--stopped` for the stopped lines.
