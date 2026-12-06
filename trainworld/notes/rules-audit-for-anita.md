# Rules audit: what to delete, and 11 conflicts for you to decide (2026-12-06)

**How this gets applied.** Nothing has changed yet. The rules you approve here will be applied all at once at the
next orchestrator handover, so no session works from half-changed rules. After that, a new rule replaces an old
one rather than being added next to it.

**How to use this.** Below are the 47 rules I'd delete, grouped by why. Each line has an ID, where the rule is, and
one reason. Mark any you want to keep. Then pick an option for each conflict at the bottom. The full table, with all
310 rules (225 keep, 38 merge, 47 delete), is in `notes/rules-audit-2026-12-06.md`.

Files: **C** = `trainworld/CLAUDE.md`, **O** = `docs/orchestrator.md`, **R** = `docs/orchestrator-ref.md`,
**G** = `GEMINI.md`, **S** = the Gemini orchestrator skill (`.agents/skills/orchestrate-trainworld/SKILL.md`).

## Delete: a tool or hook already does it (21)

Each of these rules describes something a tool already enforces, and the tool explains itself when it refuses.

- **C41** (C:95-100) Task line and field format. `tasks.py add`/`left` write it, and `tasks.py check` flags bad lines.
- **C45** (C:107-108) Task word limits 30/60/30 and the "23 words" statistic. `tasks.py` checks the limits.
- **C51** (C:120-121) Don't edit TASKS/DECISIONS/ARCHIVE/LINES in a tree. A hook (`tree_guard.py`) refuses the edit.
- **C52** (C:121-122) Changelog items in a tree are numbered `<tree>-1`. The tool numbers them itself.
- **C59** (C:135-137) A tree is a sparse checkout, and its Rust folder is copied in. This describes the setup and asks nothing of the agent.
- **C67** (C:150-151) A core claim waits at the cap. `cores.py` already waits.
- **C77** (C:166-167) What to do at the 400k note. The hook's note gives this same instruction.
- **O15** (O:28-29) "Hooks block code edits and nudge…". The hooks say this themselves when they fire.
- **O18** (O:33-34) The Stop hook refuses to end the turn when agents should start. The hook does exactly that.
- **O43** (O:87) Workers may `git rm` within the guard. `git_rm_guard.py` enforces it, and this is a worker rule in the orchestrator's file.
- **O52** (O:100) What the watchdog watches. This describes `orch_watchdog.py` and needs no action.
- **R15** (R:26) Go above the target agent count toward the max when cores are free, and "above 10, ask first". `tasks.py` does the count (see conflict K8).
- **R20** (R:28) `upnext add` refusals and the Stop hook's reminder limits. These are tool behaviour.
- **R24** (R:34-41) The list of what a brief contains. `brief.py` writes it all.
- **R50** (R:77-83) How launch, release and finish update the board, and the quiet-agent flags. Tools do this.
- **R71** (R:141-146) The `--change` kinds and their limits. `agent-tree.mjs finish` checks them and explains a refusal.
- **R77** (R:155-157) Checks run on the rebased tree with copied WASM bindings. Tool behaviour.
- **R79** (R:159-160) Changelog items reach next.json only after landing. Tool behaviour.
- **R99** (R:208) A commit on master during a landing is safe. The landing retries by itself.
- **R108** (R:223-225) World-run gates wait for landings. Tool behaviour.
- **S07** (S:24) Answer first, repeat asks, `--change` on every finish, and the nudge limits. O13/O23 already say the first two, and tools enforce the rest.

## Delete: the same rule is written elsewhere (18)

The rule stays in the place named in each line.

- **C91** (C:193) "Breadth is the batch review's and the release's." The test budget table already sets the limit.
- **O19** (O:35-36) The core cap changes only on your word. Same as O:18.
- **O36** (O:82) The track rule precedence list. Same as C:231.
- **O40** (O:85) Invariant fixes beat target dates. Same as C:5-6.
- **O44** (O:88) One ID per landing. Same as the reference's task-filing rules.
- **O45** (O:88) `{after:}` only when the whole task waits. Same as R:13 and R:23.
- **R10** (R:18) The agent floor counts lanes. Same as O:12.
- **R32** (R:50-51) An agent past ~500k hands over to a fresh one. Same as C:165 and R:29-31.
- **R41** (R:65) Timing runs use `bench_hold.ps1`. Same as C:190-192.
- **R69** (R:137) Judge whether a task the landing leaves open is still worth doing. Same as C:113.
- **R78** (R:157-159) Resolving a rebase conflict. Same as C:137-139.
- **R85** (R:175) Publish and deploy only on your word, never overnight. Same as C:28.
- **R93** (R:191) A game restore's `--yes` needs your yes. Same as O:75.
- **G11** (G:22-23) Check git status and the board before editing. Same as C:130, which GEMINI.md already points to.
- **S03** (S:19-20) 2.5-5 h per session, orchestrate only. Same as O:23.
- **S06** (S:23) Read only the verdicts. Same as O:43.
- **S15** (S:52) Claude → Gemini switch steps. Same as O:109, which the skill itself names as the authority.
- **S16** (S:53) Gemini → Claude switch steps. Same as O:111.

## Delete: a later rule replaced it (3)

- **R11** (R:22) Run fewer track agents when landings conflict. Your 12-05 lane rule replaced it: Track core always has exactly 1 writer.
- **R97** (R:198-201) "Gemini for adversarial review only" (11-27). Your 12-05 model split replaced it (Neon writes code and player text, and reviews Claude's work).
- **R98** (R:202-204) "Gemini code agents only when she asks", using `gemini_agent.py start`. The 12-05 split replaced it, and the Gemini skill says to use `run`, not `start`.

## Delete: from one incident, or nothing to do (5)

- **C65** (C:148) "Your tests link differently from the shipped build." It's a fact already in DECISIONS, and agents don't act on it.
- **C71** (C:154-155) No `cmd /c start … /b` through Git Bash. It came from one popup incident and hasn't happened again.
- **R37** (R:56) Thank an agent when its work is done. No recorded origin, and it costs a line in every reply.
- **R101** (R:211) Snapbuild deletes the old build for about a minute after "swapped". A one-off observation with nothing to do.
- **R111** (R:229) A Rust-constants trial goes into a notes/ patch. It came from one task (T-3029).

## Conflicts that need your pick

Each conflict ends with my recommendation.

**K1. "A test never hunts" vs the invariant-fix test "covering the whole class of shapes".**
CLAUDE.md:172-173 says a test confirms one claim and never tries 20 shapes to see what breaks. orchestrator.md:84,
step 3, asks for a property test over the whole class of shapes.
(a) Keep "never hunts". The invariant test checks only the stated rule on the reported shape and its nearest cousins.
(b) Allow a generated property test only as the invariant-fix step, written after the fix, checking the stated invariant.
*Recommend (b), with a narrow wording: the test checks the invariant the worker stated. It doesn't go looking for new failures.*

**K2. The 2,000-line landing gate vs three files already over it.**
`route.rs` is 2,725 lines, `crossovers.rs` 2,842 and `capacity.rs` 2,261. The gate (orchestrator-ref.md:151-155)
refuses any landing that adds net lines to them. It says to send the work back for a simpler design, "not a mechanical split".
Another rule (orchestrator-ref.md:24-25) says a big file gets a "moves-only split" first. That one starts at ~1,500 lines.
(a) Keep the gate strict. Any feature touching these files must remove at least as many lines as it adds.
(b) File one moves-only split for each of the three files now, then apply the gate as written.
(c) Exempt the three files until the cleanup tasks (T-5476 etc.) shrink them.
*Recommend (a) during the current deletion scope, and drop the 1,500-line "moves-only split" rule so only one rule remains.*

**K3. "Delegate, don't investigate" and "read only the verdict lines" vs "watch the trend" and "diagnose why".**
orchestrator.md:26 and :43 tell the orchestrator not to dig in. orchestrator.md:89 and the retry breaker (:87) ask it to diagnose why a run failed and describe the trend.
(a) The orchestrator diagnoses from verdicts and reports only.
(b) It sends the diagnosis to a read-only subagent, which returns 10-30 lines, and the orchestrator writes the `--diagnosis` line from that.
*Recommend (b).*

**K4. Report length.**
CLAUDE.md:17 and every brief say 10-30 lines. `reports.py` holds that number, and all three agent launchers use it.
Older numbers remain elsewhere. The takeover skill (`.claude/skills/takeover/SKILL.md:44`) says `reports.py show` prints
"the first 10 lines", but it prints 30. rule-history.md:51 still says "capped at 15 lines".
*Recommend keeping 10-30 and correcting the takeover skill line and the rule-history note. Mostly settled, so this needs only your OK.*

**K5. Planned divergences: one or two?**
orchestrator.md:83 says the only planned divergence is auto-laid crossovers. `docs/track-rules.md:40` and its rows D1-D2
list two: the crossover proposer and Terminal-station scissors. Its table at :137 also counts 2.
This is **still unresolved on master** (`5579a239e`). T-5521 (track rules spec) is editing orchestrator.md now and may fix it, so check after it lands.
(a) Two divergences: orchestrator.md names both.
(b) One divergence: Terminal scissors become a normal rule or are removed.
*Recommend (a), with orchestrator.md pointing to track-rules.md's D rows instead of naming them again.*

**K6. Who claims cores for Rust builds.**
CLAUDE.md:151 says to claim by hand for Rust. `agent_cargo.py` claims its own cores, and briefs say cargo claims for itself.
*Recommend removing "Rust" from the hand-claim list (no real choice here, just your OK).*

**K7. Fable and the advisor.**
CLAUDE.md:161 says advisor only for big designs. orchestrator-ref.md:33 says briefs don't invite the advisor.
rule-history says "no Fable unless she asks". But Current settings (12-05) has Fable consulted on every architecture
question you ask and reviewing every major design.
*Recommend: Current settings wins. Drop the rule-history line, and keep "agents don't call the advisor unless the brief says so".*

**K8. Most agents at once: 8 or 10?**
orchestrator.md:33 and orchestrator-ref.md:26 say "above 10, ask first". Current settings and `tasks.py` set the max at 8.
*Recommend 8 as the only number, kept in Current settings, with "ask before going above it".*

**K9. Which model reviews what.**
orchestrator-ref.md:109 says the saves review goes to Gemini, or Sonnet as fallback. Current settings says Opus reviews Gemini's
work and Neon reviews Claude's.
*Recommend: the reviewer follows Current settings (cross-model), and the reference just says "saves review before landing".*

**K10. Three overlapping retry limits.**
- orchestrator.md:86: 2 fix/review rounds per tree, then diagnose.
- orchestrator.md:87: `tasks.py` refuses a 3rd run or more than 2 h without `--diagnosis`.
- `tasks.py` (12-06): at 6 runs or 6 h, it refuses without `--anita-ok`. No rule file mentions this limit yet.
*Recommend one rule: "`tasks.py launch` sets the retry limits. Diagnose before a 3rd run (K3)." Delete the separate 2-round rule.*

**K11. Git stash.**
orchestrator-ref.md:209-210 says to pop your own entry "by index". That can still pop someone else's entry if two agents use the stash at once.
GEMINI.md says never a bare pop.
*Recommend one wording in CLAUDE.md: stash with a unique name, apply by its SHA, and drop it by name.*
