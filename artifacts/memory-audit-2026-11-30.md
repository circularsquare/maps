# Memory and CLAUDE.md audit, 2026-11-30

Read-only audit. Nothing was changed. Memory files named below are in
C:\Users\anita\.claude\projects\c--Users-anita-projects-maps\memory\ ; project paths are under
C:\Users\anita\projects\ .

## Verdict

In fair shape, with some clutter. No memory holds a secret, and paths hold up: of about 650 file and folder references
in the memories, the only local files I couldn't find are three old build products (asiadivspec.png in
reference_asia1m_coastline, subdist_pc11_pop_area_key.csv in project_helper1m, combined.pmtiles in project_canadadots,
where na_combined_1per100.pmtiles is what exists). The newest files (maps/CLAUDE.md, the trainworld docs, the skills)
follow "rules live once" well. The clutter comes from four things:

- **Two rule changes left old copies behind.** When the global file switched to "run long jobs yourself", three
  memories (koreariders, noritetsu, londonriders) and celia/CLAUDE.md kept citing the old "hand off anything over ~3
  minutes" rule; the londonriders one now says the opposite of the global rule. When motion was allowed again on
  2026-10-29, three files kept "no transitions".
- **Project memories grew into diaries.** religiondots (34k chars), cityhistory (21k) and noritetsu (20k) restate their
  own spec, README or sources files, and say so themselves.
- **Some project rules live only in memory**, where the agents building that project may never look: religiondots'
  supervisor duties and palette checks, helper1m's accuracy target, the flights backfill workflow. Two of these
  (dont_screenshot_a_colour_change, religiondots_palette_checks) can't be reached from the index at all.
- **A few contradictions**, listed under Fix: the maps venv (two memories say it's broken; it imports geopandas fine
  today), Temp scratch cleanup, how to serve a pmtiles map, the agent count in orchestrator.md, and the flights status.

How much would go: 21 of 128 index lines, about 17% of MEMORY.md, so about 650 tokens off every maps session
(32 lines with the two optional hubs). About 31 of 188 memory files would be deleted or folded into others. The big
project memories would shrink from about 170k chars to about 20k, but those are read only when opened, so that is
about accuracy, not per-session cost.

## Always-loaded files

Tokens are roughly chars / 4.

| File | Loaded in | Now | After |
|---|---|---|---|
| MEMORY.md (maps memory index) | every maps session | 15,524 chars, 128 lines (about 3.9k tokens) | 12,905 chars, 107 lines (about 3.2k); 11,644 chars, 96 lines with both optional hubs |
| C:\Users\anita\.claude\CLAUDE.md (global) | every session, every project | 15,683 chars (about 3.9k tokens) | about 16,000 if the three suggested lines go in; no cuts proposed |
| C:\Users\anita\projects\maps\CLAUDE.md | every maps session | 3,010 chars | unchanged |
| C:\Users\anita\projects\maps\trainworld\CLAUDE.md | trainworld sessions and agents | 21,404 chars (about 5.4k tokens) | unchanged: dense, edited today, and it points at the global rules rather than copying them |

The longest index line now is 198 chars; after the trims none is over 151. In the global file, "Final messages"
(4.4k chars) and "User-facing text" (4.5k) are over half its weight; both are used constantly, so I'm not suggesting
cuts there.

## Proposed changes

Counts are rows; some rows cover several files.

### Delete (9 rows)

Restated in a project file, or made obsolete by a later rule. Inbound links get repointed.

| File | Why |
|---|---|
| feedback_koreariders_run_freely.md | Its premise ("her global rule is to hand off anything over ~3 minutes") is gone: the global file now says "Run long jobs yourself". The note that build.py and solve.py write different files is already in the koreariders README. |
| feedback_noritetsu_run_freely.md | Same: it "overrides the global ask-if-over-3-minutes rule", which no longer exists. Nothing else in it. |
| feedback_londonriders_build.md | Says "build.py is the slow one, still hand that off", the opposite of the global "Run long jobs yourself"; its premise ("defer commands over 1 min") is gone. Fix the one link from project_flights_holes. |
| feedback_religiondots_run_freely.md | Its own text says the global file now says the same; religiondots/AGENT_BRIEF.md ("run anything you estimate under ~3 hours yourself") and COMMANDS.txt ("--countries REPLACES the archive") hold the rest. Fix 3 links. |
| feedback_publish_needs_text_ack.md | Step 5 of the maps publish skill ("Her OK on new player text") and trainworld/CLAUDE.md "Player text" carry it, including the board-review exception. |
| feedback_for_you_trim.md | Already in .claude/commands/rd-super.md (no colour-distinguishability asks, note wording is not hers). Fix 2 links. |
| feedback_religiondots_settle_tiny_outlines.md | Already in rd-super.md ("none for tiny-territory outline nits"). Fix 2 links. |
| project_local_serve.md | Restates maps/CLAUDE.md "Serving maps locally". Its one extra fact (noritetsu rides saved on 8767 need Export/Import to show on 8800) moves into project_noritetsu. |
| reference_aws_friend_account.md | maps/CLAUDE.md "AWS" already says the friend's account is retired (2026-11-24) and AWS means profile anita-own; trainworld/docs/aws.md has the rest. No links point at it. |

### Merge (8 rows)

Several files on one subject become one.

| File | Why |
|---|---|
| feedback_cap_cpu.md, reference_scipy_eats_all_cores.md | cap_cpu mostly restates maps/CLAUDE.md "Sharing CPU cores". Keep its two extras (BLAS caps as an env prefix; check other sessions' python processes before blaming your job) inside the scipy memory, renamed to cover both. Fix 4 links. |
| feedback_label_voice.md, feedback_panel_prose_voice.md | The global "User-facing text" section (added later) now covers most of both: plain words, no em dashes, name the specific thing, AI rhythm. Keep one "Map text voice" memory with only the map-specific parts: no loaded verbs, at most one number per line, k/M not ",000", few subtitles, no "we", give the number not its complement. |
| feedback_question_rules_and_ping.md, feedback_fewer_hard_rules.md, feedback_dont_reask_answered.md | Three short notes on the same subject (how to treat her rules and questions): question a rule that isn't helping, write lessons as suggestions, don't re-ask what she answered. One file, one index line. |
| project_asia1m_weblayers.md, project_asia1m_regionnaming.md, reference_asia1m_coastline.md | One project split three ways. asia1m has no README of its own (only naming/README.md), so one asia1m memory with three short sections. |
| project_japanrailposter.md, project_posters.md | posters/NOTES.md "## japanrail" is the record for both. Keep the one open item (the Japanese copy in compose.py needs a native read) as a line in project_posters. |
| feedback_unspecified_is_fine.md, feedback_split_unspecified_for_borders.md | The second says it "refines" the first; both are religiondots method calls (spec section 2.7a). One file. Neither has an index line today, so this only tidies links. |
| new hub_dotmap_method.md (optional) | Optional. Ten index lines are dot-map method calls (spatial carry, legend is the palette, stable palettes, unsourced breakdowns, proxies, children, granularity floor, Kontur floor, island snap, build hotspots). One hub line, like the China and Korea hubs, saves 9 index lines. Cost: each is one hop further away. |
| reference_india_census_geo.md, reference_india_census_wards.md, reference_split_unit_without_wards.md (optional) | Optional. Three index lines about India 2011 census data and splitting units; one "India census" hub line would do, the same shape as the China hub. |

### Move to a project file (13 rows)

The rule or record belongs where agents working on that project will read it. The memory becomes a short pointer or goes.

| File | Why |
|---|---|
| feedback_languagedots_rebuild_and_calls.md | Its two main rules are already the last two bullets of languagedots/CLAUDE.md ("Run the rebuild yourself", "Judgement calls on sources are ours"). One sentence is not: "still ask about colours she has opinions on, shared-taxonomy changes with wide effects, and anything ethical". Add that to the same bullet, then delete the memory. |
| feedback_rd_super_duties.md | Into .claude/commands/rd-super.md, which does not have it yet (write a handoff before context runs out; a destructive edit pauses every agent). Fix 5 links. |
| feedback_religiondots_public_notes_short.md | Into religiondots/CLAUDE.md "Before writing any user-facing text" (one bullet: when unsure, cut). rd-super.md already says not to raise note wording. |
| feedback_dont_screenshot_a_colour_change.md, reference_religiondots_palette_checks.md | Both are orphans: nothing in the index or any hub reaches them. Into religiondots/CLAUDE.md (a colour edit is checked with check_overview.py and check_palette.py, not a screenshot; match the uppercase failure header). |
| reference_religiondots_concurrent_builds.md | Into religiondots/CLAUDE.md "Two things that bite", which already has the one-line version. Agents building countries read that file; they may never open memory. |
| reference_religiondots_disk.md | Into a religiondots doc (or keep, linked from reference_diskmap). Drop its paragraph saying Temp\claude scratch "is hers to decide about, so ask": the 2026-11-19 standing rule in feedback_delete_downloads_when_done replaced it. |
| feedback_helper1m_accuracy_target.md | Into helper1m/README.md: county figure within 10%, 2010 is context only. It is a helper1m rule that agents adding countries should see. |
| feedback_citybrowser_light_mode.md | Into citybrowser/NOTES.md (colour ramps for a light background). Its general claim that she prefers light mode is a question for her (see Questions for her). |
| project_flights_holes.md, project_flights.md | flights/CLAUDE.md is the project's own guide but lacks the backfill workflow (scan_holes, split_holes, flightsfrom paste). Move it there; project_flights becomes a 3-line pointer. |
| project_ancestrydots.md, project_canadadots.md, feedback_colors_csv_manual.md | No record file exists in maps/ancestrydots (only COMMANDS.txt), so the memories are the only record: move them into a new ancestrydots/NOTES.md, keep one pointer memory. Fix the path in the index (it says projects/ancestrydots; the folder is maps/ancestrydots). |
| project_londonriders.md, reference_nr_schedule_feed.md, reference_tfl_gtfs.md | londonriders has no README; these three memories are its only record. Move them into riders/londonriders/README.md, keep one pointer memory. |
| project_ascentshed.md | About 4.9k chars of method that ascentshed/README.md mostly lacks; the memory is the real record. Untouched since 2026-06-29: move it into the README and leave a pointer. |
| project_helper1m.md | 16.5k chars, much of it not in helper1m/README.md (per-country calls, asia1m redraw, India sources). Active project: move the leftovers into the README and the per-country `scripts/<id>/README.md` files, keep a pointer with her calls. |

### Fix (16 rows)

Wrong, stale or contradicting another file.

| File | Why |
|---|---|
| feedback_no_transitions.md | The name says the opposite of the content (motion is allowed since 2026-10-29). Rename to feedback_motion_allowed.md. feedback_data_animation_easing still says CSS state changes "stay instant", and feedback_citybrowser_light_mode says "no transitions still holds". |
| maps/isochrone/CLAUDE.md | "Working here", UI bullet: "no transitions". That rule was dropped 2026-10-29. |
| celia/CLAUDE.md | "Run it for her" bullet: "Her global rule still holds for anything likely over ~3 minutes: ask first." The global rule now says run long jobs yourself. |
| maps/chinaethnicity/CLAUDE.md | "Serve with npx serve, never python -m http.server (PMTiles needs range requests)." maps/serve.py now speaks HTTP Range and maps/CLAUDE.md says to use it; chinaethnicity is not registered in served.json. |
| project_cityhistory.md, project_elevationpop.md, project_ancestrydots.md | Each names its own server (python -m http.server 8137; its own serve.py; npx serve -p 8080, "hosted on GitHub Pages"). The one-server rule and serve.py's Range and no-store support replace these, and pmtiles go to R2 (reference_map_publishing). |
| project_liveddensity.md, project_statemetros.md, project_trackdepth.md | Each says "served at `localhost:8800/<name>/`", but none is in served.json, and serve.py answers 404 for an unlisted name. maps/CLAUDE.md says a map is removed only when she says, so drop the URL from the three memories (re-register if she wants them back). |
| reference_religiondots_disk.md | Says Temp\claude scratch "is hers to decide about, so ask rather than sweeping it". feedback_delete_downloads_when_done (2026-11-19) says delete finished sessions' scratch 2+ days old without asking. The newer rule wins. |
| dead links (6) | project_citybrowser -> reference_wdqs_gotchas (no such memory); project_japanriders -> project_tokyoriders (no memory; riders/tokyoriders exists); project_canadadots -> "Ancestry Dot Map Project" (should be project_ancestrydots); reference_ndl_access -> religiondots-project; reference_stata_cjk_labels -> reference_gated_data_last_resort (it is feedback_); feedback_religiondots_public_notes_short -> map-label-voice. |
| hyphen-style links (34) | Links like [[feedback-question-rules-and-ping]] or [[rd-super-duties]] only resolve by guessing. Rewrite them to the exact file names. |
| MEMORY.md | The index gives ancestrydots as projects/ancestrydots; the folder is maps/ancestrydots. project_noritetsu's own description (and noritetsu/HANDOFF.md "Start here") say 72 regions; data/proc holds 121 region folders, so the index's ~118 is the closer one. |
| maps/trainworld/docs/orchestrator.md | "Your own context" item 3 says "6-8 agents", "above 10 is asked first"; "How many" (her 11-29) says "aim for 4-10 agents". Make item 3 point at "How many" instead of giving its own number. |
| shonei-test/CLAUDE.md | A copy of shonei's CLAUDE.md with the old "Pushing still needs Anita's say-so". Its last commit is 2026-10-06, so nobody seems to work there; a session opened in it would get the old rule. Leave it unless the folder comes back into use. |
| transituniversalis/.claude/skills (handoff, takeover) | Older, shorter forks of the maps skills (1.9k and 3.0k chars against 6.2k and 5.9k). They will keep drifting. Low priority; decide when transituniversalis is next orchestrated. |
| paintgo/CLAUDE.md | "Write tool currently injects `</content></invoke>`..." reads like a bug in an old Claude Code version; paintgo is untouched since 2026-06-07. Check next time paintgo is opened, then drop it. |
| project_helper1m.md, project_ascentshed.md | Both say the maps venv is broken for geo work and to use C:\Python39. reference_maps_venv says it was repaired 2026-10-08, and today the venv imports geopandas 1.0.1, pyproj 3.6.1 and shapely 2.0.7. |
| maps/flights/CLAUDE.md, project_flights.md | "Status & TODO" still says "Pulling now" for Sat 05-16, Sun 05-17 and Mon 05-18. On disk, pull/ holds full pulls for 2026-05-15 (144,820 records) and 2026-05-16 (127,502); Sunday and Monday were never pulled. Rewrite the status to that. |

### Trim (10 rows)

Keep the file, cut what its project docs already hold.

| File | Why |
|---|---|
| feedback_orchestrator_models.md | The Sonnet check ("I'm on Sonnet; switch me to Opus") moves into step 7 of the takeover skill, where every new orchestrator reads it. The "Advisor trial" section it points to no longer exists (trainworld/docs/orchestrator.md "Model (11-27)" now covers it). Keep the memory as one cross-project line: no Fable agents unless she asks. |
| project_religiondots.md | 33.8k chars, the biggest memory: a diary of September country builds in which nearly every paragraph cites the sources.md or spec.md section that already holds it. Its own description says to read spec.md rather than a summary. Cut to a pointer plus the list of her calls. |
| MEMORY.md | Nine index lines run 160-198 chars, for example the delete-downloads line (198). Cut each to about 120 so the description is a recall hook, not a summary. |
| project_noritetsu.md | 19.7k chars. Its own first paragraph says spec.md, README.md and HANDOFF.md are current and to prefer them. Cut to a pointer plus her calls (light default, faint basemap labels, the noritsubushi name). |
| project_cityhistory.md | 20.6k chars against a 170k spec.md. Pointer plus her calls. |
| project_koreariders.md, project_seoulriders.md, project_japanriders.md | 9.3k, 6.3k and 11.0k chars; each says its README is the record. Pointer plus the calls that must not be lost (e.g. seoulriders: never caption non-Seoul-Metro lines as "how busy"). |
| project_chinaethnicity.md, project_liveddensity.md, project_languagedots.md | Each restates its NOTES.md, CLAUDE.md or spec.md. Pointer plus open questions. |
| feedback_orchestrating_subagents.md, feedback_use_idle_compute.md, feedback_next_up_outline.md | Their trainworld parts (500k cycling, thanks in your reply, rebuild queue, "What's next" after a publish) now live in trainworld/docs/orchestrator.md and the handoff and publish skills. Keep only the general rule each states, for other projects. |
| feedback_showing_files.md | Its first bullet restates the global "Final messages". It also disagrees with shonei/CLAUDE.md about SendUserFile (see the global suggestions). |
| MEMORY.md (vague lines) | Two index titles don't say what they are about: "Children in or out" (religion counts) and "Map game play counts" (City Circles and Guess the City). Rename so they come up when those subjects do. |

## Her global CLAUDE.md: suggestions only

These are ideas for her to take or leave; nothing here was edited.

1. **Add celia to the commit exceptions.** "Git commits and pushes" lists shonei, shonei-server and the trainworld,
   isochrone and transituniversalis orchestrators. celia/CLAUDE.md records her OK on 2026-10-25 ("yes, orchestrator may
   commit celia work"), so the two files disagree for celia sessions.
2. **One line saying todo.txt and TODO.md files are hers.** Every project CLAUDE.md repeats it, and a memory
   (feedback_todo_files_are_hers) carries it too. One global line would let the memory go. celia's "Added by agents"
   heading stays a project exception.
3. **One line on how to show her an image.** Today there are two versions: the maps memory says send images with
   SendUserFile when she is on remote control, and shonei/CLAUDE.md says SendUserFile arrives as nothing in the VS Code
   panel and opens images with `code -r <path>` instead. Both may be right for their setting; one global line saying
   which to use when would let both shrink.
4. **Optional, small:** the two extras in feedback_shell_prompt_friction (switch to PowerShell when the Bash check blocks
   a script; never pipe the invocation) could join "Keep Bash commands auto-approvable", and feedback_requery_pid_before_stop
   (look up and stop a PID in one command) could join "Closing windows / killing processes". One sentence each; both
   memories could then go.

The "Long-running commands" section needs no change; it is the rule the stale memories missed.

## Noticed, no change proposed

- **Hubs.** The five hubs (China census, data access, MapLibre, Korean rail, religion sources) are current: every link
  resolves and nothing in them contradicts a later memory. Two more clusters could become hubs if the index should be
  shorter still: India census (an optional row above) and PDF and Excel extraction (pdf_table_geometry,
  pdf_truncated_at_source, openpyxl_stylesheet).
- **GEMINI.md** (maps root) matches current rules. trainworld/docs/orchestrator.md starts no Gemini code agents unless
  she asks and uses Gemini for reviews; GEMINI.md covers any Gemini session she starts herself, with the same worktree,
  commit and core rules.
- C:\Users\anita\projects\shonei\CLAUDE.md is 59k chars (about 15k tokens) loaded in every shonei session, the heaviest
  file by far; shonei-server's is 34k. They were outside this audit's depth and would be worth their own pass in a
  shonei session.
- transituniversalis/.snap/CLAUDE.md is a serving snapshot, like .tw-snap; not audited.
- The other memory folders (graffiti, paintgo, shonei, unfog, website) are each under 2k chars; three more are empty.

## What I read

- **Whole:** MEMORY.md; all 52 feedback memories; the 5 hubs; every project memory under 3.4k chars; 10 reference
  memories (aws_friend_account, scipy_eats_all_cores, the three religiondots ones, tfl_gtfs, asia1m_coastline,
  concurrent_sessions, jsonbin_retired, websearch_session_cap); the global CLAUDE.md; maps, trainworld, religiondots,
  languagedots, chinaethnicity, website, graffiti and paintgo CLAUDE.md; GEMINI.md; the takeover skill.
- **In part:** the 16 big project memories (start and end read; every code reference checked against the project's
  own docs); trainworld/docs/orchestrator.md (lines 1-118 read, the rest searched); the handoff and publish skills,
  rd-super.md, and the isochrone, celia, flights, transituniversalis and shonei CLAUDE.md files (headings plus searches
  for overlap with the global and memory rules).
- **Descriptions, links and paths only:** the other 87 reference memories. "No finding" there means nothing stood out
  in those checks, not that every line was read.

## Questions for her

- Apply these? I'd do all of them, including the moves into project files (they touch religiondots/CLAUDE.md,
  .claude/commands/rd-super.md, helper1m/README.md, languagedots/CLAUDE.md, flights/CLAUDE.md and the takeover skill,
  and add ancestrydots/NOTES.md and riders/londonriders/README.md). Both hubs are optional; I'd do the dot-map one, which
  has the same shape as the China and Korea hubs, and leave India for later.
- Dark or light for a new map? feedback_map_ui_style says the house style is nycriders' dark panels;
  feedback_citybrowser_light_mode says she prefers light mode generally, and noritetsu went light by default on 2026-10-04.
- The canadadots memory has said since July that two R2 uploads are pending (overwrite the US dots_all_1per100.pmtiles,
  add na_combined_1per100.pmtiles). Were they done?
- Which of the four global CLAUDE.md suggestions to take.
