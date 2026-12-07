# Audit: diagnosis and fix plan for China and Korea user reports on noritetsu

noritetsu (`noritetsu/` under your working folder) is a public map of every passenger rail line in the world with a ride tracker. Read `noritetsu/CLAUDE.md`, then `noritetsu/spec.md` sections 4-6 and 9, and the "Lines in pieces" parts of `noritetsu/cn_sources.md` and `noritetsu/kr_sources.md`. The page is `noritetsu/dist/index.html` (trace a trip: startTrace/traceAdd/traceLegs around line 6093; junctionRoute around line 8254). China's and Korea's shipped data is `noritetsu/dist/data/cn/` and `dist/data/kr/`; their readers are `noritetsu/cn_register.py`, `noritetsu/kr_register.py`, with shared `noritetsu/pieces.py` and `noritetsu/build_model.py`.

The user reports:
A. "for noritetsu I think many 連絡線 (connecting lines) are not shown and therefore cannot be recorded. This is especially so for China and S. Korea where many lines are shown disconnected. Is there a way to fix it?"
B. "the railway network around Yantai, China seems to be disconnected." And: "For some reason, I can't select a journey across multiple railway lines in China, whereas it works fine in Japan. I have to manually select the stations where different lines connected." Then: "Oh, I think I figured it out... Some train services that run across multiple railway lines in Japan are treated as separate lines."

Another model investigated and wrote up its diagnosis and proposals: `artifacts/noritetsu/user-reports-2026-12-07/china-korea.md`. In short: (1) carry cn/kr line ends on to the hub station or junction they physically meet, with no 30 km cap, and build passenger connecting curves as short junction-ended lines (cn needs them listed in served_sections from tag evidence); (2) Yantai South is closed and tagged abandoned in OSM, so leave it; (3) a page change so a traced trip changes line at a station by itself: Anita has turned this down (a traced trip changes line only at a station the rider clicks), so don't audit it, except to say whether the build fix in (1) alone answers report B well enough; (4) Korea's Seoul-Busan trace defaults to the conventional line, not the KTX. Nothing has been changed yet. You change nothing and run no builds.

Audit it:
1. **Interpretation.** Does the write-up read the users right? What did each most likely mean, and is anything they asked for missed?
2. **Diagnosis.** Check the stated causes against the code and data (no junction nodes in cn/kr, extend_ends' 30 km cap, drop_unridden_sections dropping junction-ended sections, junctionRoute's "no change at a stop" rule, the trace ranking that puts a register line before a named train). Quote file:line. Anything stated as a cause that is really something else?
3. **Proposed fixes.** For each: could it make things wrong (lines extended onto track their trains don't run on; curves credited to the wrong line; doubled km in totals; station or line ids moving and stranding saved rides; the KTX default change picking a named train where a rider meant the line)? Is there a simpler or more general fix that covers the cousins (other countries with the same shape) too?
4. Anything missed, and the trial checks you'd insist on before rebuilding cn and kr.

Answer in markdown, one section per point, concrete, cite file:line. End with the line "AUDIT DONE".
