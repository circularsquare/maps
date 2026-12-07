# Audit: diagnosis and fix plan for two Japanese user reports on noritetsu

noritetsu (`noritetsu/` under your working folder) is a public map of every passenger rail line in the world with a ride tracker. Read `noritetsu/CLAUDE.md`, then `noritetsu/spec.md` sections 4-6 (data model, rides, "How crediting works": every piece of track has one owner line; a ride credits the owners of the track it runs over, via `foot.json`, built by `noritetsu/ownership.py` and `register_way_lines` in `noritetsu/build_model.py`). The page is `noritetsu/dist/index.html`; Japan's shipped data is `noritetsu/dist/data/jp/`. Japan's lines come from the government register N02 (`noritetsu/n02.py`) plus OSM route relations; named trains (Nozomi etc.) are lines you can enter a ride on but own no track.

The user reports (translated from Japanese):
1. "Riding the Nozomi Hakata -> Tokyo, Odawara-Atami counts as not ridden." And: "On a Hakata -> Tokyo ride, not a single station of the Sanyo Shinkansen counts as ridden."
2. "Riding the Saikyo Line Shinjuku -> Omiya, Shinjuku-Shin-Okubo counts as not ridden."
3. Their guess: "something that should be treated as one line is treated as separate lines."

Another model investigated (reproduced in the page with its own crediting code) and wrote up its diagnosis and a proposed build fix: `artifacts/noritetsu/user-reports-2026-12-07/japan.md`. Nothing has been changed yet. You change nothing and run no builds.

Audit it:
1. **Interpretation.** Does the write-up read the user's complaints right? Anything they could have meant that it missed (e.g. the Sanyo claim; how a user would most likely have entered the ride)?
2. **Diagnosis.** Check the causes against the code: the throat rule in ownership.py skipping ways only named trains run over; the 60%-within-40 m test in register_way_lines; the way-name rule and why 山手貨物線 doesn't match 山手線. Quote file:line. Is anything stated as cause actually something else?
3. **Proposed fixes.** (a) let named-train-only ways into the throat rule, requiring same kind and highspeed flag; (b) treat a way named X貨物線 as naming X線. Could either credit the wrong line anywhere (Japan or other countries, since ownership.py is shared)? Freight lines that really are separate register lines (e.g. a 貨物線 that is its own N02 line)? Station ids or line ids moving? Anything that would change saved rides? Is there a simpler or more general fix that covers the cousins too?
4. Anything missed, and the trial checks you'd insist on before a rebuild.

Answer in markdown, one section per point, concrete, cite file:line. End with the line "AUDIT DONE".
