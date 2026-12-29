# T-8154 plan

**Call made mid-build, 12-29 10:05 (orchestrator, answering t8154's question 1):** Yes, per row: the shared button beside each station's name in the complex's list, same icon, hover and state as in the station header. Only where the header would show it. Rows keep their height and nothing else in the row moves; if a narrow panel cuts names, say so with a picture. Question: "T-8154: The button is inline and bindStation affects one station. I propose extracting a shared button and putting it beside each station name in ComplexStations, keeping the individual header and hover unchanged. A single complex header button would silently target only the selected member. Is per row correct?"

**Call made mid-build, 12-29 10:13 (orchestrator, to t8154):** The button works, but the picture shows 'Penn Stat...' and 'Herald S...' cut while about 100 px beside the bullets are empty (between Lines and Waiting). Give the name column the free width: Lines takes only what its bullets need, and names are cut only when the row is really full. Check with a complex of one line and one of six lines, both in one picture at the normal panel width. Nothing else changes.

