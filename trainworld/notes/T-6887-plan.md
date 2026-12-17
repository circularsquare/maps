# T-6887 plan

**Call made mid-build, 12-17 15:06 (orchestrator, answering t6887's question 1):** Yes, all three: one shared POST-and-decode helper, used by overpass.query, places.fetch and campus_outlines.get, each keeping its own retries, waits and caches; an unreadable 200 counts as a failed try. Leave realnet alone. Name the two extra files in your report with the one-line why. Question: "T-6887: places.fetch and campus_outlines.get have the same unguarded r.json() in mirror loops as overpass.query. I would share one POST and decode helper across those three, keeping their existing retries, waits and caches, and leave realnet single-server manual export alone. Or limit to overpass.query only? I prefer all three to prevent the same row failure."

