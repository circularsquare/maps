# T-8631: data scripts name neither the project nor Anita to other sites

About 20 scripts each have their own User-Agent line, and most say "trainworld-pipeline". Anita's rule: requests to outside services never
name her or her projects.

- **Rule:** one line, `UA` in `pipeline/netget.py`, `{"User-Agent": "python-requests (open data download)"}`; every script that asks an outside site
  imports it. No script writes its own, except the two that must look like a browser to be answered (glyphs.py, korea.py): those keep "Mozilla/5.0"
  with its reason beside it.
- **Keep:** calls to the game's own servers (tools/ops, deploy.py, r2_purge.py), Discord's reader, and the map app's own requests.
- **Node scripts** (`place_names.mjs`, `place_names_rules.mjs`, `flags.mjs`, `checks/t2192-ferry-routes.mjs`): the same neutral words in place, if they name the project.
- **Look for more than the header:** a `from=`, a contact address or the project's name in a URL or query sent out.
- **Test:** one in the pipeline tests that fails when a file under pipeline/ or tools/ outside the kept list holds "User-Agent" with the project's name. It reads files only.
- **No request is sent.** Wikimedia asks for a descriptive agent with contact details; a generic one is what we give, and a refusal goes to Anita.
- No figure, pack or game file changes. After T-7201 is on master (attractions_json.py); T-8634 starts from there too, so land this early.

## Production files
- trainworld/pipeline/netget.py
- trainworld/pipeline/arcgis.py
- trainworld/pipeline/attractions_json.py
- trainworld/pipeline/attractions_osm.py
- trainworld/pipeline/build_city.py
- trainworld/pipeline/calib_lon.py
- trainworld/pipeline/calib_tor.py
- trainworld/pipeline/calib_tyo.py
- trainworld/pipeline/geofabrik.py
- trainworld/pipeline/glyphs.py
- trainworld/pipeline/japan.py
- trainworld/pipeline/korea.py
- trainworld/pipeline/market_drives.py
- trainworld/pipeline/osm_water.py
- trainworld/pipeline/overpass.py
- trainworld/pipeline/plan_sources.py
- trainworld/pipeline/realnet.py
- trainworld/pipeline/routes.py
- trainworld/pipeline/world_field_build.py
- trainworld/pipeline/world_run.py
- trainworld/tools/flags.mjs
- trainworld/tools/place_names.mjs
- trainworld/tools/place_names_rules.mjs
- trainworld/tools/release/new_zones_map.py
- trainworld/checks/t2192-ferry-routes.mjs
