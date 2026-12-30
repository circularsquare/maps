# T-8423 plan: scripts nobody can run any more are deleted

Found by a Neon search on 12-30. Before deleting each file, check yourself with `git grep` that nothing but notes, docs and the file itself names it; one with a real caller stays, and your report says which.

**Delete:**
- In `tools/aws/`: awslib.py, launch.py, land.py, bucket.py, status.py, wavepack.py, teardown.py, bundle.py, seed.py, and userdata/wave.sh, proof.sh, terrain.sh. They were for the friend's account, retired 11-24, and refuse to start.
- `tools/convert_legacy_saves.mjs`, `tools/ops/archive_bad_saves.py`, `checks/video-record.mjs`.

**Stays, untouched:** `tools/aws/bench.py`, `guard.py` (also its list of refused names: it still protects), benchdata, userdata/bench.sh, requirements.txt, and `tools/worker_allowlist.py` with its test. A refused name of a file that is gone does no harm.

**Docs:** the lines naming them in docs/aws.md and docs/code-map.md, checks/INDEX.md made again by its tool, the exclude line in tools/opensource/export.py. In docs/aws.md keep every rule about what may not be done.

**No AWS command of any kind is run.** Proof: `guard.py --test`, doc_lint, gates, the tests that touch a changed file.

No strings, no changelog.

## Production files

- `trainworld/tools/aws/awslib.py`
- `trainworld/tools/aws/launch.py`
- `trainworld/tools/aws/land.py`
- `trainworld/tools/aws/bucket.py`
- `trainworld/tools/aws/status.py`
- `trainworld/tools/aws/wavepack.py`
- `trainworld/tools/aws/teardown.py`
- `trainworld/tools/aws/bundle.py`
- `trainworld/tools/aws/seed.py`
- `trainworld/tools/aws/userdata/wave.sh`
- `trainworld/tools/aws/userdata/proof.sh`
- `trainworld/tools/aws/userdata/terrain.sh`
- `trainworld/tools/convert_legacy_saves.mjs`
- `trainworld/tools/ops/archive_bad_saves.py`
- `trainworld/checks/video-record.mjs`
- `trainworld/checks/INDEX.md`
- `trainworld/tools/opensource/export.py`
- `trainworld/docs/aws.md`
- `trainworld/docs/code-map.md`
