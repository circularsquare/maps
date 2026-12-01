// T-5179: unit tests + live Windows child-process affinity/priority/IO-priority inheritance checks
// for win_pin.py, cores.mjs, agent_cargo.py, snap_wasm.py, and snap8800.py.
// Isolated: uses temp CORES_LEDGER and TW_CORE_REGISTRY; never touches live cores.json or check-cores.json.
// Run: node trainworld/checks/t5179-core-pin.mjs

import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { pickCores, pinSelf, readReserved } from './cores.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TREE = path.resolve(HERE, '..', '..');
const MAPS = path.dirname(path.resolve(HERE, execFileSync('git', ['-C', HERE, 'rev-parse', '--git-common-dir'], { encoding: 'utf8' }).trim()));
const PYTHON = fs.existsSync(path.join(MAPS, 'venv', 'Scripts', 'python.exe')) ? path.join(MAPS, 'venv', 'Scripts', 'python.exe') : 'python';
const WIN_PIN = path.join(TREE, 'trainworld', 'tools', 'win_pin.py');

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`ok  ${name}`);
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'tw-t5179-'));
const tempLedger = path.join(tmp, 'cores.json');
const tempReg = path.join(tmp, 'check-cores.json');

try {
  // --- 1. Node cores.mjs unit tests ---
  test('cores.mjs readReserved follows CORES_LEDGER cap and always reserves at least cores 0-1', () => {
    const oldLedger = process.env.CORES_LEDGER;
    try {
      process.env.CORES_LEDGER = tempLedger;
      fs.writeFileSync(tempLedger, JSON.stringify({ cap: 14, claims: [] }));
      assert.equal(readReserved(16), 2);
      fs.writeFileSync(tempLedger, JSON.stringify({ cap: 10, claims: [] }));
      assert.equal(readReserved(16), 6);
      fs.writeFileSync(tempLedger, JSON.stringify({ cap: 16, claims: [] }));
      assert.equal(readReserved(16), 2);
      fs.writeFileSync(tempLedger, JSON.stringify({ cap: 1, claims: [] }));
      assert.equal(readReserved(16), 14);
      fs.rmSync(tempLedger, { force: true });
      assert.equal(readReserved(16), 2);
      assert.equal(readReserved(2), 1);
      assert.equal(readReserved(1), 0);
    } finally {
      if (oldLedger === undefined) delete process.env.CORES_LEDGER;
      else process.env.CORES_LEDGER = oldLedger;
    }
  });

  test('cores.mjs pickCores picks disjoint top-down subsets and never dips below reserved', () => {
    assert.deepEqual(pickCores(3, 16, 0, 2), [13, 14, 15]);
    const taken1 = (1 << 13) | (1 << 14) | (1 << 15);
    assert.deepEqual(pickCores(3, 16, taken1, 2), [10, 11, 12]);
    // Oversubscribed: wraps around used cores, still >= reserved (6)
    const allTop = ((1 << 16) - 1) & ~((1 << 6) - 1);
    const wrapped = pickCores(4, 16, allTop, 6);
    assert.equal(wrapped.length, 4);
    assert.ok(wrapped.every((c) => c >= 6), `dipped below reserved: ${wrapped}`);
  });

  test('cores.mjs pinSelf respects TW_NOPIN and TW_CORE_HOLD', () => {
    const oldNoPin = process.env.TW_NOPIN;
    const oldHold = process.env.TW_CORE_HOLD;
    try {
      process.env.TW_NOPIN = '1';
      assert.equal(pinSelf().skipped, process.platform === 'win32' ? 'env' : 'non-win32');
      delete process.env.TW_NOPIN;
      process.env.TW_CORE_HOLD = '4';
      assert.equal(pinSelf().skipped, process.platform === 'win32' ? 'env' : 'non-win32');
    } finally {
      if (oldNoPin === undefined) delete process.env.TW_NOPIN; else process.env.TW_NOPIN = oldNoPin;
      if (oldHold === undefined) delete process.env.TW_CORE_HOLD; else process.env.TW_CORE_HOLD = oldHold;
    }
  });

  // --- 2. Live Node -> Child affinity, CPU priority & IO priority inheritance ---
  if (process.platform === 'win32') {
    test('live Node pinSelf() -> child process inherits affinity off reserved cores & BelowNormal priority at ms 0', () => {
      // Use cap=10 (or total-4 if fewer cores) so reserved > 2 proves cores.json cap is applied, not just default 2.
      const total = os.cpus().length;
      const cap = total >= 8 ? total - 4 : Math.max(1, total - 2);
      const expectedReserved = total >= 4 ? Math.max(2, Math.min(total - 2, total - cap)) : (total === 2 ? 1 : 0);
      const reservedMask = (1 << expectedReserved) - 1;
      fs.writeFileSync(tempLedger, JSON.stringify({ cap, claims: [] }));

      const coresUrl = pathToFileURL(path.join(HERE, 'cores.mjs')).href;
      const nodeScript = `
        import { spawnSync } from 'node:child_process';
        import { pinSelf } from ${JSON.stringify(coresUrl)};
        const pin = pinSelf();
        const child = spawnSync(${JSON.stringify(PYTHON)}, [${JSON.stringify(WIN_PIN)}, '--query', '--json'], { encoding: 'utf8', windowsHide: true });
        console.log(JSON.stringify({ pin, child: JSON.parse(child.stdout.trim()) }));
      `;
      const env = { ...process.env, CORES_LEDGER: tempLedger, TW_CORE_REGISTRY: tempReg };
      delete env.TW_NOPIN;
      delete env.TW_CORE_HOLD;
      delete env.TW_CORE_MASK;
      const r = spawnSync(process.execPath, ['--input-type=module', '-e', nodeScript], { encoding: 'utf8', windowsHide: true, env });
      assert.equal(r.status, 0, `node child failed: ${r.stderr}`);
      const { pin, child } = JSON.parse(r.stdout.trim());
      assert.equal(pin.pinned, true, `pinSelf failed: ${JSON.stringify(pin)}`);
      assert.equal(pin.io_ok, true, `NtSetInformationProcess IO priority failed: ${JSON.stringify(pin)}`);
      assert.equal(pin.io_priority, 0, `expected IoPriorityVeryLow (0), got ${pin.io_priority}`);
      assert.equal(pin.mask & reservedMask, 0, `parent mask 0x${pin.mask.toString(16)} touched reserved 0x${reservedMask.toString(16)}`);
      assert.equal(child.affinity, pin.mask, `child affinity 0x${child.affinity?.toString(16)} != parent 0x${pin.mask.toString(16)}`);
      assert.equal(child.affinity & reservedMask, 0, `child touched reserved cores`);
      assert.ok(child.priority_class === 0x4000 || child.priority_class === 0x40, `child priority 0x${child.priority_class?.toString(16)} not BelowNormal/Idle`);
      assert.equal(child.io_priority, 0, `child did not inherit IoPriorityVeryLow (0), got ${child.io_priority}`);
      console.log(`    node parent mask=0x${pin.mask.toString(16).toUpperCase()} prio=0x${pin.priority_class.toString(16)} io=${pin.io_priority} -> child mask=0x${child.affinity.toString(16).toUpperCase()} prio=0x${child.priority_class.toString(16)} io=${child.io_priority}`);
    });
  }

  // --- 3. Python unit tests + live Python -> child inheritance tests ---
  const pySuite = `
import json, os, pathlib, subprocess, sys, tempfile

tree = pathlib.Path(${JSON.stringify(TREE)})
sys.path.insert(0, str(tree / "trainworld" / "tools"))
sys.path.insert(0, str(tree / "trainworld" / "tools" / "ops"))

import win_pin
import agent_cargo
import snap_wasm
import snap8800

tmp = pathlib.Path(${JSON.stringify(tmp)})
ledger = tmp / "py-cores.json"
reg = tmp / "py-check-cores.json"
os.environ["CORES_LEDGER"] = str(ledger)
os.environ["TW_CORE_REGISTRY"] = str(reg)
for k in ("TW_NOPIN", "TW_CORE_HOLD", "TW_CORE_MASK", "TW_CORES"):
    os.environ.pop(k, None)

# 3a. Pure math: compute_reserved, compute_allowed_mask, pick_cores
assert win_pin.compute_reserved(16, 14) == 2
assert win_pin.compute_reserved(16, 10) == 6
assert win_pin.compute_reserved(16, 16) == 2
assert win_pin.compute_reserved(16, 1) == 14
assert win_pin.compute_reserved(16, None) == 2
assert win_pin.compute_reserved(2, 1) == 1
assert win_pin.compute_reserved(1, 1) == 0

assert win_pin.compute_allowed_mask(16, 14) == 0xFFFC
assert win_pin.compute_allowed_mask(16, 10) == 0xFFC0
assert win_pin.compute_allowed_mask(16, 16) == 0xFFFC
assert win_pin.compute_allowed_mask(16, 1) == 0xC000
assert win_pin.compute_allowed_mask(8, 6) == 0xFC
assert win_pin.compute_allowed_mask(2, 1) == 0x2
assert win_pin.compute_allowed_mask(1, 1) == 0x1

assert win_pin.pick_cores(3, 16, 0, 2) == [13, 14, 15]
assert win_pin.pick_cores(3, 16, (1 << 13) | (1 << 14) | (1 << 15), 2) == [10, 11, 12]
assert all(c >= 6 for c in win_pin.pick_cores(4, 16, 0xFFC0, 6))
print("ok  win_pin.py math (compute_reserved, compute_allowed_mask, pick_cores)")

# 3b. Disjoint core allocation & dead-PID pruning in check-cores.json
ledger.write_text(json.dumps({"cap": 14, "claims": []}), encoding="utf-8")
reg.write_text(json.dumps({"99999999": 0xE000}), encoding="utf-8")
a1 = win_pin.allocate_cores(3, pid=os.getpid(), total_cores=16)
assert a1["cores"] == [13, 14, 15], f"dead pid should be pruned, got {a1}"
a2 = win_pin.allocate_cores(3, pid=os.getppid(), total_cores=16)
assert a2["cores"] == [10, 11, 12], f"second live pid should get disjoint cores, got {a2}"
assert (a1["mask"] & a2["mask"]) == 0
win_pin.release_cores(os.getpid())
win_pin.release_cores(os.getppid())
assert json.loads(reg.read_text(encoding="utf-8")) == {}
print("ok  win_pin.py disjoint check-cores.json allocation & dead-PID pruning")

# 3c. agent_cargo.py env caps & warm-seed fingerprint safety
env3 = agent_cargo._cargo_env(3)
assert env3["CARGO_BUILD_JOBS"] == "3"
assert env3["BINARYEN_CORES"] == "3"
assert env3["RAYON_NUM_THREADS"] == "3"
assert env3["RUST_TEST_THREADS"] == "3"
if "RUSTFLAGS" not in os.environ:
    assert "RUSTFLAGS" not in env3, "must not inject RUSTFLAGS (breaks warm-seed fingerprints)"
assert not any(k.startswith("CARGO_PROFILE_") for k in env3 if k not in os.environ)
assert agent_cargo._test_cmd([], 3) == ["cargo", "test", "--profile", "agent", "--", "--test-threads=3"]
assert agent_cargo._test_cmd(["--features", "demand", "--lib"], 2) == [
    "cargo", "test", "--profile", "agent", "--features", "demand", "--lib", "--", "--test-threads=2"
]
print("ok  agent_cargo.py thread caps & warm-seed fingerprint preservation")

# 3d. snap_wasm.py split_jobs and cores.py claiming (honours TW_CORES, no double-claim)
assert snap_wasm.split_jobs(4) == (False, 2, 2)
assert snap_wasm.split_jobs(3) == (False, 2, 1)
assert snap_wasm.split_jobs(2) == (False, 1, 1)
assert snap_wasm.split_jobs(1) == (True, 1, 1)

ledger.write_text(json.dumps({"cap": 14, "claims": []}), encoding="utf-8")
os.environ["TW_CORES"] = "3"
g, cname = snap_wasm.claim_cores()
assert (g, cname) == (3, None)
assert json.loads(ledger.read_text(encoding="utf-8"))["claims"] == []
del os.environ["TW_CORES"]

g, cname = snap_wasm.claim_cores()
assert g == 4 and cname is not None
claims_now = json.loads(ledger.read_text(encoding="utf-8"))["claims"]
assert any(c["name"] == cname and c["cores"] == 4 for c in claims_now)
snap_wasm.release_cores(cname)
assert json.loads(ledger.read_text(encoding="utf-8"))["claims"] == []
print("ok  snap_wasm.py split_jobs & ledger claiming (respects TW_CORES)")

# 3e. snap8800.py claiming & build_env (respects cap & TW_CORES)
ledger.write_text(json.dumps({"cap": 14, "claims": [{"name": "other", "cores": 12, "pid": os.getpid(), "t": 9999999999}]}), encoding="utf-8")
g, claimed = snap8800.claim_cores()
assert g == 2 and claimed is True, f"expected 2 granted under 12/14 load, got {(g, claimed)}"
benv = snap8800.build_env(g)
assert benv["TW_CORES"] == "2" and benv["CARGO_BUILD_JOBS"] == "1" and benv["BINARYEN_CORES"] == "1" and benv["RAYON_NUM_THREADS"] == "2"
snap8800.release_cores()
assert all(c["name"] != "snap8800" for c in json.loads(ledger.read_text(encoding="utf-8"))["claims"])

benv4 = snap8800.build_env(4)
assert benv4["TW_CORES"] == "4" and benv4["CARGO_BUILD_JOBS"] == "2" and benv4["BINARYEN_CORES"] == "2" and benv4["RAYON_NUM_THREADS"] == "4"

os.environ["TW_CORES"] = "2"
assert snap8800.claim_cores() == (2, False)
del os.environ["TW_CORES"]
print("ok  snap8800.py ledger claiming & build_env")

# 3f. Live Windows Python parent -> child & cmd grandchild inheritance (both startup pin and narrowed disjoint subset)
if sys.platform == "win32":
    total = os.cpu_count() or 16
    cap = total - 4 if total >= 8 else max(1, total - 2)
    expected_res = win_pin.compute_reserved(total, cap)
    res_mask = (1 << expected_res) - 1
    ledger.write_text(json.dumps({"cap": cap, "claims": []}), encoding="utf-8")

    # Spawn a fresh Python parent so we start from default unpinned (or inherited) mask and test full flow
    parent_code = f"""
import json, os, subprocess, sys
sys.path.insert(0, {str(tree / 'trainworld' / 'tools')!r})
import win_pin

p1 = win_pin.pin_self()
q1 = json.loads(subprocess.check_output([sys.executable, {str(tree / 'trainworld' / 'tools' / 'win_pin.py')!r}, '--query', '--json'], text=True, creationflags=0x08000000))
# Narrow to 2 disjoint cores (as agent_cargo.py does after claim)
p2 = win_pin.pin_claimed(2)
q2 = json.loads(subprocess.check_output([sys.executable, {str(tree / 'trainworld' / 'tools' / 'win_pin.py')!r}, '--query', '--json'], text=True, creationflags=0x08000000))
# Grandchild through cmd /c (as agent_cargo shell=True / snapbuild.cmd does)
q_cmd = json.loads(subprocess.check_output(
    ['cmd', '/c', sys.executable, {str(tree / 'trainworld' / 'tools' / 'win_pin.py')!r}, '--query', '--json'],
    text=True, creationflags=0x08000000
))
# Calling pin_self() again while narrowed must NOT widen back out
p3 = win_pin.pin_self()
win_pin.release_claimed()
print(json.dumps({{"p1": p1, "q1": q1, "p2": p2, "q2": q2, "q_cmd": q_cmd, "p3": p3}}))
"""
    out = subprocess.check_output([sys.executable, "-c", parent_code], text=True, creationflags=0x08000000)
    res = json.loads(out)
    p1, q1, p2, q2, q_cmd, p3 = res["p1"], res["q1"], res["p2"], res["q2"], res["q_cmd"], res["p3"]
    assert p1["pinned"] is True and p1["io_ok"] is True and p1["io_priority"] == 0, f"p1 bad: {p1}"
    assert (p1["mask"] & res_mask) == 0, f"p1 touched reserved: {p1}"
    assert q1["affinity"] == p1["mask"], f"child q1 affinity mismatch: {q1} vs {p1}"
    assert q1["priority_class"] in (win_pin.BELOW_NORMAL_PRIORITY_CLASS, win_pin.IDLE_PRIORITY_CLASS), f"q1 prio: {q1}"
    assert q1["io_priority"] == 0, f"child q1 did not inherit VeryLow IO priority: {q1}"
    assert p2["pinned"] is True and bin(p2["mask"]).count("1") == min(2, total - expected_res), f"p2 bad: {p2}"
    assert (p2["mask"] & res_mask) == 0, f"p2 touched reserved: {p2}"
    assert q2["affinity"] == p2["mask"], f"child q2 did not inherit narrowed 2-core mask: {q2} vs {p2}"
    assert q2["io_priority"] == 0, f"child q2 did not inherit VeryLow IO priority: {q2}"
    assert q_cmd["affinity"] == p2["mask"], f"cmd grandchild did not inherit narrowed mask: {q_cmd} vs {p2}"
    assert q_cmd["priority_class"] in (win_pin.BELOW_NORMAL_PRIORITY_CLASS, win_pin.IDLE_PRIORITY_CLASS)
    assert q_cmd["io_priority"] == 0, f"cmd grandchild did not inherit VeryLow IO priority: {q_cmd}"
    assert p3["mask"] == p2["mask"], f"pin_self() widened narrowed mask: {p3} vs {p2}"
    print(f"ok  live Python pin_self (0x{p1['mask']:X}, io={p1['io_priority']}) & pin_claimed(2) (0x{p2['mask']:X}) -> child & cmd grandchild inheritance (child io={q2['io_priority']})")
`;

  const pyRes = spawnSync(PYTHON, ['-c', pySuite], { encoding: 'utf8', windowsHide: true });
  if (pyRes.stdout) process.stdout.write(pyRes.stdout);
  if (pyRes.stderr) process.stderr.write(pyRes.stderr);
  assert.equal(pyRes.status, 0, `Python test suite failed (exit ${pyRes.status})`);

  // Optional --ruff flag to verify ruff clean on touched Python files
  if (process.argv.includes('--ruff')) {
    const ruff = path.join(MAPS, 'venv', 'Scripts', 'ruff.exe');
    const files = [
      'tools/win_pin.py',
      'tools/agent_cargo.py',
      'tools/gemini_agent.py',
      'tools/snap_wasm.py',
      'tools/ops/snap8800.py',
      'tools/ops/snaptrack.py',
    ];
    const rr = spawnSync(ruff, ['check', '--no-cache', ...files], { cwd: path.join(TREE, 'trainworld'), encoding: 'utf8', windowsHide: true });
    if (rr.stdout) process.stdout.write(rr.stdout);
    if (rr.stderr) process.stderr.write(rr.stderr);
    assert.equal(rr.status, 0, `ruff failed (exit ${rr.status})`);
    console.log(`ok  ruff clean on ${files.length} Python files`);
  }

  console.log(`\nALL PASS (${passed} Node + Python suite)`);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
