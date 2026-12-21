"""Writes trainworld/checks/INDEX.md: one line per file in checks/ (and its lib/, fixtures/, ceiling/), sorted by name.
Columns: name | kind | smoke | master | runs since SINCE | last commit | what it proves (header comment's first sentence).
Runs come from a scan of the Claude transcripts for `node|python ... checks/<file>` commands (about 20 s).
    python trainworld/tools/checks_index.py [YYYY-MM-DD] [--state DIR] [--json]
It also prints the files not run since then that nothing names: no smoke, no doc, code or other check mentions them
(notes, ARCHIVE and DECISIONS are history and don't count). Those are the ones to delete (git history keeps them).
--json lists kinds and smoke membership without scanning transcripts or writing the index."""
import argparse
from pathlib import Path
import twpaths
import os, re, sys, json, glob, subprocess, collections
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

HERE = os.path.dirname(os.path.abspath(__file__))
TW = os.path.dirname(HERE)
CH = os.path.join(TW, 'checks')
REPO = os.path.dirname(TW)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('since', nargs='?', default=(datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d'))
parser.add_argument('--json', action='store_true')
parser.add_argument('--state', type=Path)
args = parser.parse_args()
SINCE = args.since

# kept although nothing names it by file name and nobody ran it lately: file -> why
KEEP = {
    'ceiling/': "Anita's two ceiling tests, the demand targets (notes/T-636.md); rerun after a sim rule change",
}
# helpers a check imports, or data a check reads: not checks themselves
HELPERS = {'diagram-game.mjs', 'diagram-saves.mjs', 'lib.mjs', 'static-serve.mjs', 't1177-data.mjs', 'token_usage.py'}
FIRST_LINE = {}  # file -> text, for files with no header comment

def kind_of(rel):
    b = os.path.basename(rel)
    if rel.startswith('lib/'): return 'lib'
    if rel.startswith(('fixtures/', 'ceiling/')) or not b.endswith(('.mjs', '.py', '.cmd')): return 'fixture'
    if b in HELPERS: return 'helper'
    if re.match(r't\d', b): return 'check'
    return 'tool'

def header(path):
    try: text = open(path, encoding='utf-8', errors='replace').read(6000)
    except Exception: return ''
    if not path.endswith(('.mjs', '.py', '.cmd', '.rs')): return ''
    lines = text.splitlines()
    out = []
    if path.endswith('.py'):
        m = re.match(r'\s*(?:#[^\n]*\n)*\s*[rbu]?("""|\'\'\')(.*?)\1', text, re.S)
        if m: return ' '.join(m.group(2).split())
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith('#!') or (not s and not out): continue
        if s.startswith('//') or s.startswith('#') or s.upper().startswith('REM '):
            out.append(re.sub(r'^(//+|#+|REM)\s?', '', s, flags=re.I).strip())
        elif s.startswith('/*') or s.startswith('*'):
            out.append(s.strip('/* '))
        elif not out and i < 12 and re.match(r'(import|const|let|var|from)(?![a-z])', s): continue
        else: break
    return ' '.join(x for x in out if x)

def summary(txt):
    txt = re.sub(r'^(T-\d+(?:[,/ ]+(?:and )?T-\d+)*|t\d+)\s*[:,-]?\s*', '', txt.strip())
    txt = re.sub(r'^\(T-\d+[^)]*\)\s*:?\s*', '', txt)
    m = re.search(r'\.(\s|$)', txt)
    s = txt[:m.start()] if m else txt
    s = s.replace('|', '/')
    if len(s) > 100: s = s[:97].rsplit(' ', 1)[0] + '...'
    return s or '(no header comment)'

# files
files = []
for root, dirs, fs in os.walk(CH):
    rel_root = os.path.relpath(root, CH).replace('\\', '/')
    dirs[:] = [d for d in dirs if d != '__pycache__']
    for f in fs:
        if f == 'INDEX.md' or f.endswith('.pyc'): continue
        files.append(f if rel_root == '.' else rel_root + '/' + f)
files.sort(key=str.lower)

smoke_src = open(os.path.join(CH, 'smoke.mjs'), encoding='utf-8').read() if os.path.exists(os.path.join(CH, 'smoke.mjs')) else ''
in_smoke = {f for f in files if re.search(r'[\'"/\\]' + re.escape(os.path.basename(f)) + r'[\'"]', smoke_src)}

if args.json:
    print(json.dumps({f: dict(kind=kind_of(f), smoke=f in in_smoke) for f in files}))
    sys.exit()

import claude2  # noqa: E402

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

standing = read_json((args.state or twpaths.maps() / 'artifacts/trainworld/standing') / 'state.json')
recurring = read_json(twpaths.maps() / 'trainworld/notes/recurring.json')

def master(file):
    result = standing.get('results', {}).get(file, {})
    status = result.get('status', '-')
    if status == 'FAIL':
        tid = recurring.get(result.get('key'), {}).get('id', '')
        return f'FAIL {tid}'.rstrip()
    if status == 'ok':
        return 'ok ' + result['at'][:10]
    return result.get('reason', status)

# last commit date per file, from one git log
log = subprocess.run(['git', '-C', REPO, 'log', '--format=@%cs', '--name-only', '--', 'trainworld/checks'],
                     capture_output=True, text=True, encoding='utf-8').stdout
last = {}; cur = None
for ln in log.splitlines():
    if ln.startswith('@'): cur = ln[1:]
    elif ln.startswith('trainworld/checks/'): last.setdefault(ln[len('trainworld/checks/'):], cur)

# runs since SINCE, from transcripts (the main tree's project folder holds every session's)
RUN = re.compile(r'(?:node|python(?:\.exe)?|\.cmd)[^\n"]{0,80}?checks[/\\]{1,2}([\w.-]+\.(?:mjs|py|cmd))')
cut = datetime.fromisoformat(SINCE).timestamp()
runs = collections.Counter()
for p in [q for root in claude2.project_dirs() for q in glob.glob(os.path.join(root, '*maps*', '**', '*.jsonl'), recursive=True)]:
    if os.path.getmtime(p) < cut: continue
    with open(p, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if 'tool_use' not in line or 'checks' not in line: continue
            try: o = json.loads(line)
            except Exception: continue
            if o.get('type') != 'assistant': continue
            for c in (o.get('message') or {}).get('content') or []:
                if isinstance(c, dict) and c.get('type') == 'tool_use' and c.get('name') in ('Bash', 'PowerShell'):
                    for f in set(RUN.findall((c.get('input') or {}).get('command', '') or '')): runs[f] += 1

rows = []
for f in files:
    b = os.path.basename(f)
    k = kind_of(f)
    what = FIRST_LINE.get(f) or (summary(header(os.path.join(CH, f))) if k != 'fixture' else '')
    if k == 'fixture': what = what or 'data file read by a check'
    rows.append(f"{f} | {k} | {'smoke' if f in in_smoke else '-'} | {master(f)} | {runs.get(b, 0)} | {last.get(f, '')} | {what}")

head = f"""# checks/ index

Generated by `python trainworld/tools/checks_index.py` (about 20 s); do not edit by hand. Grep this before writing a scratch script.
Columns: name | kind | smoke | master | runs since {SINCE} (transcript scan) | last commit | what it proves (header comment's first sentence).
Kinds: check (proves a task's fix), tool (standing script), helper (imported by checks), fixture (data), lib (shared code).
Master shows the latest nightly result or skip reason. FAIL means the check failed twice.
Generated {datetime.now():%Y-%m-%d}; {len(rows)} files; {sum(1 for f in files if f in in_smoke)} in smoke.
Edit speed is timed by `tools/edit_bench.mjs` (T-4139: ghost trail, track, station, stop click, Construct, delete, undo, on the Asia and NYC saves), not by a check here.

"""
open(os.path.join(CH, 'INDEX.md'), 'w', encoding='utf-8', newline='\n').write(head + '\n'.join(rows) + '\n')
print(len(rows), 'files,', sum(runs.values()), 'runs counted ->', os.path.join(CH, 'INDEX.md'))

# stale: not run since SINCE, not in smoke, and no file that stays names it (a stale file naming another doesn't count)
SKIP_DIRS = {'node_modules', 'target', 'data', 'notes', 'research', 'changelog', 'archive', '__pycache__', '.git', 'dist'}
SKIP_FILES = {'ARCHIVE.md', 'ARCHIVE-to-2026-10-19.md', 'DECISIONS.md', 'TASKS.md', 'LINES.md', 'INDEX.md', 'checks_index.py', 'handoff.md'}
TEXT_EXT = ('.md', '.py', '.mjs', '.ts', '.tsx', '.rs', '.toml', '.json', '.cmd', '.ps1', '.yml', '.txt')
corpus = {}
for base in (TW, os.path.join(REPO, '.claude')):
    for root, dirs, fs in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in fs:
            fp = os.path.join(root, f)
            if f in SKIP_FILES or not f.endswith(TEXT_EXT) or os.path.getsize(fp) > 1_000_000: continue
            corpus[os.path.relpath(fp, REPO).replace('\\', '/')] = open(fp, encoding='utf-8', errors='replace').read()
cand = {f for f in files if runs.get(os.path.basename(f), 0) == 0 and f not in in_smoke
        and not any(f.startswith(k) for k in KEEP)}
named_by = {f: [r for r, t in corpus.items() if os.path.basename(f) in t and r != 'trainworld/checks/' + f] for f in cand}
stale = set(cand)
while True:
    keep = {f for f in stale if any(r[len('trainworld/checks/'):] not in stale for r in named_by[f])}
    if not keep: break
    stale -= keep
print(f'{len(stale)} files not run since {SINCE} that nothing names (delete them):')
for f in sorted(stale, key=str.lower): print('  ' + f)
