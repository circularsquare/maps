"""T-7992: takes the stop and turning times out of the line setters and their calls (notes/T-7992.md says how to read what it
prints). Run from the repo's root, the first two on a clean tree; the logs go to $OUT, a folder outside the repo:
  python3 trainworld/notes/T-7992-sweep.py probe before   both suites with a probe in the setters: each call, its line's times after it
  python3 trainworld/notes/T-7992-sweep.py turn           rewrites the setters and every call; prints the calls to look at
  python3 trainworld/notes/T-7992-sweep.py probe after    the probe on the new code, and compares: every line has the times it had
  python3 trainworld/notes/T-7992-sweep.py compare        the comparison alone
"""
import collections, os, re, subprocess, sys, tempfile
TW = os.path.join(os.getcwd(), 'trainworld'); SIM = f'{TW}/sim'; TR = f'{SIM}/src/track'; OUT = os.environ.get('OUT') or os.path.join(tempfile.gettempdir(), 't7992'); os.makedirs(OUT, exist_ok=True)
# setter: (its file, the place of the first time among its arguments, how many there are, its test-only form, the type's own times)
SET = {'set_line_with_trains': ('lines', 5, 10, 'set_line_timed', ('30.0', '180.0')),
       'set_bus_line': ('bus', 5, 9, 'set_bus_line_timed', ('30.0', '120.0')),
       'set_ferry_line': ('ferry', 6, 10, 'set_ferry_line_timed', ('60.0', '300.0'))}
FN = '|'.join(SET)
CRLF = set()
def read(p):
    s = open(p, encoding='utf-8', newline='').read()
    if '\r\n' in s: CRLF.add(os.path.abspath(p))
    return s.replace('\r\n', '\n')
def write(p, s):
    with open(p, 'w', encoding='utf-8', newline='\r\n' if os.path.abspath(p) in CRLF else '\n') as f: f.write(s)
def once(p, *pairs):
    s = read(p)
    for a, b in pairs:
        assert s.count(a) == 1, (p, s.count(a), a); s = s.replace(a, b)
    write(p, s)

def probe(name):
    files = [f'{TR}/wasm/{v[0]}.rs' for v in SET.values()] + [f'{TR}/net/edit.rs', f'{TR}/wasm/tests/util.rs']
    kept = {p: read(p) for p in files}
    try:
        for fn, (f, *_) in SET.items():
            p = f'{TR}/wasm/{f}.rs'; s = read(p).replace(f'pub fn {fn}(', f'pub fn {fn}_probed(')
            sig = re.search(rf'pub fn {fn}_probed\((.*?)\) -> u32', s).group(1)
            args = [a.split(':')[0] for a in sig.split(', ')[1:]]
            s += (f'\nimpl TrackApi {{\n    #[track_caller]\n    #[allow(clippy::too_many_arguments)]\n    pub fn {fn}({sig}) -> u32 {{\n'
                  f'        let again = self.w.net.line_ok(id);\n        let r = self.{fn}_probed({", ".join(args)});\n'
                  f'        #[cfg(test)]\n        self.w.net.probe_times("{fn}", id, again, std::panic::Location::caller());\n'
                  f'        #[cfg(not(test))]\n        let _ = again;\n        r\n    }}\n}}\n')
            write(p, s)
        write(f'{TR}/net/edit.rs', kept[f'{TR}/net/edit.rs'] + '''
#[cfg(test)]
thread_local!(pub(crate) static IN_TIMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
#[cfg(test)]
impl Network {
    pub(crate) fn probe_times(&self, f: &str, id: u32, again: bool, at: &std::panic::Location) {
        use std::io::Write;
        if IN_TIMED.get() { return; }
        let s = if self.line_ok(id) { format!("{:?}", self.line_stand_s(id)) } else { "refused".into() };
        let l = format!("{f}\\t{}:{}:{}\\t{}\\t{s}\\t{again}\\t{}\\n", at.file(), at.line(), at.column(), self.odd_stands.contains_key(&id), std::thread::current().name().unwrap_or("?"));
        std::fs::OpenOptions::new().create(true).append(true).open(std::env::var("TIMES_LOG").unwrap()).unwrap().write_all(l.as_bytes()).unwrap();
    }
}
''')
        # a `_timed` setter is read when it is through
        p = f'{TR}/wasm/tests/util.rs'; s = read(p); a = '        let code = set(self);\n        self.w.net.drop_own_stands(id);\n'
        write(p, s.replace(a, '        crate::track::net::IN_TIMED.set(true);\n' + a + '        crate::track::net::IN_TIMED.set(false);\n        self.w.net.probe_times("timed", id, false, std::panic::Location::caller());\n'))
        p = f'{TR}/net.rs'; kept[p] = read(p); a = 'mod edit;\n'; assert a in kept[p]
        write(p, kept[p].replace(a, a + '#[cfg(test)]\npub(crate) use edit::IN_TIMED;\n', 1))
        for feat in ('', 'demand'):
            log = f'{OUT}/{name}_{feat or "plain"}.log'
            if os.path.exists(log): os.remove(log)
            r = subprocess.run(['cargo', 'test', '--profile', 'agent', '--lib'] + (['--features', feat] if feat else []), cwd=SIM, env={**os.environ, 'TIMES_LOG': log}, capture_output=True, text=True)
            print(feat or 'plain', *re.findall(r'^test result.*|^error.*|^test .*FAILED', r.stdout + r.stderr, re.M)[:20], sep='\n  ')
    finally:
        for p, s in kept.items(): write(p, s)

def rows(name, feat): return [l.rstrip('\n').split('\t') for l in open(f'{OUT}/{name}_{feat}.log', encoding='utf-8')]
def compare():
    for feat in ('plain', 'demand'):
        a, b = (collections.defaultdict(list) for _ in range(2))
        for d, n in ((a, 'before'), (b, 'after')):
            for f, at, odd, s, again, th in rows(n, feat): d[th].append((s, s != 'refused' and odd, f, at))  # (no such line: no times)
        bad = [t for t in a.keys() | b.keys() if [x[:2] for x in a[t]] != [x[:2] for x in b[t]]]
        print(feat, sum(map(len, a.values())), 'calls before,', sum(map(len, b.values())), 'after; tests that differ:', len(bad))
        for t in sorted(bad):
            print('  ', t, [(x, y) for x, y in zip(a[t], b[t]) if x[:2] != y[:2]][:4], len(a[t]), len(b[t]))

def args_of(s, i, js):
    """The spans of the arguments after the open bracket at s[i], and the place of the bracket that closes it."""
    out, start, depth, k = [], i + 1, 0, i + 1
    while True:
        c = s[k]
        if s.startswith('//', k): k = s.index('\n', k); continue
        if c == '"' or js and c in "'`":
            k += 1
            while s[k] != c: k += 2 if s[k] == '\\' else 1
        elif c == "'" and (m := re.match(r"'(\\.[^']*|[^\\'])'", s[k:])): k += m.end() - 1
        elif c in '([{': depth += 1
        elif c in ')]}':
            if depth == 0:
                if s[start:k].strip(): out.append((start, k))
                return out, k
            depth -= 1
        elif c == ',' and depth == 0: out.append((start, k)); start = k + 1
        k += 1

def turn():
    used = collections.defaultdict(lambda: [0, 0])
    for feat in ('plain', 'demand'):
        for f, at, odd, s, again, th in rows('before', feat): used[at.replace('\\', '/')][odd == 'true'] += 1
    look, count = [], collections.Counter()
    files = subprocess.run(['git', 'ls-files', 'trainworld'], capture_output=True, text=True, check=True).stdout.split('\n')
    for f in files:
        if not re.search(r'\.(rs|ts|tsx|mjs|js)$', f): continue
        s = read(f)
        calls = [m for m in re.finditer(rf'\.({FN})\(', s) if not s[s.rfind('\n', 0, m.start()) + 1:m.start()].lstrip().startswith('//')]
        rs = f.endswith('.rs')
        for m in reversed(calls):
            fn = m[1]; _, k, n, timed, own = SET[fn]
            line = s.count('\n', 0, m.start(1)) + 1; col = m.start(1) - s.rfind('\n', 0, m.start(1))
            where = f'{f}:{line}'
            a, end = args_of(s, m.end() - 1, not rs)
            if len(a) != n: look.append((where, f'{len(a)} arguments, not turned')); count['not turned'] += 1; continue
            t = tuple(s[x:y].strip() for x, y in a[k:k + 2])
            game = not rs or '/src/bin/' in f
            seen = used.get(f'{f[len("trainworld/sim/"):]}:{line}:{col}')
            odd = not game and (seen[1] > 0 if seen else t != own)
            if game: look.append((where, f'not a sim test, passed {t}'))
            elif not seen: look.append((where, f'not run, {"timed" if odd else "dropped"} {t}'))
            elif all(seen): look.append((where, f'{seen[0]} runs with its own times and {seen[1]} with others, timed {t}'))
            count['timed' if odd else 'dropped'] += 1
            lead = re.match(r'\s*', s[a[k][0]:])[0]
            if odd: s = s[:a[k][0]] + f'{lead}({t[0]}, {t[1]})' + s[a[k + 1][1]:]; s = s[:m.start(1)] + timed + s[m.end(1):]
            else: s = s[:a[k][0]] + s[a[k + 2][0]:]
        if calls: write(f, s)
    for fn, (f, *_) in SET.items():
        p = f'{TR}/wasm/{f}.rs'; s = read(p)
        i = s.index(f'pub fn {fn}('); j = s.index('\n', i)
        assert s[i:j].count('dwell_s: f32, turnaround_s: f32, ') == 1
        s = s[:i] + s[i:j].replace('dwell_s: f32, turnaround_s: f32, ', '') + s[j:]
        s, c = re.subn(r' *self\.w\.net\.keep_odd_stands\(id, &\w+, \(dwell_s, turnaround_s\)\);\n', '', s); assert c == 1, p
        write(p, s)
    once(f'{TR}/wasm/ferry.rs', (''' (`NEW_LINE` in app/src/game/newLine.ts); `dwell_s` and
    /// `turnaround_s`, here and on the bus's and trains' setters, count in tests alone (`Network::stands`).
''', ''' (`NEW_LINE` in app/src/game/newLine.ts).
'''))
    p = f'{TR}/net/edit.rs'; s = read(p)
    i = s.index("    /// The times a line's setter is handed count in tests alone"); j = s.index('    /// Line `id` given other times')
    write(p, s[:i] + s[j:])
    once(p, ('        self.odd_stands.insert(id, s);\n        let mut d', '        self.set_odd_stands(id, s);\n        let mut d'),
         ('    /// Line `id` given other times', '''    /// Line `id` stands `s` seconds at a stop and where it turns back from now on, whatever its type, also where it is still
    /// to be made.
    #[cfg(test)]
    pub(crate) fn set_odd_stands(&mut self, id: u32, s: (f32, f32)) {
        self.odd_stands.insert(id, s);
    }

    /// Line `id` follows its type again where the times it was given are its type's own.
    #[cfg(test)]
    pub(crate) fn drop_own_stands(&mut self, id: u32) {
        if let Some(s) = self.odd_stands.remove(&id) {
            if !self.line_ok(id) || self.line_stand_s(id) != s {
                self.odd_stands.insert(id, s);
            }
        }
    }

    /// Line `id` given other times'''))
    once(f'{TR}/wasm/tests/util.rs', ('/// Sets ways, as (piece, slot, way), on those pieces alone.', '''/// The line setters for a test whose line stands longer or shorter than its type does: `times` are the seconds at a stop
/// and where it turns back (`Network::stands`). Times that are its type's own are not kept, so it follows its type.
#[allow(clippy::too_many_arguments)]
impl TrackApi {
    pub(crate) fn set_line_timed(&mut self, id: u32, stops: &[u32], high: u32, medium: u32, low: u32, times: (f32, f32), cars: u8, colour: u32, name: String) -> u32 {
        self.timed(id, times, |a| a.set_line_with_trains(id, stops, high, medium, low, cars, colour, name))
    }
    pub(crate) fn set_bus_line_timed(&mut self, id: u32, points: &[f64], high: u32, medium: u32, low: u32, times: (f32, f32), colour: u32, name: String) -> u32 {
        self.timed(id, times, |a| a.set_bus_line(id, points, high, medium, low, colour, name))
    }
    pub(crate) fn set_ferry_line_timed(&mut self, id: u32, ports: &[u32], points: &[f64], high: u32, medium: u32, low: u32, times: (f32, f32), colour: u32, name: String) -> u32 {
        self.timed(id, times, |a| a.set_ferry_line(id, ports, points, high, medium, low, colour, name))
    }
    fn timed(&mut self, id: u32, times: (f32, f32), set: impl FnOnce(&mut Self) -> u32) -> u32 {
        self.w.net.set_odd_stands(id, times);
        let code = set(self);
        self.w.net.drop_own_stands(id);
        code
    }
}

/// Sets ways, as (piece, slot, way), on those pieces alone.'''))
    once(f'{TW}/app/src/workers/clockEdits.ts', ("      // (the two 0s, here and for a bus or ferry line, are times only the sim's own tests read)\n", ''))
    once(f'{SIM}/src/bin/frontier.rs', ('TrainType, BUS_DWELL_S, BUS_TURN_S, ECONOMY', 'TrainType, ECONOMY'),
         ('        let spec = TrainType::of_line(tram as u8, TrainType::Train).spec();\n', ''))
    print(dict(count)); [print(*x) for x in sorted(look)]

if sys.argv[1:] == ['compare']: sys.exit(compare())
if sys.argv[2:] != ['after'] and subprocess.run(['git', 'status', '--porcelain', '-uno'], capture_output=True, text=True, check=True).stdout.strip():
    sys.exit('the tree is not clean')
if sys.argv[1] == 'turn': turn()
else:
    probe(sys.argv[2])
    if sys.argv[2] == 'after': compare()
