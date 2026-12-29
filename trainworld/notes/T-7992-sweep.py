"""T-7992: takes the stop and turning times out of the line setters and their calls. Run from the repo's root on a clean tree:
  python3 trainworld/notes/T-7992-sweep.py
It writes nothing where something is not as it expects, and says what. notes/T-7992.md says how to check the result.
"""
import collections, os, re, subprocess, sys
TR = 'trainworld/sim/src/track'
# setter: (its file, the place of the first time among its arguments, how many there are)
SET = {'set_line_with_trains': ('lines', 5, 10), 'set_bus_line': ('bus', 5, 9), 'set_ferry_line': ('ferry', 6, 10)}
# the test functions whose lines keep their own times, with `set_line_timed`
KEEP = {(f'{TR}/wasm/tests/fleet_tests.rs', 'four_minute_line'),
        (f'{TR}/wasm/tram_tests.rs', 'held_crossing_train')}
texts, crlf, wrong = {}, set(), []

def read(p):
    if p not in texts:
        s = open(p, encoding='utf-8', newline='').read()
        if '\r\n' in s: crlf.add(p)
        texts[p] = s.replace('\r\n', '\n')
    return texts[p]

def once(p, *pairs):
    for a, b in pairs:
        n = read(p).count(a)
        if n != 1: wrong.append(f'{p}: found {n} times, not once: {a!r}')
        texts[p] = texts[p].replace(a, b)

def args_of(s, i, js):
    """The spans of the arguments after the open bracket at s[i]."""
    out, start, depth, k = [], i + 1, 0, i + 1
    while k < len(s):
        c = s[k]
        if s.startswith('//', k): k = s.index('\n', k); continue
        if c == '"' or js and c in "'`":
            k += 1
            while s[k] != c: k += 2 if s[k] == '\\' else 1
        elif c == "'" and (m := re.match(r"'(\\.[^']*|[^\\'])'", s[k:])): k += m.end() - 1
        elif c in '([{': depth += 1
        elif c in ')]}':
            if depth == 0: return out + [(start, k)] * bool(s[start:k].strip())
            depth -= 1
        elif c == ',' and depth == 0: out.append((start, k)); start = k + 1
        k += 1
    return out

if subprocess.run(['git', 'status', '--porcelain', '-uno'], capture_output=True, text=True, check=True).stdout.strip(): sys.exit('the tree is not clean')
kept, dropped = collections.Counter(), 0
for f in subprocess.run(['git', 'ls-files', 'trainworld'], capture_output=True, text=True, check=True).stdout.splitlines():
    if not re.search(r'\.(rs|ts|tsx|mjs|js)$', f): continue
    s = read(f)
    calls = [m for m in re.finditer(rf'\.({"|".join(SET)})\(', s) if not s[s.rfind('\n', 0, m.start()) + 1:m.start()].lstrip().startswith('//')]
    for m in reversed(calls):
        _, k, n = SET[m[1]]
        a = args_of(s, m.end() - 1, not f.endswith('.rs'))
        if len(a) != n: wrong.append(f'{f}:{s.count(chr(10), 0, m.start()) + 1}: {len(a)} arguments, not {n}'); continue
        fn = re.findall(r'^\s*(?:pub(?:\([^)]*\))? )?fn (\w+)', s[:m.start()], re.M)[-1:]
        site = (f, *fn)
        if site in KEEP:
            kept[site] += 1
            s = f'{s[:m.start(1)]}set_line_timed{s[m.end(1):a[k][0]]} ({s[a[k][0]:a[k + 1][1]].strip()}){s[a[k + 1][1]:]}'
        else:
            dropped += 1
            s = s[:a[k][0]] + s[a[k + 2][0]:]
    texts[f] = s
wrong += [f'no call to keep in {fn} of {f}' for f, fn in KEEP - kept.keys()]

for fn, (f, *_) in SET.items():
    data = 'd' if f == 'lines' else 'data'
    once(f'{TR}/wasm/{f}.rs', ('low: u32, dwell_s: f32, turnaround_s: f32, ', 'low: u32, '),
         (f'        self.w.net.keep_odd_stands(id, &{data}, (dwell_s, turnaround_s));\n', ''))
once(f'{TR}/wasm/ferry.rs', (''' (`NEW_LINE` in app/src/game/newLine.ts); `dwell_s` and
    /// `turnaround_s`, here and on the bus's and trains' setters, count in tests alone (`Network::stands`).
''', ''' (`NEW_LINE` in app/src/game/newLine.ts).
'''))
once(f'{TR}/net/edit.rs', ('''    /// The times a line's setter is handed count in tests alone, where they aren't those line `id` has with `d`.
    pub(crate) fn keep_odd_stands(&mut self, id: u32, d: &LineData, times: (f32, f32)) {
        #[cfg(test)]
        {
            self.odd_stands.remove(&id);
            if self.stands(id, d, &d.stops) != times {
                self.odd_stands.insert(id, times);
            }
        }
        #[cfg(not(test))]
        let _ = (id, d, times);
    }
''', '''    /// Line `id` stands `s` seconds at a stop and where it turns back from now on, whatever its type, also where it is still
    /// to be made.
    #[cfg(test)]
    pub(crate) fn set_odd_stands(&mut self, id: u32, s: (f32, f32)) {
        self.odd_stands.insert(id, s);
    }
'''), ('        self.odd_stands.insert(id, s);\n        let mut d', '        self.set_odd_stands(id, s);\n        let mut d'))
once(f'{TR}/wasm/tests/util.rs', ('/// Sets ways, as (piece, slot, way), on those pieces alone.', '''impl TrackApi {
    /// `set_line_with_trains` for a test about how long a line stands: `times` are the seconds at a stop and where it turns
    /// back, in place of its type's (`Network::stands`). They stay with the line's id.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_line_timed(&mut self, id: u32, stops: &[u32], high: u32, medium: u32, low: u32, times: (f32, f32), cars: u8, colour: u32, name: String) -> u32 {
        self.w.net.set_odd_stands(id, times);
        self.set_line_with_trains(id, stops, high, medium, low, cars, colour, name)
    }
}

/// Sets ways, as (piece, slot, way), on those pieces alone.'''))
once(f'{TR}/wasm/tests/answer_tests.rs', ('    use crate::track::params::DEFAULT_DWELL_S;\n', ''))
once(f'{TR}/wasm/tests/fleet_tests.rs', ('// T-819: with a quick turnaround the open track', '// T-819: the open track'))
once('trainworld/app/src/workers/clockEdits.ts', ("      // (the two 0s, here and for a bus or ferry line, are times only the sim's own tests read)\n", ''))
once('trainworld/sim/src/bin/frontier.rs', ('TrainType, BUS_DWELL_S, BUS_TURN_S, ECONOMY', 'TrainType, ECONOMY'),
     ('        let spec = TrainType::of_line(tram as u8, TrainType::Train).spec();\n', ''))

if wrong: sys.exit('nothing written:\n' + '\n'.join(wrong))
for p, s in texts.items():
    if open(p, encoding='utf-8', newline='').read().replace('\r\n', '\n') != s:
        with open(p, 'w', encoding='utf-8', newline='\r\n' if p in crlf else '\n') as f: f.write(s)
print(f'{dropped} calls lost their times, {sum(kept.values())} keep them')
