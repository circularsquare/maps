# Keeps the lowest cores free for Anita's own work: lightweight safety net and self-healer for user apps (T-5179:
# runners pin themselves at startup via tools/win_pin.py and checks/cores.mjs so children inherit the pin from ms 0;
# this loop catches any stray unpinned process under claude.exe / gemini_agent.py and restores terminal hosts).
# The session's own claude.exe, the OpenConsole.exe above it and WindowsTerminal.exe run at AboveNormal on every core,
# since they draw her terminal (pinning it made typing lag 4 s).
# The orchestrator runs ONE loop for every session at takeover: -All -Loop 30 (each pass walks every claude.exe, so
# sessions started later are covered too). A second -All -Loop exits at once while one runs (named mutex), so running it twice is harmless.
#   powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/reserve_cores.ps1 -All -Loop 30
#   powershell -File trainworld/tools/ops/reserve_cores.ps1 [-Loop 30]        only the claude.exe this shell runs under
#   powershell -File trainworld/tools/ops/reserve_cores.ps1 -Root 1234        only another session's claude.exe
# Never touched, and never walked below: terminal hosts (a tab opened from this session makes WindowsTerminal.exe a
# descendant, and it hosts all her tabs), explorer, and any claude.exe (with -All each is a root of its own). Processes
# outside every claude.exe tree (her Chrome, apps) are never touched.
#   -WhatIf lists what would be pinned and changes nothing.
param([int]$Root = 0, [int]$Reserved = 2, [int]$Loop = 0, [switch]$WhatIf, [switch]$All, [switch]$Replace, [switch]$Top)
if ($Top) {
  $os = Get-CimInstance Win32_OperatingSystem
  $usedGB = [Math]::Round(($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / 1MB, 1)
  $totGB = [Math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
  Write-Output ("RAM: {0}/{1} GB used ({2}%)" -f $usedGB, $totGB, [Math]::Round(100 * $usedGB / $totGB, 0))
  $tTop = Get-CimInstance Win32_Process | Select-Object ProcessId, Name, WorkingSetSize, CommandLine
  $byId = @{}; foreach ($x in $tTop) { $byId[[int]$x.ProcessId] = $x }
  Write-Output "--- Top 15 by RAM (MB) ---"
  foreach ($p in ($tTop | Sort-Object WorkingSetSize -Descending | Select-Object -First 15)) {
    $aff = '?'; $pri = '?'
    try { $gp = Get-Process -Id ([int]$p.ProcessId) -ErrorAction Stop; $aff = ('0x{0:x}' -f [int64]$gp.ProcessorAffinity); $pri = $gp.PriorityClass } catch {}
    $cl = if ($p.CommandLine) { $p.CommandLine.Substring(0, [Math]::Min(90, $p.CommandLine.Length)) } else { '' }
    Write-Output ("{0,6} {1,-24} {2,6}MB  aff={3,-6} pri={4,-11} {5}" -f $p.ProcessId, $p.Name, [Math]::Round($p.WorkingSetSize/1MB), $aff, $pri, $cl)
  }
  Write-Output "--- Active CPU sample (1s) ---"
  $c1 = @{}; foreach ($gp in (Get-Process -ErrorAction SilentlyContinue)) { try { $c1[$gp.Id] = $gp.TotalProcessorTime.TotalSeconds } catch {} }
  Start-Sleep -Seconds 1
  $deltas = @()
  foreach ($gp in (Get-Process -ErrorAction SilentlyContinue)) {
    try {
      if ($c1.ContainsKey($gp.Id)) {
        $d = $gp.TotalProcessorTime.TotalSeconds - $c1[$gp.Id]
        if ($d -gt 0.05) {
          $aff = ('0x{0:x}' -f [int64]$gp.ProcessorAffinity)
          $deltas += [PSCustomObject]@{ Id=$gp.Id; Name=$gp.ProcessName; Pct=[Math]::Round($d*100,0); Aff=$aff; Pri=$gp.PriorityClass }
        }
      }
    } catch {}
  }
  foreach ($x in ($deltas | Sort-Object Pct -Descending | Select-Object -First 15)) {
    $cl = if ($byId.ContainsKey($x.Id) -and $byId[$x.Id].CommandLine) { $byId[$x.Id].CommandLine.Substring(0, [Math]::Min(80, $byId[$x.Id].CommandLine.Length)) } else { '' }
    Write-Output ("{0,6} {1,-24} {2,4}%CPU aff={3,-6} pri={4,-11} {5}" -f $x.Id, $x.Name, $x.Pct, $x.Aff, $x.Pri, $cl)
  }
  exit 0
}
$Skip = @('windowsterminal.exe','openconsole.exe','conhost.exe','wt.exe','explorer.exe','claude.exe','antigravity.exe','code.exe')
$IdleExes = @('cargo.exe','rustc.exe','wasm-pack.exe','wasm-opt.exe','lld.exe','lld-link.exe','rust-lld.exe','link.exe')
$LowIoExes = @('cargo.exe','rustc.exe','wasm-pack.exe','wasm-opt.exe','lld.exe','lld-link.exe','rust-lld.exe','link.exe','git.exe')

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class TwProcIo {
  [DllImport("ntdll.dll")]
  public static extern int NtSetInformationProcess(IntPtr hProcess, int infoClass, ref int value, int length);
  public static void SetVeryLowIo(IntPtr handle) {
    try { int v = 0; NtSetInformationProcess(handle, 33, ref v, 4); } catch {}
  }
}
"@ -ErrorAction SilentlyContinue

function Get-ProcMap {
  $m = @{}
  foreach ($gp in (Get-Process -ErrorAction SilentlyContinue)) { $m[$gp.Id] = $gp }
  return $m
}

# Windows reuses PIDs, so a ParentProcessId can name an unrelated newer process, and the links can form a loop (T-4695:
# the ancestor walk grew a list until it ran out of memory). A parent created after its child is no parent: that link is
# dropped, and every walk also keeps a seen-set.
function Get-Tree {
  $all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, Name, CreationDate, CommandLine
  $byId = @{}; $kids = @{}; $par = @{}
  foreach ($p in $all) { $byId[[int]$p.ProcessId] = $p }
  foreach ($p in $all) {
    $id = [int]$p.ProcessId; $pp = [int]$p.ParentProcessId
    if ($pp -eq $id -or -not $byId.ContainsKey($pp)) { continue }
    $q = $byId[$pp]
    if ($p.CreationDate -and $q.CreationDate -and $q.CreationDate -gt $p.CreationDate) { continue }
    $par[$id] = $pp
    if (-not $kids.ContainsKey($pp)) { $kids[$pp] = New-Object System.Collections.ArrayList }
    [void]$kids[$pp].Add($id)
  }
  return @{ byId = $byId; kids = $kids; par = $par }
}

$n = [Environment]::ProcessorCount
$allMask = ([int64]1 -shl $n) - 1
# Without -Reserved, the cores left free follow the ledger's cap each pass (her 11-25: "be fairly aggressive about 10
# core cap"): everything Claude sessions start runs on the top `cap` cores, so the cap holds even for work that never
# claimed; at least cores 0-1 stay hers.
$autoReserved = -not $PSBoundParameters.ContainsKey('Reserved')
$ledger = Join-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot))) 'cores.json'
function Update-Mask {
  if ($autoReserved) {
    $cap = 0
    try { $cap = [int]((Get-Content -Raw -LiteralPath $ledger -ErrorAction Stop | ConvertFrom-Json).cap) } catch {}
    $script:Reserved = if ($cap -gt 0) { [Math]::Max(2, [Math]::Min($n - 2, $n - $cap)) } else { 2 }
  }
  $script:mask = $allMask - (([int64]1 -shl $script:Reserved) - 1)
}
Update-Mask
$script:mutex = $null
if ($All -and $Loop -gt 0) {
  if ($Replace -and -not $WhatIf) {
    $t0 = Get-Tree
    $anc = @{ $PID = 1 }; $cur = $PID
    while ($cur -and $t0.par.ContainsKey($cur) -and -not $anc.ContainsKey([int]$t0.par[$cur])) {
      $cur = [int]$t0.par[$cur]; $anc[$cur] = 1
    }
    $old = @($t0.byId.Values |
      ? { -not $anc.ContainsKey([int]$_.ProcessId) -and ([string]$_.Name).ToLower() -in @('powershell.exe','pwsh.exe') -and $_.CommandLine -match 'reserve_cores\.ps1' -and $_.CommandLine -match '-Loop' })
    foreach ($o in $old) { try { Stop-Process -Id ([int]$o.ProcessId) -Force -ErrorAction SilentlyContinue } catch {} }
    if ($old.Count -gt 0) { Start-Sleep -Milliseconds 400 }
  }
  $script:mutex = New-Object System.Threading.Mutex($false, 'Local\trainworld_reserve_cores_all')
  $got = $false
  try { $got = $script:mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $got = $true }
  if (-not $got) { Write-Output 'another -All loop is already running; exiting'; exit 0 }
}

$t = Get-Tree
if (-not $All -and $Root -eq 0) {
  $id = $PID; $seen = @{}
  while ($id -and $t.byId.ContainsKey($id) -and $t.byId[$id].Name -ne 'claude.exe' -and -not $seen.ContainsKey($id)) { $seen[$id] = 1; $id = [int]$t.par[$id] }
  if (-not $id -or -not $t.byId.ContainsKey($id)) { Write-Output 'no claude.exe above this shell'; exit 1 }
  $Root = $id
}

# One session: its claude.exe and the OpenConsole.exe / WindowsTerminal.exe above it run at AboveNormal (her typing
# path); everything below it is pinned. Adds to $script:pinned / $script:refused.
function Invoke-Session($t, [int]$Root, $wtAll) {
  $boost = New-Object System.Collections.ArrayList
  $a = $Root; $up = @{}
  while ($a -and $t.byId.ContainsKey($a) -and -not $up.ContainsKey($a)) {
    $up[$a] = 1
    if (@('openconsole.exe','windowsterminal.exe') -contains ([string]$t.byId[$a].Name).ToLower()) { [void]$boost.Add($a) }
    $a = [int]$t.par[$a]
  }
  if (-not ($boost | ? { $t.byId[$_].Name -eq 'WindowsTerminal.exe' })) { foreach ($w in $wtAll) { [void]$boost.Add($w) } }
  if (-not $WhatIf) { try { $r = Get-Process -Id $Root -ErrorAction Stop; $r.ProcessorAffinity = [IntPtr]$allMask; $r.PriorityClass = 'AboveNormal' } catch {} }
  foreach ($b in $boost) {
    if ($WhatIf) { Write-Output ('would raise {0} {1} to AboveNormal' -f $b, $t.byId[$b].Name); continue }
    try { $bp = Get-Process -Id $b -ErrorAction Stop; $bp.ProcessorAffinity = [IntPtr]$allMask; $bp.PriorityClass = 'AboveNormal' } catch {}
  }
  $done = 0; $failed = 0
  $queue = New-Object System.Collections.Queue
  $down = @{ $Root = 1 }
  if ($t.kids.ContainsKey($Root)) { foreach ($k in $t.kids[$Root]) { $queue.Enqueue($k) } }
  while ($queue.Count) {
    $id = $queue.Dequeue()
    if ($down.ContainsKey($id)) { continue }; $down[$id] = 1
    $nm = if ($t.byId.ContainsKey($id)) { [string]$t.byId[$id].Name } else { '' }
    if ($Skip -contains $nm.ToLower()) { continue }
    if ($WhatIf) { Write-Output ("would pin {0} {1} (session {2})" -f $id, $nm, $Root) }
    try {
      $pr = $script:procMap[$id]; if (-not $pr) { throw "gone" }
      if ($WhatIf) { $done++; continue }
      $nl = $nm.ToLower()
      $wantPri = if ($IdleExes -contains $nl) { 'Idle' } else { 'BelowNormal' }
      if ([int64]$pr.ProcessorAffinity -band (([int64]1 -shl $Reserved) - 1)) { $pr.ProcessorAffinity = [IntPtr]$mask }
      if ($wantPri -eq 'Idle') {
        if ($pr.PriorityClass -ne 'Idle') { $pr.PriorityClass = 'Idle' }
      } elseif ($pr.PriorityClass -ne 'BelowNormal' -and $pr.PriorityClass -ne 'Idle') {
        $pr.PriorityClass = 'BelowNormal'
      }
      if ($LowIoExes -contains $nl) { [TwProcIo]::SetVeryLowIo($pr.Handle) }
      $done++
    } catch { $failed++ }
    if ($t.kids.ContainsKey($id)) { foreach ($k in $t.kids[$id]) { $queue.Enqueue($k) } }
  }
  foreach ($k in $down.Keys) { $script:agentSeen[$k] = 1 }
  $script:pinned += $done; $script:refused += $failed
}

# Every terminal host and claude.exe goes back on every core at AboveNormal each pass (T-4623): a hold or an old
# narrower pin can leave them on cores 2-11, which made her typing lag. Only changes one that is off.
function Invoke-Terminals {
  foreach ($p in (Get-Process -Name WindowsTerminal, OpenConsole, claude -ErrorAction SilentlyContinue)) {
    if ($WhatIf) { continue }
    try {
      if ([int64]$p.ProcessorAffinity -ne $allMask) { $p.ProcessorAffinity = [IntPtr]$allMask }
      if ($p.PriorityClass -ne 'AboveNormal') { $p.PriorityClass = 'AboveNormal' }
    } catch {}
  }
}

# Pin a set of root PIDs and all of their descendants off the reserved cores (Idle for compilers, BelowNormal for rest).
function Invoke-PinRoots($t, [int[]]$rootIds, [string]$label, [hashtable]$seen) {
  $queue = New-Object System.Collections.Queue
  foreach ($i in $rootIds) { if ($i -gt 0 -and $i -ne $PID) { $queue.Enqueue($i) } }
  while ($queue.Count) {
    $id = $queue.Dequeue()
    if ($seen.ContainsKey($id)) { continue }; $seen[$id] = 1
    $script:agentSeen[$id] = 1
    if ($id -eq $PID) { continue }
    $nm = if ($t.byId.ContainsKey($id)) { [string]$t.byId[$id].Name } else { '' }
    if ($Skip -contains $nm.ToLower()) { continue }
    $nl = $nm.ToLower()
    $wantPri = if ($IdleExes -contains $nl) { 'Idle' } else { 'BelowNormal' }
    if ($WhatIf) { Write-Output ("would pin {0} {1} ({2}, {3})" -f $id, $nm, $label, $wantPri); $script:pinned++ }
    elseif ($nm) {
      try {
        $pr = $script:procMap[$id]; if (-not $pr) { throw "gone" }
        if ([int64]$pr.ProcessorAffinity -band (([int64]1 -shl $Reserved) - 1)) { $pr.ProcessorAffinity = [IntPtr]$mask }
        if ($wantPri -eq 'Idle') {
          if ($pr.PriorityClass -ne 'Idle') { $pr.PriorityClass = 'Idle' }
        } elseif ($pr.PriorityClass -ne 'BelowNormal' -and $pr.PriorityClass -ne 'Idle') {
          $pr.PriorityClass = 'BelowNormal'
        }
        if ($LowIoExes -contains $nl) { [TwProcIo]::SetVeryLowIo($pr.Handle) }
        $script:pinned++
      } catch { $script:refused++ }
    }
    if ($t.kids.ContainsKey($id)) { foreach ($k in $t.kids[$id]) { $queue.Enqueue($k) } }
  }
}

# Heal any non-agent user process left stranded on a narrow affinity mask (e.g. 0xfff from an earlier bench_hold run)
# back to all cores, unless bench_hold.ps1 is actively holding cores right now. Never changes their PriorityClass.
function Invoke-HealUserApps($t) {
  $benchActive = @($t.byId.Values | ? { $_.CommandLine -match 'bench_hold\.ps1' }).Count -gt 0
  if ($benchActive) { return }
  foreach ($id in $script:procMap.Keys) {
    if ($script:agentSeen.ContainsKey($id) -or $id -eq $PID) { continue }
    try {
      $pr = $script:procMap[$id]
      if ([int64]$pr.ProcessorAffinity -ne $allMask) {
        if ($WhatIf) { Write-Output ("would restore {0} {1} affinity 0x{2:x} -> 0x{3:x}" -f $id, $pr.ProcessName, [int64]$pr.ProcessorAffinity, $allMask) }
        else { $pr.ProcessorAffinity = [IntPtr]$allMask }
        $script:healed++
      }
    } catch {}
  }
}

# Pin work that is not under a claude.exe tree: Gemini runners, cores.json claims, detached %TEMP%\tw-play\*.json
# browsers, Playwright/headless Chrome, and Antigravity-spawned trainworld builds/checks/tools.
function Invoke-Runners($t) {
  $seen = @{}
  $runnerIds = New-Object System.Collections.ArrayList
  $chromeIds = New-Object System.Collections.ArrayList
  $buildIds = New-Object System.Collections.ArrayList
  $claimIds = New-Object System.Collections.ArrayList
  $twPlayIds = New-Object System.Collections.ArrayList

  try {
    $led = Get-Content -Raw -LiteralPath $ledger -ErrorAction Stop | ConvertFrom-Json
    if ($led.claims) {
      foreach ($c in $led.claims) { if ($c.pid) { [void]$claimIds.Add([int]$c.pid) } }
    }
  } catch {}

  $twPlayDir = Join-Path ([IO.Path]::GetTempPath()) 'tw-play'
  if (Test-Path -LiteralPath $twPlayDir) {
    foreach ($f in (Get-ChildItem -LiteralPath $twPlayDir -Filter '*.json' -ErrorAction SilentlyContinue)) {
      try {
        $obj = Get-Content -Raw -LiteralPath $f.FullName -ErrorAction Stop | ConvertFrom-Json
        foreach ($prop in $obj.PSObject.Properties) {
          if ($prop.Name -match 'pid' -and $prop.Value -is [ValueType]) {
            $v = [int]$prop.Value; if ($v -gt 0) { [void]$twPlayIds.Add($v) }
          }
        }
      } catch {}
    }
  }

  foreach ($p in $t.byId.Values) {
    $id = [int]$p.ProcessId
    if ($id -eq $PID) { continue }
    $nm = ([string]$p.Name).ToLower()
    $cl = [string]$p.CommandLine
    if (-not $cl) { continue }
    if ($nm -eq 'python.exe' -and $cl -match 'gemini_agent\.py"?\s+run\b') {
      [void]$runnerIds.Add($id)
    } elseif ($nm -in @('chrome.exe','chromium.exe','msedge.exe','chrome-headless-shell.exe') -and
              $cl -match '--headless|ms-playwright|tw-play|playwright_chromiumdev_profile') {
      [void]$chromeIds.Add($id)
    } elseif (($nm -in @('cargo.exe','rustc.exe','wasm-pack.exe','wasm-opt.exe','lld.exe','lld-link.exe','rust-lld.exe','link.exe') -and
               $cl -match 'trainworld|\.tw-trees|\.tw-snap|trainworld[-_]sim') -or
              ($nm -in @('node.exe','esbuild.exe','python.exe') -and
               $cl -match 'trainworld[/\\](?:checks|tools|pipeline|board|app|mcp)[/\\]|\.tw-trees[/\\]|agent-tree\.mjs|dev-nowatch\.mjs|play\.mjs|snap8800\.py|claude_audit\.py|claude_play\.py|agent_cargo\.py|world_run\.py|rebuildq\.py') -or
              ($nm -eq 'git.exe' -and $cl -match '\.tw-trees|\b(?:gc|repack|pack-objects)\b')) {
      [void]$buildIds.Add($id)
    }
  }

  Invoke-PinRoots $t ([int[]]$runnerIds) 'gemini runner' $seen
  Invoke-PinRoots $t ([int[]]$claimIds) 'cores.json claim' $seen
  Invoke-PinRoots $t ([int[]]$twPlayIds) 'tw-play' $seen
  Invoke-PinRoots $t ([int[]]$chromeIds) 'headless chrome' $seen
  Invoke-PinRoots $t ([int[]]$buildIds) 'trainworld build/tool' $seen
}

try {
  try { $self = Get-Process -Id $PID; $self.ProcessorAffinity = [IntPtr]$mask; $self.PriorityClass = 'BelowNormal' } catch {}
  while ($true) {
   try {
    Update-Mask
    $script:procMap = Get-ProcMap
    $wt = @(Get-Process -Name WindowsTerminal -ErrorAction SilentlyContinue | % { [int]$_.Id })
    if ($All) { $roots = @($t.byId.Keys | ? { $t.byId[$_].Name -eq 'claude.exe' } | sort) }
    else {
      if (-not $t.byId.ContainsKey($Root) -or $t.byId[$Root].Name -ne 'claude.exe') { Write-Output "root $Root gone"; exit 0 }
      $roots = @($Root)
    }
    $script:pinned = 0; $script:refused = 0; $script:healed = 0; $script:agentSeen = @{}
    foreach ($r in $roots) { Invoke-Session $t $r $wt }
    if ($All) { Invoke-Runners $t; Invoke-Terminals; Invoke-HealUserApps $t }
    $done = $script:pinned; $failed = $script:refused; $healed = $script:healed
    if ($Loop -le 0) {
      Write-Output ("{0} claude.exe above normal on all cores ({1}); {2} agent processes on cores {3}-{4} ({5} gone or refused); {6} user processes restored to all cores" -f $roots.Count, ($roots -join ','), $done, $Reserved, ($n - 1), $failed, $healed)
      break
    }
   } catch {
    if ($Loop -le 0) { throw }
    Write-Output ("{0} pass failed: {1}" -f (Get-Date -Format s), $_.Exception.Message)
   }
    Start-Sleep -Seconds $Loop
    $t = Get-Tree
  }
} finally { if ($script:mutex) { try { $script:mutex.ReleaseMutex() } catch {} } }
