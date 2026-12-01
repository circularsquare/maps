# Keeps the lowest cores free for Anita's own work: everything a Claude session starts (agents' builds, browsers,
# Vite, checks) is pinned to the other cores at below-normal priority. The session's own claude.exe, the OpenConsole.exe
# above it and WindowsTerminal.exe run at AboveNormal on every core, since they draw her terminal (pinning it made typing lag 4 s). New children start unpinned,
# so the orchestrator runs ONE loop for every session at takeover: -All -Loop 30 (each pass walks every claude.exe, so
# sessions started later are covered too). A second -All -Loop exits at once while one runs (named mutex), so running it twice is harmless.
#   powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/reserve_cores.ps1 -All -Loop 30
#   powershell -File trainworld/tools/ops/reserve_cores.ps1 [-Loop 30]        only the claude.exe this shell runs under
#   powershell -File trainworld/tools/ops/reserve_cores.ps1 -Root 1234        only another session's claude.exe
# Never touched, and never walked below: terminal hosts (a tab opened from this session makes WindowsTerminal.exe a
# descendant, and it hosts all her tabs), explorer, and any claude.exe (with -All each is a root of its own). Processes
# outside every claude.exe tree (her Chrome, apps) are never touched.
#   -WhatIf lists what would be pinned and changes nothing.
param([int]$Root = 0, [int]$Reserved = 2, [int]$Loop = 0, [switch]$WhatIf, [switch]$All)
$Skip = @('windowsterminal.exe','openconsole.exe','conhost.exe','wt.exe','explorer.exe','claude.exe')

# Windows reuses PIDs, so a ParentProcessId can name an unrelated newer process, and the links can form a loop (T-4695:
# the ancestor walk grew a list until it ran out of memory). A parent created after its child is no parent: that link is
# dropped, and every walk also keeps a seen-set.
function Get-Tree {
  $all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, Name, CreationDate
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
      $pr = Get-Process -Id $id -ErrorAction Stop
      if ($WhatIf) { $done++; continue }
      if ([int64]$pr.ProcessorAffinity -band (([int64]1 -shl $Reserved) - 1)) { $pr.ProcessorAffinity = [IntPtr]$mask }
      if ($pr.PriorityClass -ne 'BelowNormal' -and $pr.PriorityClass -ne 'Idle') { $pr.PriorityClass = 'BelowNormal' }
      $done++
    } catch { $failed++ }
    if ($t.kids.ContainsKey($id)) { foreach ($k in $t.kids[$id]) { $queue.Enqueue($k) } }
  }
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

# Gemini code agents (tools/gemini_agent.py run) break away from the shell that started them, so no claude.exe is above
# them: pin each runner and everything under it the same way.
function Invoke-Runners($t) {
  $ids = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    ? { $_.CommandLine -match 'gemini_agent\.py"?\s+run\b' } | % { [int]$_.ProcessId })
  $queue = New-Object System.Collections.Queue
  foreach ($i in $ids) { $queue.Enqueue($i) }
  $seen = @{}
  while ($queue.Count) {
    $id = $queue.Dequeue()
    if ($seen.ContainsKey($id)) { continue }; $seen[$id] = 1
    $nm = if ($t.byId.ContainsKey($id)) { [string]$t.byId[$id].Name } else { '' }
    if ($Skip -contains $nm.ToLower()) { continue }
    if ($WhatIf) { Write-Output ("would pin {0} {1} (gemini runner)" -f $id, $nm) }
    elseif ($nm) {
      try {
        $pr = Get-Process -Id $id -ErrorAction Stop
        if ([int64]$pr.ProcessorAffinity -band (([int64]1 -shl $Reserved) - 1)) { $pr.ProcessorAffinity = [IntPtr]$mask }
        if ($pr.PriorityClass -ne 'BelowNormal' -and $pr.PriorityClass -ne 'Idle') { $pr.PriorityClass = 'BelowNormal' }
        $script:pinned++
      } catch { $script:refused++ }
    }
    if ($t.kids.ContainsKey($id)) { foreach ($k in $t.kids[$id]) { $queue.Enqueue($k) } }
  }
}

try {
  while ($true) {
   try {
    Update-Mask
    $wt = @(Get-Process -Name WindowsTerminal -ErrorAction SilentlyContinue | % { [int]$_.Id })
    if ($All) { $roots = @($t.byId.Keys | ? { $t.byId[$_].Name -eq 'claude.exe' } | sort) }
    else {
      if (-not $t.byId.ContainsKey($Root) -or $t.byId[$Root].Name -ne 'claude.exe') { Write-Output "root $Root gone"; exit 0 }
      $roots = @($Root)
    }
    $script:pinned = 0; $script:refused = 0
    foreach ($r in $roots) { Invoke-Session $t $r $wt }
    if ($All) { Invoke-Runners $t; Invoke-Terminals }
    $done = $script:pinned; $failed = $script:refused
    if ($Loop -le 0) {
      Write-Output ("{0} claude.exe above normal on all cores ({1}); {2} processes under them on cores {3}-{4} at below normal ({5} gone or refused)" -f $roots.Count, ($roots -join ','), $done, $Reserved, ($n - 1), $failed)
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
