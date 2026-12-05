param(
    [ValidateSet('Renderer','Speech')]
    [string]$Workload = 'Renderer'
)

# Incremental planning reserves for a fresh process and owned WebEngine child.
# Cold speech also reserves room for both local engines. The expanded probe
# consumed roughly 2.5 GiB of system commit between preflight and guard stop.
# Allow additional headroom for allocations between observations. Poll
# during a running probe and stop at the original 90% / 2 GiB limits.
$reserve = if ($Workload -eq 'Speech') { 3072MB } else { 1024MB }
$samples = Get-Counter '\Memory\Committed Bytes','\Memory\Commit Limit','\Memory\Available MBytes' -ErrorAction Stop
$sample = $samples.CounterSamples
$commit = [double]$sample[0].CookedValue
$limit = [double]$sample[1].CookedValue
$available = [double]$sample[2].CookedValue * 1MB
if ($limit -le 0) { throw 'Windows returned an invalid system commit limit.' }
$commitMargin = .90 * $limit - $commit
$physicalMargin = $available - 2GB
$allowed = $commitMargin -gt $reserve -and $physicalMargin -ge $reserve
[ordered]@{
    workload = $Workload
    allowed = $allowed
    committed_bytes = [long]$commit
    commit_limit_bytes = [long]$limit
    commit_percent = [Math]::Round(100 * $commit / $limit, 3)
    available_mib = [Math]::Round($available / 1MB, 1)
    commit_margin_to_guard_mib = [Math]::Round($commitMargin / 1MB, 1)
    physical_margin_to_guard_mib = [Math]::Round($physicalMargin / 1MB, 1)
    incremental_reserve_mib = $reserve / 1MB
} | ConvertTo-Json
if (-not $allowed) { exit 1 }
exit 0
