# Samples per-process GPU dedicated/shared memory (WDDM perf counters) every N seconds.
# Shared usage > 0 on the NVIDIA adapter while dedicated is near the VRAM limit = sysmem fallback (spill).
param([string]$OutCsv, [int]$IntervalSec = 3)
"time,pid,luid,dedicated_mb,shared_mb" | Out-File -Encoding utf8 $OutCsv
while ($true) {
    try {
        $ded = (Get-Counter "\GPU Process Memory(*)\Dedicated Usage" -ErrorAction Stop).CounterSamples
        $sha = (Get-Counter "\GPU Process Memory(*)\Shared Usage" -ErrorAction Stop).CounterSamples
        $shaMap = @{}
        foreach ($s in $sha) { $shaMap[$s.InstanceName] = $s.CookedValue }
        $ts = (Get-Date).ToString("HH:mm:ss")
        foreach ($d in $ded) {
            if ($d.CookedValue -gt 200MB -or $shaMap[$d.InstanceName] -gt 200MB) {
                if ($d.InstanceName -match 'pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)') {
                    "{0},{1},{2},{3},{4}" -f $ts, $matches[1], $matches[2], [int]($d.CookedValue/1MB), [int]($shaMap[$d.InstanceName]/1MB) | Out-File -Append -Encoding utf8 $OutCsv
                }
            }
        }
    } catch {}
    Start-Sleep -Seconds $IntervalSec
}
