# One shard of the per-lobe pass (CPU only): runs lobe_pass.py for the cases with crc32(case) % Of == Shard, restarts it when it fails, crashes or
# STALLS (no log output for StallMinutes; an earlier run hung for good after a worker crash). lobe_pass.py is resumable, so a restart loses at most one patient.
param([int]$Shard = 0, [int]$Of = 1, [string]$Cohort = "cohort_lobe_dev.csv", [string]$Tag = "dev", [int]$StallMinutes = 12, [int]$MaxTries = 8)
Set-Location D:\BTP_PROJ_AFM\code\src
$py  = "D:\BTP_PROJ_AFM\code\.venv\Scripts\python.exe"
$log = "D:\BTP_PROJ_AFM\code\output\lobe_pass_${Tag}_s${Shard}.log"
$env:SHARD = "$Shard/$Of"
for ($try = 1; $try -le $MaxTries; $try++) {
    Add-Content -Path $log -Value ("{0} shard {1}/{2} start (try {3})" -f (Get-Date -Format s), $Shard, $Of, $try)
    $p = Start-Process -FilePath "cmd.exe" -ArgumentList "/c $py -u -W ignore lobe_pass.py $Cohort >> $log 2>&1" -PassThru -WindowStyle Hidden
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 30
        $idle = (New-TimeSpan -Start (Get-Item $log).LastWriteTime -End (Get-Date)).TotalMinutes
        if ($idle -gt $StallMinutes) {
            Add-Content -Path $log -Value ("{0} STALLED for {1:N0} min: killing and restarting" -f (Get-Date -Format s), $idle)
            & taskkill /PID $p.Id /T /F | Out-Null
            break
        }
    }
    $p.WaitForExit()
    if ($p.HasExited -and $p.ExitCode -eq 0) { break }
    Start-Sleep -Seconds 15
}
Add-Content -Path $log -Value ("{0} shard {1}/{2} launcher finished" -f (Get-Date -Format s), $Shard, $Of)
