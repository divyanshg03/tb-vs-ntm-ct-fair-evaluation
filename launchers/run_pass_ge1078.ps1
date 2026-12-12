# Per-patient CPU pass (lobes, body features, v2 tiles) over ALL 1,078 GE-scanner patients, $Shards passes side by side, each restarting itself on crash or stall.
# Resumable. Progress: output\lobe_pass_ge1078_s0.log, _s1.log. Finished marker: output\pass_ge1078_done.txt
param([int]$Shards = 2)
Set-Location D:\BTP_PROJ_AFM\code\src
$env:THREADS = "8"; $env:SEG_THREADS = "8"
$procs = @()
for ($k = 0; $k -lt $Shards; $k++) {
    $procs += Start-Process -FilePath powershell -PassThru -WindowStyle Hidden -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "D:\BTP_PROJ_AFM\code\launchers\run_lobes_shard.ps1",
        "-Shard", $k, "-Of", $Shards, "-Cohort", "cohort_ge1078.csv", "-Tag", "ge1078", "-MaxTries", 12)
    Start-Sleep -Seconds 30                                   # stagger the passes so their memory peaks do not coincide
}
$procs | Wait-Process
"done" | Out-File ..\output\pass_ge1078_done.txt
