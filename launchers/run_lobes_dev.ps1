# Per-lobe pass on the 279 DEV patients (CPU only), $Shards passes side by side (each pass is limited by single-threaded stages and needs ~4 GB RAM at peak),
# then the evaluation. Resumable: re-running skips finished patients. Progress: output\lobe_pass_dev_s0.log, _s1.log. Finished marker: output\lobes_dev_done.txt
# (the 127 locked-test patients are NOT processed here; their features are only needed for the single final evaluation)
param([int]$Shards = 2)
Set-Location D:\BTP_PROJ_AFM\code\src
$env:THREADS = "8"; $env:SEG_THREADS = "8"
$py = "D:\BTP_PROJ_AFM\code\.venv\Scripts\python.exe"
$procs = @()
for ($k = 0; $k -lt $Shards; $k++) {
    $procs += Start-Process -FilePath powershell -PassThru -WindowStyle Hidden -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "D:\BTP_PROJ_AFM\code\launchers\run_lobes_shard.ps1",
        "-Shard", $k, "-Of", $Shards, "-Cohort", "cohort_lobe_dev.csv", "-Tag", "dev")
    Start-Sleep -Seconds 30                                   # stagger the passes so their memory peaks do not coincide
}
$procs | Wait-Process
$missing = @((Import-Csv ..\output\cohort_lobe_dev.csv) | ? { -not (Test-Path "..\output\lobe_feats\$($_.case).json") }).Count
cmd /c "$py -u -W ignore lobe_eval.py > ..\output\lobe_eval.log 2>&1"
"done; patients without features: $missing" | Out-File ..\output\lobes_dev_done.txt
