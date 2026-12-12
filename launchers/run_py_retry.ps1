# Run one Python script from src\ with automatic restart (transient CUDA errors, crashes). The scripts launched this way are resumable, so a restart loses little.
# Usage: powershell -File run_py_retry.ps1 -Script fm_embed_cache.py -ScriptArgs "ctfm" -Log D:\...\output\fm_ctfm_cache.log   (environment variables are inherited)
param([string]$Script, [string]$ScriptArgs = "", [string]$Log, [int]$MaxTries = 6)
Set-Location D:\BTP_PROJ_AFM\code\src
$py = "D:\BTP_PROJ_AFM\code\.venv\Scripts\python.exe"
for ($try = 1; $try -le $MaxTries; $try++) {
    Add-Content -Path $Log -Value ("{0} {1} start (try {2})" -f (Get-Date -Format s), $Script, $try)
    $p = Start-Process -FilePath cmd.exe -ArgumentList "/c $py -u -W ignore $Script $ScriptArgs >> $Log 2>&1" -PassThru -Wait -WindowStyle Hidden
    if ($p.ExitCode -eq 0) { break }
    Add-Content -Path $Log -Value ("{0} {1} exited with code {2}; restarting in 20 s" -f (Get-Date -Format s), $Script, $p.ExitCode)
    Start-Sleep -Seconds 20
}
Add-Content -Path $Log -Value ("{0} {1} launcher finished" -f (Get-Date -Format s), $Script)
