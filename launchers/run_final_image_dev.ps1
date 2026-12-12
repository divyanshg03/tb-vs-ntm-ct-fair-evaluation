# Dev-only image model (GPU) with automatic restart. final_image.py is resumable per fold (output\final_image\oof_fold*.csv), so a transient
# CUDA/cuDNN error (seen once, in fold 4 after 75 minutes: CUDNN_STATUS_INTERNAL_ERROR) costs at most one fold instead of the whole run.
Set-Location D:\BTP_PROJ_AFM\code\src
$py  = "D:\BTP_PROJ_AFM\code\.venv\Scripts\python.exe"
$log = "D:\BTP_PROJ_AFM\code\output\final_image_dev.log"
for ($try = 1; $try -le 6; $try++) {
    Add-Content -Path $log -Value ("{0} final_image dev start (try {1})" -f (Get-Date -Format s), $try)
    $p = Start-Process -FilePath cmd.exe -ArgumentList "/c $py -u -W ignore final_image.py dev >> $log 2>&1" -PassThru -Wait -WindowStyle Hidden
    if ($p.ExitCode -eq 0) { break }
    Add-Content -Path $log -Value ("{0} final_image dev exited with code {1}; restarting in 20 s" -f (Get-Date -Format s), $p.ExitCode)
    Start-Sleep -Seconds 20
}
Add-Content -Path $log -Value ("{0} final_image dev launcher finished" -f (Get-Date -Format s))
