# waits for TotalSegmentator tiling to finish, then retrains ResNet-18 on the new tiles (same folds, same 15 epochs as the classical run)
while (-not (Test-Path D:\BTP_PROJ_AFM\code\output\ts_done.txt)) { Start-Sleep 60 }
Set-Location D:\BTP_PROJ_AFM\code\src
$env:GRID = "patches_grid_ts"; $env:EPOCHS = "15"
& ..\.venv\Scripts\python.exe -u train_patchwise.py resnet18 *> ..\output\patchwise_resnet18_ts.log
"done" | Out-File ..\output\retrain_ts_done.txt
