# queued after the 324-patient TotalSegmentator retrain: extract GE-only cohort, train ResNet-18 on it, evaluate with clinical data
while (-not (Test-Path D:\BTP_PROJ_AFM\code\output\retrain_ts_done.txt)) { Start-Sleep 60 }
Set-Location D:\BTP_PROJ_AFM\code\src
$env:TOTALSEG_HOME_DIR = "E:\AI_Models\TotalSegmentator"; $env:COHORT = "cohort_ge.csv"
$need = (Import-Csv ..\output\cohort_ge.csv).case
for ($i = 0; $i -lt 30; $i++) {
    & ..\.venv\Scripts\python.exe -u -W ignore ts_extract.py *>> ..\output\ts_extract_ge.log
    $missing = @($need | ? { -not (Test-Path "..\output\patches_grid_ts\$_.npz") }).Count
    if ($missing -eq 0) { break }
    Start-Sleep 10
}
$env:GRID = "patches_grid_ts"; $env:EPOCHS = "15"
& ..\.venv\Scripts\python.exe -u train_patchwise.py resnet18 *> ..\output\patchwise_resnet18_ts_ge.log
& ..\.venv\Scripts\python.exe -u -W ignore ge_eval.py *> ..\output\ge_eval.log
"done" | Out-File ..\output\ge_done.txt
