# automatic-lesion pipeline on the GE-only cohort: masks -> lesion-tile ResNet-18 (same folds/settings as the 0.70 baseline) -> eval
Set-Location D:\BTP_PROJ_AFM\code\src
$env:COHORT = "cohort_ge.csv"
for ($i = 0; $i -lt 10; $i++) {
    & ..\.venv\Scripts\python.exe -u -W ignore lesion_auto.py *>> ..\output\lesion_auto.log
    $missing = @((Import-Csv ..\output\cohort_ge.csv).case | ? { -not (Test-Path "..\output\lesion_auto\$_.npz") }).Count
    if ($missing -eq 0) { break }
    Start-Sleep 10
}
$env:GRID = "patches_grid_ts"; $env:EPOCHS = "15"; $env:LESION = "0.1"
& ..\.venv\Scripts\python.exe -u train_patchwise.py resnet18 *> ..\output\patchwise_resnet18_ts_ge_lesion.log
$env:IMG_TAG = "resnet18_ts_ge_lesion"
& ..\.venv\Scripts\python.exe -u -W ignore ge_eval.py *> ..\output\ge_eval_lesion.log
"done" | Out-File ..\output\lesion_done.txt
