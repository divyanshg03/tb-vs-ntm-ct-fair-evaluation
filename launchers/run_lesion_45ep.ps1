# lesion-tile ResNet-18 on the GE-only cohort, 45 epochs (user request), then eval with clinical data
Set-Location D:\BTP_PROJ_AFM\code\src
$env:COHORT = "cohort_ge.csv"; $env:GRID = "patches_grid_ts"; $env:EPOCHS = "45"; $env:LESION = "0.1"
& ..\.venv\Scripts\python.exe -u train_patchwise.py resnet18 *> ..\output\patchwise_resnet18_ts_ge_lesion.log
$env:IMG_TAG = "resnet18_ts_ge_lesion"
& ..\.venv\Scripts\python.exe -u -W ignore ge_eval.py *> ..\output\ge_eval_lesion.log
"done" | Out-File ..\output\lesion_done.txt
