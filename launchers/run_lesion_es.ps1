# lesion-tile ResNet-18 on the GE-only cohort with early stopping (max 30 epochs, patience 6, epoch chosen on an inner 15% validation split), then eval
Set-Location D:\BTP_PROJ_AFM\code\src
$env:COHORT = "cohort_ge.csv"; $env:GRID = "patches_grid_ts"; $env:LESION = "0.1"; $env:EPOCHS = "30"; $env:EARLY = "6"
& ..\.venv\Scripts\python.exe -u train_patchwise.py resnet18 *> ..\output\patchwise_resnet18_ts_ge_lesion_es.log
$env:IMG_TAG = "resnet18_ts_ge_lesion_es"
& ..\.venv\Scripts\python.exe -u -W ignore ge_eval.py *> ..\output\ge_eval_lesion_es.log
"done" | Out-File ..\output\lesion_es_done.txt
