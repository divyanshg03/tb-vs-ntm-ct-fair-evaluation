Set-Location D:\BTP_PROJ_AFM\code\src
$env:EPOCHS = "12"
& ..\.venv\Scripts\python.exe -u train_patchwise.py densenet121 *> ..\output\patchwise_densenet121.log
"done" | Out-File ..\output\patchwise_done.txt
