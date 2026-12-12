$env:SET = "_lesion"
$env:EPOCHS = "12"
Set-Location D:\BTP_PROJ_AFM\code\src
& ..\.venv\Scripts\python.exe -u big_net.py *> ..\output\big_net_lesion.log
