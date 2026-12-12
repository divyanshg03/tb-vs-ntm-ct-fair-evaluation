Set-Location D:\BTP_PROJ_AFM\code\src
& ..\.venv\Scripts\python.exe -u seg_compare.py TB/TB_020 NTM/Case_001 *> ..\output\seg_test\compare.log
"done" | Out-File ..\output\seg_test\compare_done.txt
