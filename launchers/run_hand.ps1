Set-Location D:\BTP_PROJ_AFM\code\src
foreach ($s in @("_lesion", "")) {
    $env:SET = $s
    & ..\.venv\Scripts\python.exe -u handcrafted.py *>> ..\output\hand$s.log
}
"done" | Out-File ..\output\hand_done.txt
