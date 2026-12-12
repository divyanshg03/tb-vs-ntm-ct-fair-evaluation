Set-Location D:\BTP_PROJ_AFM\code\src
foreach ($s in @("", "_lesion")) {
    $env:SET = $s
    & ..\.venv\Scripts\python.exe -u lasso_pipeline.py *>> ..\output\lasso$s.log
}
"done" | Out-File ..\output\lasso_done.txt
