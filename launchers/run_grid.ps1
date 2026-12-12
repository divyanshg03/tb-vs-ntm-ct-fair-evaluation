$env:PATCH_MODE = "grid"; $env:WORKERS = "2"
Set-Location D:\BTP_PROJ_AFM\code\src
for ($i = 0; $i -lt 20; $i++) {
    & ..\.venv\Scripts\python.exe -u stream_extract.py *>> ..\output\stream_grid.log
    if ((Get-ChildItem ..\output\patches_grid -Filter *.npz -ErrorAction SilentlyContinue).Count -ge 324) { break }
    Start-Sleep 5
}
"done" | Out-File ..\output\grid_done.txt
