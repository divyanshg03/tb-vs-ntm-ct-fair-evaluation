Set-Location D:\BTP_PROJ_AFM\code\src
$env:TOTALSEG_HOME_DIR = "E:\AI_Models\TotalSegmentator"
for ($i = 0; $i -lt 30; $i++) {
    & ..\.venv\Scripts\python.exe -u -W ignore ts_extract.py *>> ..\output\ts_extract.log
    if ((Get-ChildItem ..\output\patches_grid_ts -Filter *.npz -ErrorAction SilentlyContinue | ? { $_.Name -notlike "*.tmp.npz" }).Count -ge 324) { break }
    Start-Sleep 10
}
"done" | Out-File ..\output\ts_done.txt
