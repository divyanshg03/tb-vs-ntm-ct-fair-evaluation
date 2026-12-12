Set-Location D:\BTP_PROJ_AFM\code\src
$ep = @{ resnet18 = "15"; custom = "40"; densenet121 = "12" }
foreach ($a in @("resnet18", "custom", "densenet121")) {
    $env:EPOCHS = $ep[$a]
    & ..\.venv\Scripts\python.exe -u train_patchwise.py $a *> ..\output\patchwise_$a.log
}
"done" | Out-File ..\output\patchwise_done.txt
