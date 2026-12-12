param($docx, $pdf)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$d = $w.Documents.Open($docx, $false, $true)
$d.Repaginate()
$pages = $d.ComputeStatistics(2)
$d.ExportAsFixedFormat($pdf, 17)
$d.Close($false); $w.Quit()
"pages: $pages"
