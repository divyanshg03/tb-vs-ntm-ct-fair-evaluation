param($pptx, $outdir)
New-Item -ItemType Directory -Force $outdir | Out-Null
$p = New-Object -ComObject PowerPoint.Application
$d = $p.Presentations.Open($pptx, $true, $false, $false)
"slides: $($d.Slides.Count)"
$d.Export($outdir, "PNG", 1600, 900)
$d.Close(); $p.Quit()
