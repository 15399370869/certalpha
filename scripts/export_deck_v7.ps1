$ErrorActionPreference = 'Stop'
$src = "$env:CERTALPHA_REPO_ROOT\submission_assets\CertAlpha_路演_v3.pptx"
$dst = "$env:CERTALPHA_REPO_ROOT\submission_assets\deck_v7.pdf"
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($src, $true, $false, $false)
$pres.SaveAs($dst, 32)
$pres.Close()
$pp.Quit()
Write-Output "EXPORTED $dst"
