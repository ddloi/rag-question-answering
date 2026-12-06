# Refresh caption numbers, TOC and lists of tables/figures in Word.
# Usage: powershell -ExecutionPolicy Bypass -File docs/BaoCao/update_fields.ps1 <path-to-docx> [-PdfPath <file.pdf>]
# No PDF is written unless -PdfPath is given (e.g. a temporary file for a visual check).
# Safe with a Word window already open: only the document opened here is closed, and Word quits only if
# this script started the instance (no other documents open).
param([Parameter(Mandatory = $true)][string]$DocPath, [string]$PdfPath)
$full = (Resolve-Path $DocPath).Path
$word = New-Object -ComObject Word.Application
$othersOpen = $word.Documents.Count
if ($othersOpen -eq 0) { $word.Visible = $false }
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($full, $false, $false, $false)
    $null = $doc.Fields.Update()                      # SEQ caption numbers in the body
    foreach ($toc in $doc.TablesOfContents) { $null = $toc.Update() }
    foreach ($tof in $doc.TablesOfFigures) { $null = $tof.Update() }
    $null = $doc.Fields.Update()                      # page references after the lists grew
    $doc.Save()
    if ($PdfPath) { $doc.ExportAsFixedFormat($PdfPath, 17) }   # 17 = wdExportFormatPDF
    Write-Output ("pages=" + $doc.ComputeStatistics(2) + $(if ($PdfPath) { " pdf=" + $PdfPath } else { "" }))
    $doc.Close($false)
}
finally {
    if ($othersOpen -eq 0 -and $word.Documents.Count -eq 0) { $word.Quit() }
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
