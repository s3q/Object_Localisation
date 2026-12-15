# Phase 8: export the Word report and the PowerPoint slides to PDF with Microsoft Office.
#   powershell -ExecutionPolicy Bypass -File tools\to_pdf.ps1 [report|slides]
# Save and close the files in Office first. Three lessons are built in:
# - Work on local copies (Word can hang on files in a synchronised OneDrive folder).
# - Pass plain strings to Office in a background job (a path from Join-Path is a wrapped object, on which SaveAs2 never returned).
# - Never end an Office program that shows a document of the user: a file opened meanwhile can land in the hidden program started here.
param([string]$What = 'all')
$sub = "$(Split-Path $PSScriptRoot -Parent)\submission"
$tmp = "$env:TEMP\shapevision_pdf_$([Guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force $tmp | Out-Null

function Remove-Temp {
  Get-ChildItem $tmp -File -ErrorAction SilentlyContinue | ForEach-Object { try { [IO.File]::Delete($_.FullName) } catch { } }
  try { [IO.Directory]::Delete($tmp) } catch { }
}

function Export-Office([string]$Source, [string]$Target, [scriptblock]$Block) {
  $started = Get-Date
  try { Copy-Item "$sub\$Source" "$tmp\$Source" -ErrorAction Stop } catch {
    "$Source cannot be read. Save it, close it in Office and run this again."
    Remove-Temp; exit 1
  }
  $job = Start-Job -ScriptBlock $Block -ArgumentList "$tmp\$Source", "$tmp\$Target"
  if (Wait-Job $job -Timeout 120) { Receive-Job $job } else {
    Stop-Job $job
    Get-Process WINWORD, POWERPNT -ErrorAction SilentlyContinue | Where-Object { $_.StartTime -ge $started -and -not $_.MainWindowTitle } | Stop-Process -Force
    "$Source : no answer from Office within 120 s"
  }
  Remove-Job $job -Force
  if (Test-Path "$tmp\$Target") { Copy-Item "$tmp\$Target" "$sub\$Target" -Force } else { "$Target was not created"; Remove-Temp; exit 1 }
}

if ($What -in 'all', 'report') {
  Export-Office 'ShapeVision_Report.docx' 'ShapeVision_Report.pdf' {
    param([string]$in, [string]$out)
    $w = New-Object -ComObject Word.Application; $w.DisplayAlerts = 0
    if ($w.Documents.Count -eq 0) { $w.Visible = $false }
    $d = $w.Documents.Open($in, $false, $true, $false)
    "report: $($d.ComputeStatistics(2)) pages, $($d.ComputeStatistics(0)) words"
    $d.SaveAs2($out, 17); $d.Close($false)
    $w.DisplayAlerts = -1
    if ($w.Documents.Count -eq 0) { $w.Quit() } else { $w.Visible = $true }
  }
}
if ($What -in 'all', 'slides') {
  Export-Office 'ShapeVision_Slides.pptx' 'ShapeVision_Slides.pdf' {
    param([string]$in, [string]$out)
    $p = New-Object -ComObject PowerPoint.Application
    $d = $p.Presentations.Open($in, -1, 0, 0)
    "slides: $($d.Slides.Count)"
    $d.SaveAs($out, 32); $d.Close()
    if ($p.Presentations.Count -eq 0) { $p.Quit() }
  }
}
Remove-Temp
