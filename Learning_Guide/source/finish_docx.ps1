# Let Word update the contents, the lists and all fields of the guide, save it and export the PDF with bookmarks.
#   powershell -ExecutionPolicy Bypass -File finish_docx.ps1 <in.docx> <out.docx> <out.pdf>
# Works on local copies (Word can hang on files in a synchronised folder), in a background job with a time limit,
# and never ends a Word program that shows a document of the user.
param([string]$In, [string]$OutDocx, [string]$OutPdf, [int]$Limit = 900)
$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("guide_" + [Guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Force $tmp)
Copy-Item $In "$tmp\guide.docx"
$started = Get-Date
$job = Start-Job -ScriptBlock {
  param([string]$docx, [string]$out, [string]$pdf)
  $w = New-Object -ComObject Word.Application
  $w.DisplayAlerts = 0
  if ($w.Documents.Count -eq 0) { $w.Visible = $false }
  $d = $w.Documents.Open($docx, $false, $false, $false)
  $w.Options.UpdateFieldsAtPrint = $false
  $d.TrackRevisions = $false
  [void]$d.Fields.Update()
  $d.Repaginate()
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  foreach ($t in $d.TablesOfFigures) { $t.Update() }
  $d.Repaginate()
  foreach ($t in $d.TablesOfContents) { $t.UpdatePageNumbers() }
  foreach ($t in $d.TablesOfFigures) { $t.UpdatePageNumbers() }
  "pages $($d.ComputeStatistics(2)), words $($d.ComputeStatistics(0)), contents $($d.TablesOfContents.Count), lists $($d.TablesOfFigures.Count)"
  $d.SaveAs2($out, 16)
  # 17 = PDF, optimise for print, all pages, document content, properties, no rights, heading bookmarks, structure tags, bitmap fonts allowed
  $d.ExportAsFixedFormat($pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
  $d.Close($false)
  $w.DisplayAlerts = -1
  if ($w.Documents.Count -eq 0) { $w.Quit() } else { $w.Visible = $true }
} -ArgumentList "$tmp\guide.docx", "$tmp\out.docx", "$tmp\out.pdf"
if (Wait-Job $job -Timeout $Limit) { Receive-Job $job } else {
  Stop-Job $job
  Get-Process WINWORD -ErrorAction SilentlyContinue | Where-Object { $_.StartTime -ge $started -and -not $_.MainWindowTitle } | Stop-Process -Force
  "no answer from Word within $Limit s"
}
Remove-Job $job -Force
if (Test-Path "$tmp\out.docx") { Copy-Item "$tmp\out.docx" $OutDocx -Force }
if (Test-Path "$tmp\out.pdf") { Copy-Item "$tmp\out.pdf" $OutPdf -Force } else { 'the PDF was not created' }
Get-ChildItem $tmp -File -ErrorAction SilentlyContinue | ForEach-Object { try { [IO.File]::Delete($_.FullName) } catch { } }
try { [IO.Directory]::Delete($tmp) } catch { }
