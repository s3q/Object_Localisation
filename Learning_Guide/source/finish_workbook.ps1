# Let Excel calculate every formula of the experiment workbook and save it, so that the values are stored in the file.
#   powershell -ExecutionPolicy Bypass -File finish_workbook.ps1 <in.xlsx> <out.xlsx>
# Works on a local copy in a background job with a time limit; uses its own Excel instance and leaves others alone.
param([string]$In, [string]$Out, [int]$Limit = 300)
$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("book_" + [Guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Force $tmp)
Copy-Item $In "$tmp\book.xlsx"
$started = Get-Date
$job = Start-Job -ScriptBlock {
  param([string]$book)
  $x = New-Object -ComObject Excel.Application
  $x.DisplayAlerts = $false
  $x.Visible = $false
  $w = $x.Workbooks.Open($book)
  $x.CalculateFull()
  $errors = 0
  foreach ($s in $w.Worksheets) {
    $u = $s.UsedRange
    try { $e = $u.SpecialCells(-4123, 16); $errors += $e.Count } catch { }   # formulas whose value is an error
  }
  "formula errors: $errors"
  $w.Sheets.Item(1).Activate()
  $w.Save()
  $w.Close($false)
  $x.Quit()
  [void][Runtime.InteropServices.Marshal]::ReleaseComObject($x)
} -ArgumentList "$tmp\book.xlsx"
if (Wait-Job $job -Timeout $Limit) { Receive-Job $job } else {
  Stop-Job $job
  Get-Process EXCEL -ErrorAction SilentlyContinue | Where-Object { $_.StartTime -ge $started -and -not $_.MainWindowTitle } | Stop-Process -Force
  "no answer from Excel within $Limit s"
}
Remove-Job $job -Force
Copy-Item "$tmp\book.xlsx" $Out -Force
Get-ChildItem $tmp -File -ErrorAction SilentlyContinue | ForEach-Object { try { [IO.File]::Delete($_.FullName) } catch { } }
try { [IO.Directory]::Delete($tmp) } catch { }
