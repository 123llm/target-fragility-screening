# Convert a hand-written SVG to a vector PDF with Edge headless (an HTML wrapper whose @page equals the SVG size).
#   powershell -File svg2pdf.ps1 -Svg <path.svg> -Pdf <path.pdf>
param([Parameter(Mandatory=$true)][string]$Svg, [Parameter(Mandatory=$true)][string]$Pdf)
$ErrorActionPreference = "Stop"
$text = Get-Content -Raw -Encoding UTF8 $Svg
if ($text -notmatch '<svg[^>]*width="(\d+)"[^>]*height="(\d+)"') { throw "no width/height on the svg element" }
$w = [int]$Matches[1]; $h = [int]$Matches[2]
$html = "<!DOCTYPE html><html><head><meta charset='utf-8'><style>@page{size:${w}px ${h}px;margin:0}" +
        "html,body{margin:0;padding:0}svg{display:block}</style></head><body>$text</body></html>"
$tmp = Join-Path $env:TEMP ("svg2pdf_" + [guid]::NewGuid().ToString() + ".html")
[IO.File]::WriteAllText($tmp, $html, (New-Object Text.UTF8Encoding $false))
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$out = [IO.Path]::GetFullPath($Pdf)
& $edge --headless=new --disable-gpu --no-pdf-header-footer "--print-to-pdf=$out" ("file:///" + $tmp.Replace('\','/')) | Out-Null
Start-Sleep -Seconds 2
Remove-Item $tmp
if (-not (Test-Path $out)) { throw "Edge produced no PDF" }
"wrote $out ($w x $h px)"
