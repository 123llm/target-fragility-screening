# Build the Chinese ESWA version (paper_eswa/zh/main_zh.tex) with MiKTeX XeLaTeX on Windows and copy the PDF to
# paper_eswa/main_<zh>.pdf (main_ + Chinese for "Chinese version"). The tree is copied to a local folder first (MiKTeX does not compile on \\wsl$ paths).
# Before: make_eswa.py (numbers, tables), make_zh_tables.py, make_zh_figs_svg.py + svg2pdf.ps1, make_zh_figs_data.py.
#   powershell -ExecutionPolicy Bypass -File scripts\rev\build_zh.ps1
$ErrorActionPreference = "Stop"
$src = "\\wsl.localhost\Ubuntu\home\llm123\paper\LVLM\TPAMI_AF_Transferability\paper_eswa"
$b = Join-Path $env:TEMP "eswa_zh_build"
if (Test-Path $b) { Remove-Item -Recurse -Force $b }
New-Item -ItemType Directory $b | Out-Null
robocopy $src $b /E /XD submission /NFL /NDL /NJH /NJS | Out-Null
Push-Location "$b\zh"
try {
  xelatex -interaction=nonstopmode -halt-on-error main_zh.tex | Out-Null
  bibtex main_zh | Out-Null
  xelatex -interaction=nonstopmode -halt-on-error main_zh.tex | Out-Null
  xelatex -interaction=nonstopmode -halt-on-error main_zh.tex | Out-Null
  $bad = Select-String -Path main_zh.log -Pattern "^!|undefined|Overfull|Missing character"
  if ($bad) { $bad | ForEach-Object { $_.Line } }
  $name = "main_" + [char]0x4e2d + [char]0x6587 + [char]0x7248 + ".pdf"
  Copy-Item main_zh.pdf (Join-Path $src $name) -Force
  (Select-String -Path main_zh.log -Pattern "Output written").Line
} finally { Pop-Location }
