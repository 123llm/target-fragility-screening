# Build the Chinese reading copy of the JRS manuscript (paper_jrs/zh/main_zh.tex) with MiKTeX XeLaTeX on Windows and copy
# the PDF to paper_jrs/main_<zh>.pdf. The tree is copied to a local folder first (MiKTeX does not compile on \\wsl$ paths).
# Before: make_jrs.py (en, zh), make_jrs_zh_tables.py; the English main.aux must exist (cross-references to the supplement).
#   powershell -ExecutionPolicy Bypass -File scripts\rev\build_jrs_zh.ps1
$ErrorActionPreference = "Stop"
$src = "\\wsl.localhost\Ubuntu\home\llm123\paper\LVLM\TPAMI_AF_Transferability\paper_jrs"
$b = Join-Path $env:TEMP "jrs_zh_build"
if (Test-Path $b) { Remove-Item -Recurse -Force $b }
New-Item -ItemType Directory $b | Out-Null
robocopy $src $b /E /XD submission /NFL /NDL /NJH /NJS | Out-Null
Push-Location "$b\zh"
try {
  xelatex -interaction=nonstopmode main_zh.tex | Out-Null
  bibtex main_zh | Out-Null
  xelatex -interaction=nonstopmode main_zh.tex | Out-Null
  xelatex -interaction=nonstopmode main_zh.tex | Out-Null
  $bad = Select-String -Path main_zh.log -Pattern "^!|undefined|Missing character"
  if ($bad) { $bad | ForEach-Object { $_.Line } }
  $name = "main_" + [char]0x4e2d + [char]0x6587 + [char]0x7248 + ".pdf"
  Copy-Item main_zh.pdf (Join-Path $src $name) -Force
  (Select-String -Path main_zh.log -Pattern "Output written").Line
} finally { Pop-Location }
