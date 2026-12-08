param([string]$ModelsDir = "models")
$root = (Resolve-Path $ModelsDir).Path
$bad = 0
Get-Content "$root\MANIFEST.txt" | ForEach-Object {
  $h,$sz,$rel = $_ -split '\s{2,}',3
  $f = Join-Path $root $rel
  if (-not (Test-Path $f)) { "MISSING  $rel"; $bad++ }
  elseif ((Get-FileHash $f -Algorithm SHA256).Hash.Substring(0,16) -ne $h) { "MISMATCH $rel"; $bad++ }
}
"Problems: $bad"
exit $bad
