#requires -Version 7.0
<#
.SYNOPSIS
    LedgeredAttention 验收脚本：机械核查 "0 sorry / 0 自定义 axiom / 审计覆盖全部 theorem".

.DESCRIPTION
    步骤：
      1. 源码扫描：禁止出现 sorry；禁止行首 axiom/opaque 声明；LedgerWriteCapBound 不得被任何 theorem 引用。
      2. 同步源码到物理构建目录（默认 D:\lean-pkgs\ledgered-attention\build，因 C 盘项目目录写 .olean 会被拖慢）。
      3. lake build（要求 exit 0）。
      4. 跑 LedgeredAttention/Audit.lean，解析 #print axioms 输出。
      5. 从源码抽取全部 theorem/lemma 名，与审计输出做集合比对（缺一条或多一条都失败）。
      6. 每条 theorem 的 axiom 必须 ⊆ {propext, Classical.choice, Quot.sound}。
      7. 若 toolchain 自带 leanchecker，则运行 `lake env leanchecker` 做内核重放（可选，-SkipChecker 跳过）。

.EXAMPLE
    pwsh -File scripts/verify.ps1
#>
param(
    [string]$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [string]$BuildDir   = 'D:\lean-pkgs\ledgered-attention\build',
    [switch]$SkipChecker
)

$ErrorActionPreference = 'Stop'
$script:failures = [System.Collections.Generic.List[string]]::new()

function Report([bool]$ok, [string]$msg) {
    if ($ok) { Write-Host "  [PASS] $msg" }
    else     { Write-Host "  [FAIL] $msg"; $script:failures.Add($msg) }
}

$leanFiles = @(Get-ChildItem -Path (Join-Path $ProjectDir 'LedgeredAttention') -Filter *.lean -File)
$leanFiles += @(Get-Item (Join-Path $ProjectDir 'LedgeredAttention.lean'))

Write-Host "== 1. 源码扫描 ($($leanFiles.Count) 个 .lean 文件) =="

# 1a. sorry
$sorryHits = @($leanFiles | Select-String -Pattern 'sorry' -CaseSensitive)
Report ($sorryHits.Count -eq 0) "无 `"sorry`" 出现 (hits=$($sorryHits.Count))"
foreach ($h in $sorryHits) { Write-Host "      $($h.Filename):$($h.LineNumber): $($h.Line.Trim())" }

# 1b. axiom / opaque 声明（行首声明，不含 #print axioms）
$declHits = @($leanFiles | Select-String -Pattern '^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:axiom|opaque)\b')
Report ($declHits.Count -eq 0) "无 axiom/opaque 声明 (hits=$($declHits.Count))"
foreach ($h in $declHits) { Write-Host "      $($h.Filename):$($h.LineNumber): $($h.Line.Trim())" }

# 1c. LedgerWriteCapBound 只能出现在 Conjectures.lean
$capHits = @($leanFiles | Select-String -Pattern 'LedgerWriteCapBound')
$capBad  = @($capHits | Where-Object { $_.Filename -ne 'Conjectures.lean' })
Report ($capBad.Count -eq 0) "LedgerWriteCapBound 未被 Conjectures.lean 之外的文件引用 (hits=$($capHits.Count), bad=$($capBad.Count))"
foreach ($h in $capBad) { Write-Host "      $($h.Filename):$($h.LineNumber): $($h.Line.Trim())" }

# 1d. 抽取全部 theorem/lemma
$theoremNames = [System.Collections.Generic.HashSet[string]]::new()
foreach ($f in $leanFiles) {
    $m = [regex]::Matches((Get-Content -Raw -LiteralPath $f.FullName),
                          '(?m)^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'']*)')
    foreach ($x in $m) { [void]$theoremNames.Add("LedgeredAttention." + $x.Groups[1].Value) }
}
Write-Host "  源码中的 theorem/lemma 数: $($theoremNames.Count)"
Write-Host "  ($((($theoremNames | Sort-Object) -join ', ')))"

Write-Host "== 2. 同步源码到构建目录 =="
if (-not (Test-Path $BuildDir)) { New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null }
Copy-Item (Join-Path $ProjectDir 'LedgeredAttention') $BuildDir -Recurse -Force
Copy-Item (Join-Path $ProjectDir 'LedgeredAttention.lean') $BuildDir -Force
foreach ($f in 'lakefile.toml','lean-toolchain','lake-manifest.json') {
    Copy-Item (Join-Path $ProjectDir $f) $BuildDir -Force
}
Write-Host "  build dir: $BuildDir"

Write-Host "== 3. lake build =="
Push-Location $BuildDir
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$buildOut = & lake build 2>&1 | Out-String
$buildExit = $LASTEXITCODE
$sw.Stop()
Pop-Location
$buildTail = (($buildOut -split "`r?`n" | Where-Object { $_.Trim() -ne '' }) | Select-Object -Last 3) -join ' | '
Report ($buildExit -eq 0) "lake build exit=$buildExit time=$([math]::Round($sw.Elapsed.TotalSeconds,1))s : $buildTail"

Write-Host "== 4. #print axioms 审计输出 =="
Push-Location $BuildDir
$leanPath = (& lake env pwsh -NoProfile -Command 'Write-Output $env:LEAN_PATH' 2>$null | Out-String).Trim()
Pop-Location
$env:LEAN_PATH = $leanPath
$auditOut = (& lean (Join-Path $BuildDir 'LedgeredAttention\Audit.lean') 2>&1 | Out-String)
$auditLines = @($auditOut -split "`r?`n" | Where-Object { $_ -match "depends on axioms|does not depend on axioms" })
$audited = @{}
foreach ($line in $auditLines) {
    $mm = [regex]::Match($line, "^'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
    if ($mm.Success) {
        $ax = @($mm.Groups[2].Value -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' })
        $audited[$mm.Groups[1].Value] = $ax
    } else {
        $mm2 = [regex]::Match($line, "^'([^']+)'\s+does not depend on axioms")
        if ($mm2.Success) { $audited[$mm2.Groups[1].Value] = @() }
    }
}
Write-Host "  审计输出条目数: $($audited.Count)"
Report ($audited.Count -eq $theoremNames.Count) "审计条目数 = 源码 theorem 数 ($($audited.Count) vs $($theoremNames.Count))"

$missing = @($theoremNames | Where-Object { -not $audited.ContainsKey($_) })
$extra   = @($audited.Keys | Where-Object { -not $theoremNames.Contains($_) })
Report ($missing.Count -eq 0) "没有漏审的 theorem (missing=$($missing.Count))"; foreach ($m in $missing) { Write-Host "      missing: $m" }
Report ($extra.Count -eq 0)   "审计输出里没有多余条目 (extra=$($extra.Count))"; foreach ($m in $extra) { Write-Host "      extra: $m" }

$allowed = @('propext','Classical.choice','Quot.sound')
$badAx = @()
foreach ($k in $audited.Keys) {
    foreach ($a in $audited[$k]) { if ($allowed -notcontains $a) { $badAx += "$k -> $a" } }
}
Report ($badAx.Count -eq 0) "所有 theorem 的 axiom ⊆ {propext, Classical.choice, Quot.sound}"
foreach ($b in $badAx) { Write-Host "      $b" }

# 保存审计日志到 scripts/audit_output.txt
$logPath = Join-Path $PSScriptRoot 'audit_output.txt'
$stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
@("audit @ $stamp", "lake build exit=$buildExit", "", $auditOut.Trim()) | Set-Content -LiteralPath $logPath -Encoding UTF8
Write-Host "  审计日志已写入: $logPath"

if (-not $SkipChecker) {
    Write-Host "== 5. leanchecker 内核重放（可选） =="
    Push-Location $BuildDir
    $sw2 = [System.Diagnostics.Stopwatch]::StartNew()
    $chkOut = & lake env leanchecker 2>&1 | Out-String
    $chkExit = $LASTEXITCODE
    $sw2.Stop()
    Pop-Location
    Report ($chkExit -eq 0) "leanchecker exit=$chkExit time=$([math]::Round($sw2.Elapsed.TotalSeconds,1))s"
    if ($chkOut.Trim()) { Write-Host "      $($chkOut.Trim().Substring(0, [Math]::Min(800, $chkOut.Trim().Length)))" }
}

Write-Host ""
if ($script:failures.Count -eq 0) {
    Write-Host "== ALL CHECKS PASSED =="
    exit 0
} else {
    Write-Host "== FAILED: $($script:failures.Count) check(s) =="
    $script:failures | ForEach-Object { Write-Host "  - $_" }
    exit 1
}