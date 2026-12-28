#Requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Reference,
    [Parameter(Mandatory)][string]$Native
)
$ErrorActionPreference = 'Stop'
$refData = Get-Content -LiteralPath $Reference -Raw | ConvertFrom-Json -AsHashtable -Depth 10
$actual = Get-Content -LiteralPath $Native -Raw | ConvertFrom-Json -AsHashtable -Depth 10
foreach ($key in $refData.probe.Keys) {
    $a = $actual[$key]
    $b = $refData.probe[$key]['values']
    if ($a.Count -ne $b.Count -or !$a.Count) { throw "Missing or invalid $key activations" }
    $peak = 0.0
    $sq = 0.0
    $count = 0
    for ($i=0; $i -lt $a.Count; $i++) {
        $delta = [double][single]$a[$i] - [double][single]$b[$i]
        if ($delta -ne 0) { $count++ }
        $peak = [Math]::Max([Math]::Abs($delta), $peak)
        $sq += $delta * $delta
    }
    [pscustomobject]@{
        Activation=$key
        Sampled=$a.Count
        Different=$count
        RMSE=[Math]::Sqrt($sq / $a.Count).ToString('G5')
        Peak=$peak.ToString('G5')
    }
}
