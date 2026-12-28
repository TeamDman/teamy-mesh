#requires -Version 7.4
# Compare native inspection against the archived synthetic test suite, never new GPU work.
[CmdletBinding()]
param(
    [string]$Root = (Join-Path $PSScriptRoot '../../teamy-docs/.scratch/trellis'),
    [string]$Exe
)
$ErrorActionPreference='Stop'
if (!$Exe) { $Exe = & (Join-Path $PSScriptRoot 'Get-MeshDebugBinary.ps1') -Name teamy-mesh }
$timer=[Diagnostics.Stopwatch]::StartNew()
$audit=Get-Content -LiteralPath (Join-Path $Root 'audit-01/geometry-audit.json') -Raw | ConvertFrom-Json
$paths=@{}
foreach($file in Get-ChildItem -LiteralPath $Root -Filter '*.glb' -Recurse -File | Where-Object { $_.Directory.Name -match '^run-\d+$' }){
    $paths[(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash]=$file
}
& (Join-Path $PSScriptRoot 'Assert-MeshTestSpace.ps1')
$failures=[Collections.Generic.List[string]]::new()
$clear=0
$maxError=0.0
foreach($expected in $audit){
    $glb=$paths[$expected.sha256]
    $name="$($expected.profile) pass $($expected.pass)"
    if(!$glb){throw "Missing GLB $name with digest $($expected.sha256)"}
    $result=& $Exe --output-format json inspect --glb $glb.FullName
    if($LASTEXITCODE){throw "$name inspection failed ($LASTEXITCODE)"}
    $actual=$result | ConvertFrom-Json
    if($actual.review.Count -eq 0){$clear++}
    foreach($key in $expected.PSObject.Properties.Name){
        if($key -in 'profile','pass','sha256','unused_vertices','largest_components'){continue}
        $a=ConvertTo-Json -InputObject $actual.$key -Compress -Depth 10
        $b=ConvertTo-Json -InputObject $expected.$key -Compress -Depth 10
        if(($a -replace '\.0(?=,|\]|$)','') -cne ($b -replace '\.0(?=,|\]|$)','')){$failures.Add("$name $key got $a, expected $b")}
    }
    if($expected.largest_components.Count -ne $actual.largest_components.Count){$failures.Add("$name component count mismatch")}
    for($i=0;$i -lt $expected.largest_components.Count;$i++){
        $part=$actual.largest_components[$i]
        $reference=$expected.largest_components[$i]
        $errorVolume=[Math]::Abs($part.signed_volume-$reference.signed_volume)
        $maxError=[Math]::Max($maxError,$errorVolume)
        if($part.triangles -ne $reference.triangles -or $errorVolume -gt 1e-6){$failures.Add("$name component $i signed volume or size mismatch")}
    }
}
if($timer.Elapsed.TotalSeconds -gt 60){Write-Warning "Inspection took $($timer.Elapsed) against a one-minute budget"}
[pscustomobject]@{Assets=$audit.Count;Clean=$clear;Review=$audit.Count-$clear;Differences=$failures.Count;MaxVolumeError=$maxError;Seconds=$timer.Elapsed.TotalSeconds} | ConvertTo-Json
if($failures.Count){$failures | Select-Object -First 10;throw "$($failures.Count) differences"}
