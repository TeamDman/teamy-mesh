#Requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Fixture,
    [Parameter(Mandatory)][string]$Cascade,
    [Parameter(Mandatory)][string]$Surface,
    [Parameter(Mandatory)][string]$Texture,
    [Parameter(Mandatory)][string]$Packet,
    [ValidateSet('fixture','cascade','detail')][string]$Group='fixture',
    [ValidateRange(0,1e20)][double]$MaxVertexError=0.00002,
    [ValidateRange(0,1e20)][double]$MaxMaterialError=0.003
)
$ErrorActionPreference='Stop'
if ($Group -ne 'cascade') {
    $shape=Get-Content -LiteralPath (Join-Path $Surface 'decode.json') -Raw | ConvertFrom-Json -Depth 30
    $paint=Get-Content -LiteralPath (Join-Path $Texture 'decode.json') -Raw | ConvertFrom-Json -Depth 30
}
if ($Group -ne 'detail') {
    $upsample=Get-Content -LiteralPath (Join-Path $Cascade 'decode.json') -Raw | ConvertFrom-Json -Depth 30
}
$reader = [IO.BinaryReader]::new([IO.File]::OpenRead((Resolve-Path -LiteralPath $Packet).Path))
$guide = $null
function Get-ProbeDigest([byte[]]$Data) {
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($Data))
}
try {
    $len=$reader.ReadUInt32()
    if ($len -lt 2 -or $len -gt 65536) {throw 'Unexpected reference metadata'}
    $header=[Text.Encoding]::UTF8.GetString($reader.ReadBytes($len))|ConvertFrom-Json -AsHashtable -Depth 8
    if ($header.device -ne 'cpu') {throw 'Expected CPU reference'}
    if ($Group -ne 'fixture' -and $header.group -ne $Group) {throw 'Unexpected reference group'}
    if ($Group -eq 'fixture') {
        $inputs=@{'mask-32.u8'='mask-32.u8';'mask-64.u8'='mask-64.u8';'shape.f32'='shape.f32';'texture.f32'='texture.f32'}
    } elseif ($Group -eq 'cascade') {
        $inputs=@{'mask-32.u8'='occupancy-32.u8';'coarse.f32'='flow-Shape512/step-04.f32'}
    } else {
        $inputs=@{'mask-64.u8'='decode-Cascade/occupancy-64.u8';'shape.f32'='flow-Shape1024/step-04.f32';'texture.f32'='flow-Texture/step-12.f32'}
    }
    foreach ($key in $inputs.Keys) {
        $path=Join-Path $Fixture $inputs[$key]
        if ($header.inputs[$key].sha256 -ne (Get-FileHash -LiteralPath $path).Hash) {throw "Input mismatch for $key"}
    }
    $files=@()
    if ($Group -ne 'detail') {
        $coarse=if($Group -eq 'fixture') {'shape.f32'} else {'coarse.f32'}
        if ($header.weights.shape -ne $upsample.weights.verified_sha256 -or
            $upsample.occupancy_sha256 -ne $header.inputs['mask-32.u8'].sha256 -or
            $upsample.latent_sha256 -ne $header.inputs[$coarse].sha256) {throw 'Cascade input or weight mismatch'}
        $files+='occupancy-64.u8'
    }
    if ($Group -ne 'cascade') {
        if ($header.weights.shape -ne $shape.weights.verified_sha256 -or $header.weights.texture -ne $paint.weights.verified_sha256 -or
            $shape.guide_sha256 -ne $paint.guide_sha256 -or $shape.occupancy_sha256 -ne $header.inputs['mask-64.u8'].sha256 -or
            $paint.occupancy_sha256 -ne $shape.occupancy_sha256 -or $shape.latent_sha256 -ne $header.inputs['shape.f32'].sha256 -or
            $paint.latent_sha256 -ne $header.inputs['texture.f32'].sha256) {throw 'Decoder inputs, guides or weights differ'}
        $guidePath=Join-Path (Resolve-Path -LiteralPath $Surface).Path 'subdivisions.bin'
        if ((Get-FileHash -LiteralPath $guidePath).Hash -ne $shape.guide_sha256) {throw 'Damaged subdivision guide'}
        $guide=[IO.BinaryReader]::new([IO.File]::OpenRead($guidePath))
        if ([Text.Encoding]::ASCII.GetString($guide.ReadBytes(8)) -ne 'MSHDIV01' -or [Text.Encoding]::ASCII.GetString($guide.ReadBytes(64)) -ne $shape.occupancy_sha256) {throw 'Invalid subdivisions'}
        $files+=@('vertices.f32','triangles.u32','flags-0.u8','flags-1.u8','flags-2.u8','flags-3.u8','materials.f32')
    }
    $issues=@()
    if (($header.files.Keys -join '|') -ne ($files -join '|')) {throw 'Unexpected packet layout'}
    foreach ($key in $files) {
        $data = $header.files[$key]
        $limitBytes=if ($Group -eq 'detail') {128MB} else {16MB}
        if ($data.size -lt 1 -or $data.size -gt $limitBytes) {throw 'Unexpected packet size'}
        $expected = $reader.ReadBytes($data.size)
        if ($expected.Length -ne $data.size -or (Get-ProbeDigest $expected) -ne $data.sha256) {throw "Corrupt packet at $key"}
        if ($key -like 'flags-*') {
            $length=$guide.ReadUInt32()
            if ($length -lt 1 -or $length -gt 16MB) {throw 'Invalid guide length'}
            $actual=$guide.ReadBytes($length)
        } else {
            $dir=if ($key -eq 'materials.f32') {$Texture} elseif ($key -eq 'occupancy-64.u8') {$Cascade} else {$Surface}
            $nativeFile=Get-Item -LiteralPath (Join-Path (Resolve-Path -LiteralPath $dir).Path $key)
            if ($nativeFile.Length -gt $limitBytes -or $nativeFile.LinkType) {throw 'Unexpected native packet size or link'}
            $actual=[IO.File]::ReadAllBytes($nativeFile.FullName)
        }
        $match=(Get-ProbeDigest $actual) -eq $data.sha256
        $mismatchCount=$null
        if (!$match -and $expected.Length -eq $actual.Length -and $key -like '*.u8') {
            $mismatchCount=0
            for ($i=0;$i -lt $actual.Length;$i++) {if ($actual[$i] -ne $expected[$i]) {$mismatchCount++}}
        }
        $rmse=$null
        $peak=$null
        if ($expected.Length -eq $actual.Length -and $key -like '*.f32') {
            $sum=0.0
            $peak=0.0
            for ($i=0;$i -lt $actual.Length;$i+=4) {
                $delta=[double][BitConverter]::ToSingle($actual,$i)-[double][BitConverter]::ToSingle($expected,$i)
                if (![double]::IsFinite($delta)) {throw 'Nonfinite decoder output'}
                $sum+=$delta*$delta
                $peak=[Math]::Max($peak,[Math]::Abs($delta))
            }
            $rmse=[Math]::Sqrt(4.0*$sum/$actual.Length)
            $limit=if ($key -eq 'materials.f32') {$MaxMaterialError} else {$MaxVertexError}
            if ($peak -gt $limit) { $issues+=$key }
        } elseif (!$match) { $issues+=$key }
        [pscustomobject]@{Name=$key;ReferenceBytes=$expected.Length;NativeBytes=$actual.Length;Exact=$match;RMSE=$rmse;Peak=$peak;MismatchedBytes=$mismatchCount}
    }
    if ($reader.BaseStream.Position -ne $reader.BaseStream.Length -or ($guide -and $guide.BaseStream.Position+32 -ne $guide.BaseStream.Length)) {throw 'Unexpected trailing data'}
    if ($issues.Count) {throw "Sparse mismatch in $($issues -join ', ')"}
} finally {
    $reader.Dispose()
    if ($guide) { $guide.Dispose() }
}
