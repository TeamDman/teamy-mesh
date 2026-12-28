#Requires -Version 7.4
# Read-only process evidence for the isolated CPU probes. No focus changes,
# screenshots, process arguments, window titles or process names are recorded.
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
if (Get-ItemPropertyValue -LiteralPath 'HKCU:\Software\Valve\Steam' -Name RunningAppID -ErrorAction SilentlyContinue) {
    throw 'A Steam app is running. Deferring the CPU probe.'
}
$pattern='\\steamapps\\common\\|\\XboxGames\\|\\GOG Games\\|\\Riot Games\\|\\\.minecraft\\|\\Epic Games\\(?!Launcher\\)|-Win64-Shipping\.exe$'
$game=Get-Process | Where-Object {
    $_.MainWindowHandle -ne 0 -and $_.Path -match $pattern -and
    $_.ProcessName -notin 'steam','steamwebhelper','EpicGamesLauncher','GOGGalaxy','GalaxyClient','teamy-transcriber'
} | Select-Object -First 1
if ($game) {throw 'A game window is active. Deferring the CPU probe.'}
