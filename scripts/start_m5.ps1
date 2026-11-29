param([int]$Port = 8013, [switch]$EnableDeepSeek, [switch]$Offline, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'start_main.ps1') -Port $Port -EnableDeepSeek:$EnableDeepSeek -Offline:$Offline -CheckOnly:$CheckOnly
