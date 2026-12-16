param([int]$Port = 8013, [switch]$EnableDeepSeek, [switch]$Offline, [switch]$CheckOnly, [switch]$Previous, [switch]$V8)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'start_main.ps1') -Port $Port -EnableDeepSeek:$EnableDeepSeek -Offline:$Offline -CheckOnly:$CheckOnly -Previous:$Previous -V8:$V8
