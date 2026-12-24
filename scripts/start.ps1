param([int]$Port = 8013, [switch]$EnableDeepSeek, [switch]$Offline, [switch]$CheckOnly, [switch]$Previous, [switch]$V8, [switch]$V9, [switch]$V10, [switch]$V11, [switch]$Mobile, [switch]$V12, [switch]$V14, [switch]$V15, [switch]$V16)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'start_main.ps1') -Port $Port -EnableDeepSeek:$EnableDeepSeek -Offline:$Offline -CheckOnly:$CheckOnly -Previous:$Previous -V8:$V8 -V9:$V9 -V10:$V10 -V11:$V11 -Mobile:$Mobile -V12:$V12 -V14:$V14 -V15:$V15 -V16:$V16
