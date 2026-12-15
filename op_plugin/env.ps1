## Set MS_OP_PLUGIN_PATH to the built plugin DLL.
$env:MS_OP_PLUGIN_PATH = Join-Path (Get-Location) "build\ms_op_plugin\lib\ms_op_plugin.dll"

## Prepend build directory to PYTHONPATH for Python imports.
$buildPath = Join-Path (Get-Location) "build"
$separator = [IO.Path]::PathSeparator
if ([string]::IsNullOrEmpty($env:PYTHONPATH)) {
    $env:PYTHONPATH = $buildPath
} else {
    $env:PYTHONPATH = "$buildPath$separator$env:PYTHONPATH"
}

Write-Host "Set MS_OP_PLUGIN_PATH to $env:MS_OP_PLUGIN_PATH"
Write-Host "Updated PYTHONPATH with $buildPath"
