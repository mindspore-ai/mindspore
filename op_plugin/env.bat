@echo off
rem Set MS_OP_PLUGIN_PATH to the built plugin DLL.
set "MS_OP_PLUGIN_PATH=%CD%\build\ms_op_plugin\lib\ms_op_plugin.dll"
rem Prepend build directory to PYTHONPATH for Python imports.
set "PYTHONPATH=%CD%\build\;%PYTHONPATH%"
echo Set MS_OP_PLUGIN_PATH to %MS_OP_PLUGIN_PATH%
echo Updated PYTHONPATH with %CD%\build\