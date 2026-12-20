@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Keep the classic shortcut on the same console path as the model picker.
if /I "%~1"=="stop" goto stop
if /I "%~1"=="restart" goto restart
call "%~dp0WIZZA.cmd" muse %*
exit /b %ERRORLEVEL%

:restart
call "%~dp0WIZZA.cmd" muse
exit /b %ERRORLEVEL%

:stop
call "%~dp0WIZZA.cmd" stop
exit /b %ERRORLEVEL%
