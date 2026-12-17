@echo off
py -3.11 "%~dp0vision_install.py" %*
if errorlevel 1 pause
