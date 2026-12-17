@echo off
chcp 65001 >nul
title Gerar instalador a partir desta pasta
echo Gerando instalador com o codigo que esta nesta pasta agora...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ferramentas_instalador\gerar_instalador.ps1"
echo.
pause
