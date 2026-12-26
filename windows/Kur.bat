@echo off
rem stemlab kurulumu. Cift tiklayarak calistirin.
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
if errorlevel 1 (
  echo.
  echo Kurulum tamamlanamadi. Yukaridaki hata iletisine bakin.
) 
echo.
pause
