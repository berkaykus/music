@echo off
rem stemlab'i baslatir. Once Kur.bat calistirilmis olmalidir.
setlocal
set "APP=%~dp0..\.venv\Scripts\stemlab-app.exe"
if not exist "%APP%" (
  echo stemlab kurulu degil. Once Kur.bat dosyasini calistirin.
  pause
  exit /b 1
)
start "" "%APP%" %*
