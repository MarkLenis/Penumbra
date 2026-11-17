@echo off
rem One-click start of Umbra's app on Windows: umbra serve and the site's dev server, each in its own minimized
rem window, then the page in the browser. Close the two windows to stop them.
rem Usage: umbra-app.cmd [runs folder]   (else %UMBRA_RUNS%, else ..\..\umbra-runs next to the checkout)
setlocal
set "SITE=%~dp0"
set "URL=http://localhost:5173/umbra-app.html"

set "RUNS=%~1"
if not defined RUNS set "RUNS=%UMBRA_RUNS%"
if not defined RUNS set "RUNS=%SITE%..\..\umbra-runs"
for %%I in ("%RUNS%") do set "RUNS=%%~fI"
if not exist "%RUNS%\" (
  echo No runs folder at %RUNS%
  echo Give one: umbra-app.cmd C:\path\to\runs   or set UMBRA_RUNS
  pause
  exit /b 1
)

set "UMBRA="
for /f "delims=" %%U in ('where umbra 2^>nul') do if not defined UMBRA set "UMBRA=%%U"
if not defined UMBRA set "UMBRA=%SITE%..\umbra\.venv\Scripts\umbra.exe"
if not exist "%UMBRA%" (
  echo umbra not found: install it in umbra\ with  pip install -e ".[test]"
  pause
  exit /b 1
)

curl -s -f -o nul http://127.0.0.1:8765/api/health
if errorlevel 1 (
  echo Starting umbra serve on %RUNS%
  start "umbra serve" /min "%UMBRA%" serve --runs "%RUNS%"
) else (
  echo umbra serve already answers on 127.0.0.1:8765
)

curl -s -f -o nul %URL%
if errorlevel 1 (
  if not exist "%SITE%node_modules\" (
    echo Installing the site's packages, once
    pushd "%SITE%"
    call npm install
    popd
  )
  echo Starting the site on port 5173
  start "umbra site" /min /d "%SITE%." cmd /k npm run dev -- --port 5173 --strictPort
) else (
  echo The site already answers on port 5173
)

rem ping instead of timeout: timeout fails when the script runs without a console input
set /a N=0
:wait
curl -s -f -o nul %URL% && goto open
set /a N+=1
if %N% geq 30 (
  echo The site did not answer in 30 s: see the "umbra site" window.
  pause
  exit /b 1
)
ping -n 2 127.0.0.1 >nul
goto wait

:open
start "" %URL%
endlocal
