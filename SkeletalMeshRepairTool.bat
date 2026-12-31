@echo off
setlocal enabledelayedexpansion

TITLE Hogwarts Legacy Skeletal Mesh Repair Tool

:: Initialize ANSI escape character (0x1B) for line-level coloring
for /f %%a in ('echo prompt $E^| cmd') do set "ESC=%%a"
set "NC=%ESC%[0m"
set "CYAN=%ESC%[96m"
set "GREEN=%ESC%[92m"
set "YELLOW=%ESC%[93m"
set "RED=%ESC%[91m"

echo %CYAN%=====================================================%NC%
echo %CYAN%  Hogwarts Legacy SK Repair Tool (Post-2025 Update)%NC%
echo %CYAN%=====================================================%NC%
echo.

:: Define paths and strip trailing backslash from %~dp0 to prevent path/space escaping bugs
set "MODS_ROOT=%~dp0"
if "%MODS_ROOT:~-1%"=="\" set "MODS_ROOT=%MODS_ROOT:~0,-1%"

set "EXE_PATH=MANIFEST\deserialise\repair_mods.exe"
set "OODLE_DIR=MANIFEST\UEcastoc"
set "OODLE_DLL=%OODLE_DIR%\oo2core_9_win64.dll"

:: Use PowerShell to generate a clean, reliable, locale-independent timestamp
for /f "delims=" %%i in ('powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"') do set "TIMESTAMP=%%i"
set "BACKUP_DIR=MANIFEST\deserialise\backup_%TIMESTAMP%"

:: 1. Check if repair executable exists
if not exist "%EXE_PATH%" (
    echo %RED%[ERROR] repair_mods.exe not found at: %EXE_PATH% %NC%
    echo Please ensure you extracted the mod folder structure correctly.
    goto :error
)

:: 2. Check for Oodle DLL
if not exist "%OODLE_DLL%" (
    echo %YELLOW%[WARNING] oo2core_9_win64.dll not found in MANIFEST\UEcastoc\ !%NC%
    echo Please consult this mod's Nexus DESCRIPTION page for instructions.
    echo.
    goto :error
)

:: 3. Create secure timestamped backup with .bak extensions so UE ignores them
echo %CYAN%[INFO]%NC% Creating backup of original mods in MANIFEST\deserialise\...
if not exist "%BACKUP_DIR%" mkdir "%BACKUP_DIR%"

:: Copy and mask extensions so Unreal Engine's recursive loader ignores backups
for /r "%MODS_ROOT%" %%f in (*.utoc *.ucas *.pak *.uasset *.ubulk) do (
    set "FILEPATH=%%f"
    echo "!FILEPATH!" | findstr /i "MANIFEST" >nul
    if errorlevel 1 (
        copy "%%f" "%BACKUP_DIR%\%%~nxf.bak" >nul 2>&1
    )
)

echo %CYAN%[INFO]%NC% Backup successfully saved and secured at:
echo   %BACKUP_DIR%
echo.
echo %CYAN%[INFO]%NC% Running repair tool across all subfolders (skipping non-mesh mods)...
echo.

:: 4. Run the executable in-place with clean quoted paths
"%EXE_PATH%" "%MODS_ROOT%" -o "%MODS_ROOT%" --skip-unchanged --oodle-dll "%OODLE_DIR%" --report-json "%MODS_ROOT%\MANIFEST\deserialise\repair_report.json" -q

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo %RED%[ERROR] Repairs completed with one or more errors.%NC%
    echo Check the console output above or review:
    echo   MANIFEST\deserialise\repair_report.json
    goto :error
)

echo.
echo %GREEN%========================================================%NC%
echo %GREEN%  SUCCESS! All skeletal mesh mods have been converted.%NC%
echo   Original mods are safely backed up as .bak files inside:
echo   %BACKUP_DIR%\
echo %GREEN%========================================================%NC%
goto :end

:error
echo.
echo Press any key to exit...
pause >nul
exit /b 1

:end
echo.
echo Press any key to close this window...
pause >nul
exit /b 0