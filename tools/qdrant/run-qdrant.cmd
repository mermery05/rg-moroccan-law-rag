@echo off
setlocal
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
set "QDRANT__STORAGE__STORAGE_PATH=%ROOT%\data\qdrant_storage"
"%ROOT%\tools\qdrant\qdrant.exe"
