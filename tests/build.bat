@echo off
setlocal
call "E:\VisualStudio\chanping\VC\Auxiliary\Build\vcvars64.bat" > nul 2>&1
set PATH=E:\VisualStudio\chanping\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%

cd /d "E:\obs-heji\obs-backgroundremoval\tests"
if not exist build mkdir build
cd build

cmake -G "Ninja" .. || goto :err
cmake --build . || goto :err

echo === BUILD OK ===
copy "E:\obs-heji\obs-backgroundremoval\ncnn-20260526-windows-vs2022-shared\x64\bin\ncnn.dll" "E:\obs-heji\obs-backgroundremoval\tests\build\" >nul
echo Running...
ncnn_test_yolov5.exe
goto :end
:err
echo BUILD FAILED
exit /b 1
:end
endlocal
