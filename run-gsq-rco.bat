@echo off
rem run-gsq-rco.bat - run the GSQ-RCO Qwen4-35B-A3B GGUF releases on CPU (TokenWing qwen4 branch).
rem
rem Windows twin of run-gsq-rco.sh: same flags, same behavior.
rem   run-gsq-rco.bat --model C:\models\Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS -p "Hello"
rem   run-gsq-rco.bat --model ... --ngram C:\models\ngram\Qwen4-35B-A3B-ngram-Q8_0.gguf_file --decensor
rem   run-gsq-rco.bat --model ... --server --port 8080
rem
rem First run builds llama-cli / llama-server with CMake (CPU-only). Requires cmake on PATH and
rem a Visual Studio installation (or run from a "x64 Native Tools Command Prompt").

setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "REPO_DIR=%SCRIPT_DIR%"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
if not defined BUILD_DIR set "BUILD_DIR=%REPO_DIR%\build"
set "BIN_DIR=%BUILD_DIR%\bin"

set "MODEL="
set "NGRAM="
set SERVER=0
set PORT=8080
set "HOST=127.0.0.1"
set CTX=4096
set "THREADS="
set DECENSOR_OFF=1
set "DECENSOR_SPEC="
set "DECENSOR_STRENGTH="
set "DECENSOR_DIR="
set "MOE_STREAM="
set "PROMPT="
set CHAT=1
set NGL=0
set "CMD_ARGS="

:parse
if "%~1"=="" goto parsed
if /I "%~1"=="--model"            ( set "MODEL=%~2" & shift & shift & goto parse )
if /I "%~1"=="--ngram"            ( set "NGRAM=%~2" & shift & shift & goto parse )
if /I "%~1"=="--server"           ( set SERVER=1 & shift & goto parse )
if /I "%~1"=="--host"             ( set "HOST=%~2" & shift & shift & goto parse )
if /I "%~1"=="--port"             ( set "PORT=%~2" & shift & shift & goto parse )
if /I "%~1"=="--ctx"              ( set "CTX=%~2" & shift & shift & goto parse )
if /I "%~1"=="--threads"          ( set "THREADS=%~2" & shift & shift & goto parse )
if /I "%~1"=="-t"                 ( set "THREADS=%~2" & shift & shift & goto parse )
if /I "%~1"=="--ngl"              ( set "NGL=%~2" & shift & shift & goto parse )
if /I "%~1"=="--prompt"           ( set "PROMPT=%~2" & set CHAT=0 & shift & shift & goto parse )
if /I "%~1"=="-p"                 ( set "PROMPT=%~2" & set CHAT=0 & shift & shift & goto parse )
if /I "%~1"=="--decensor" (
    set DECENSOR_OFF=0
    shift
    rem bare --decensor = auto; consume a spec only if the next arg does not start with a dash
    if not "%~2"=="" (
        echo %~2| findstr /B /C:"-" >nul
        if errorlevel 1 ( set "DECENSOR_SPEC=%~2" & shift )
    )
    goto parse
)
if /I "%~1"=="--decensor-strength" ( set "DECENSOR_STRENGTH=%~2" & shift & shift & goto parse )
if /I "%~1"=="--decensor-dir"      ( set "DECENSOR_DIR=%~2" & shift & shift & goto parse )
if /I "%~1"=="--moe-stream"        ( set "MOE_STREAM=%~2" & shift & shift & goto parse )
if /I "%~1"=="--no-chat"           ( set CHAT=0 & shift & goto parse )
if /I "%~1"=="--help"              ( findstr /B /C:"rem " "%~f0" & exit /b 0 )
set "CMD_ARGS=!CMD_ARGS! %1"
shift
goto parse
:parsed

if "%MODEL%"=="" (
    echo error: --model is required ^(a shard-1 GGUF or the model directory^)
    exit /b 1
)

rem --- locate the weights shard ---------------------------------------------
set "MODEL_PATH=%MODEL%"
if exist "%MODEL_PATH%\*" (
    set "MODEL_PATH="
    for %%f in ("%MODEL%\*-00001-of-00002.gguf") do if not defined MODEL_PATH set "MODEL_PATH=%%f"
    if not defined MODEL_PATH (
        for %%f in ("%MODEL%\*.gguf") do (
            echo %%f | findstr /I /C:"mmproj" /C:"-00002-of-" >nul || if not defined MODEL_PATH set "MODEL_PATH=%%f"
        )
    )
    if not defined MODEL_PATH (
        echo error: no GGUF weights shard found under "%MODEL%"
        exit /b 1
    )
)

rem --- locate the n-gram table ------------------------------------------------
set "NGRAM_PATH=%NGRAM%"
if "%NGRAM_PATH%"=="" (
    for %%f in ("%MODEL%\ngram\*.gguf_file") do if not defined NGRAM_PATH set "NGRAM_PATH=%%f"
)

rem --- build if needed --------------------------------------------------------
set "BIN=%BIN_DIR%\llama-cli.exe"
if "%SERVER%"=="1" set "BIN=%BIN_DIR%\llama-server.exe"
if exist "%BIN%" goto :built
echo == building %BIN% ^(first run; CPU-only^) ==
cmake -S "%REPO_DIR%" -B "%BUILD_DIR%" -DCMAKE_BUILD_TYPE=Release ^
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF ^
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON || exit /b 1
cmake --build "%BUILD_DIR%" --config Release --target llama-cli llama-server || exit /b 1
:built

rem --- assemble the command ----------------------------------------------------
if "%SERVER%"=="1" (
    set "CMD_ARGS=--host %HOST% --port %PORT% -m "%MODEL_PATH%" -c %CTX% -ngl %NGL% !CMD_ARGS!"
    goto :decensor
)
if not "%PROMPT%"=="" (
    set "CMD_ARGS=-p "%PROMPT%" -no-cnv -m "%MODEL_PATH%" -c %CTX% -ngl %NGL% !CMD_ARGS!"
) else if "%CHAT%"=="1" (
    set "CMD_ARGS=-cnv -m "%MODEL_PATH%" -c %CTX% -ngl %NGL% !CMD_ARGS!"
) else (
    set "CMD_ARGS=-m "%MODEL_PATH%" -c %CTX% -ngl %NGL% !CMD_ARGS!"
)
:decensor
if "%DECENSOR_OFF%"=="0" (
    if not "%DECENSOR_SPEC%"=="" (
        set "CMD_ARGS=!CMD_ARGS! --decensor "%DECENSOR_SPEC%""
    ) else (
        set "CMD_ARGS=!CMD_ARGS! --decensor"
    )
    if not "%DECENSOR_STRENGTH%"=="" set "CMD_ARGS=!CMD_ARGS! --decensor-strength %DECENSOR_STRENGTH%"
    if not "%DECENSOR_DIR%"==""      set "CMD_ARGS=!CMD_ARGS! --decensor-dir "%DECENSOR_DIR%""
)
if not "%NGRAM_PATH%"=="" set "CMD_ARGS=!CMD_ARGS! --ple "%NGRAM_PATH%""
if not "%MOE_STREAM%"==""  set "CMD_ARGS=!CMD_ARGS! --moe-stream "%MOE_STREAM%""

echo == %BIN% !CMD_ARGS! ==
"%BIN%" !CMD_ARGS!
exit /b %errorlevel%
