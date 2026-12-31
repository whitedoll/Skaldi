# Skaldi 한 번에 설치 (Windows PowerShell). 보통은 프로젝트 폴더의 install.bat 을 두 번 누른다.
#
#   install.bat                  # 전부 설치하고 바탕 화면 바로가기까지
#   install.bat -SkipOllama      # Ollama 와 번역 모델은 나중에
#   install.bat -Translator local            # 번역 모델을 묻지 않고 내 PC(Ollama)로
#   install.bat -Translator sonnet           # 묻지 않고 외부 모델로 (codex:…, agy:… 도 된다)
#   install.bat -Anytext -Gemini # 선택 기능까지
#
# 하는 일: PC 확인 → 실행에 필요한 윈도우 구성 요소 → uv·파이썬 환경 → 번역 모델 고르기 → (내 PC 면) Ollama 와 번역 모델 → 로컬 모델 → 점검 → 바로가기
# 여러 번 돌려도 된다. 이미 있는 것은 건너뛰고, 끊긴 내려받기는 이어서 받는다.

[CmdletBinding()]
param(
    [switch]$Anytext,       # AnyText 렌더러 (비교용 생성 렌더러, 가중치 약 2GB)
    [switch]$Gemini,        # Gemini 번역 백엔드 패키지
    [string]$Translator,    # 번역을 맡길 모델: local 또는 외부 CLI 모델. 주지 않으면 물어본다
    [switch]$SkipOllama,    # Ollama 설치와 번역 모델 내려받기 건너뛰기
    [switch]$SkipModels,    # 탐지·OCR·분할·LaMa 모델 미리 받기 건너뛰기
    [switch]$NoShortcut     # 바탕 화면 바로가기를 만들지 않기
)

$ErrorActionPreference = "Stop"
# Windows PowerShell 5.1 은 콘솔 기본 인코딩이 ANSI 라 한글 출력이 깨진다
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$problems = New-Object System.Collections.Generic.List[string]

function Step($text) { Write-Host "`n=== $text" -ForegroundColor Cyan }
function Warn($text) { Write-Host "  ! $text" -ForegroundColor Yellow }
function Problem($text) { Warn $text; $problems.Add($text) }
function Test-Cmd($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }

# 방금 설치한 프로그램은 이 창의 PATH 에 없다. 레지스트리의 값을 뒤에 덧붙인다
function Update-Path {
    $env:Path = (@($env:Path, "$env:USERPROFILE\.local\bin", "$env:LOCALAPPDATA\Programs\Ollama",
                   [Environment]::GetEnvironmentVariable("Path", "Machine"),
                   [Environment]::GetEnvironmentVariable("Path", "User")) | Where-Object { $_ }) -join ";"
}

# winget 으로 설치한다. 되었으면 $true
function Install-Winget($id, $name) {
    if (-not (Test-Cmd winget)) { return $false }
    Write-Host "  설치하는 중: $name (winget $id)" -ForegroundColor Green
    & winget install --id $id --exact --source winget --silent --accept-package-agreements --accept-source-agreements | Out-Host
    $code = $LASTEXITCODE
    Update-Path
    return ($code -eq 0)
}

function Test-Ollama {
    try { Invoke-RestMethod "$ollamaHost/api/tags" -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

# ---- 1. PC 확인 ----------------------------------------------------------
Step "PC 확인"
if (-not [Environment]::Is64BitOperatingSystem) { throw "64비트 윈도우가 필요합니다." }
if (Test-Cmd nvidia-smi) {
    $gpu = @(& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits)[0]
    Write-Host "  그래픽카드: $gpu MiB"
    $vram = 0
    if ([int]::TryParse(($gpu -split ",")[-1].Trim(), [ref]$vram) -and $vram -lt 11000) {
        Warn "VRAM 이 12GB 보다 적습니다. 느리거나 메모리가 모자랄 수 있습니다."
    }
} else {
    Problem "NVIDIA 그래픽카드(드라이버)를 못 찾았습니다. CPU 로는 한 장에 몇 분씩 걸립니다. https://www.nvidia.com/drivers"
}
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
Write-Host "  메모리: ${ram}GB"
if ($ram -lt 24) { Warn "메모리가 적습니다. 외부 번역을 고르거나, 번역이 멈추면 config.yaml 의 llm 에 적힌 2비트 모델(11GB)로 바꾸세요." }
$free = [math]::Round((New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($root))).AvailableFreeSpace / 1GB)
Write-Host "  이 드라이브의 빈 공간: ${free}GB"
if ($free -lt 12) { Warn "이 드라이브에 12GB 이상 비워 두는 편이 안전합니다(내 PC 로 번역하면 Ollama 폴더에 따로 23GB)." }
Write-Host "  내려받는 모델은 각자의 라이선스를 따르며, 일부는 비상업 자료로 학습됐습니다(THIRD_PARTY_NOTICES.md)."

# ---- 2. 윈도우 구성 요소 -------------------------------------------------
Step "윈도우 구성 요소"
# torch·onnxruntime 이 쓴다. 새로 깐 윈도우에는 없다
$sys = Join-Path $env:WINDIR "System32"
if ((Test-Path "$sys\msvcp140.dll") -and (Test-Path "$sys\vcruntime140_1.dll")) {
    Write-Host "  Visual C++ 런타임: 있음"
} elseif (-not (Install-Winget "Microsoft.VCRedist.2015+.x64" "Visual C++ 런타임")) {
    Problem "Visual C++ 런타임을 설치하지 못했습니다. https://aka.ms/vs/17/release/vc_redist.x64.exe 를 직접 설치하세요."
}
# 독립 창이 쓴다. 윈도우 11 에는 들어 있다
$wv = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
if (@("HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\$wv", "HKCU:\Software\Microsoft\EdgeUpdate\Clients\$wv") |
        Where-Object { Test-Path $_ }) {
    Write-Host "  WebView2: 있음"
} elseif (-not (Install-Winget "Microsoft.EdgeWebView2Runtime" "WebView2")) {
    Warn "WebView2 를 설치하지 못했습니다. 창이 안 열리면 uv run python gui.py --browser 로 여세요."
}

# ---- 3. uv 와 파이썬 패키지 ----------------------------------------------
Step "파이썬 환경 (uv, 패키지 수 GB)"
if (-not (Test-Cmd uv)) { Update-Path }
if (-not (Test-Cmd uv)) {
    Write-Host "  uv 를 설치합니다 (https://docs.astral.sh/uv/)" -ForegroundColor Green
    # 설치 스크립트가 끝내기(exit)를 불러도 여기까지 끝나지 않게 따로 띄운다
    & powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression" | Out-Host
    Update-Path
    if (-not (Test-Cmd uv)) { throw "uv 를 설치하지 못했습니다. 인터넷 연결을 확인하고 다시 실행하세요." }
}
& uv --version
$syncArgs = @("sync", "--frozen")       # uv.lock 에 적힌 버전 그대로
if ($Gemini)  { $syncArgs += @("--extra", "gemini") }
if ($Anytext) { $syncArgs += @("--extra", "anytext") }
& uv @syncArgs
if ($LASTEXITCODE -ne 0) { throw "파이썬 패키지 설치(uv sync) 실패. 다시 실행하면 이어서 합니다." }
$py = Join-Path $root ".venv\Scripts\python.exe"

# ---- 4. 번역 모델 --------------------------------------------------------
Step "번역 모델 고르기"
$chooseArgs = @("scripts/choose_translator.py")
if ($Translator) { $chooseArgs += @("--model", $Translator) }
& $py @chooseArgs
$choice = $LASTEXITCODE                 # 0 외부 모델, 3 내 PC
if ($choice -ne 0 -and $choice -ne 3) {
    Problem "번역 모델을 정하지 못했습니다. uv run python scripts/choose_translator.py 로 다시 고르세요."
}
if ($choice -eq 0) {
    Write-Host "  외부 모델로 번역하므로 Ollama 와 번역 모델(23GB)은 받지 않습니다."
}

if ($choice -eq 3 -and -not $SkipOllama) {
    Step "Ollama 와 번역 모델 (약 23GB)"
    # config.yaml 에 적힌 주소와 모델 이름을 그대로 쓴다 (설정을 바꾸면 여기도 따라간다)
    $llm = @(& $py -c "from skaldi.config import load_config; c=load_config().llm; print(c.ollama_host.rstrip('/')); print('\n'.join(dict.fromkeys([c.vision_model, c.translate_model] + list(c.translate_fallbacks))))")
    if ($LASTEXITCODE -ne 0) { throw "config.yaml 을 읽지 못했습니다." }
    $ollamaHost = $llm[0].Trim()
    $models = @($llm | Select-Object -Skip 1 | ForEach-Object { $_.Trim() } | Where-Object { $_ })

    if (-not (Test-Cmd ollama)) { Update-Path }
    if (-not (Test-Cmd ollama)) { Install-Winget "Ollama.Ollama" "Ollama" | Out-Null }
    if (-not (Test-Cmd ollama)) {
        Problem "Ollama 를 설치하지 못했습니다. https://ollama.com/download 에서 설치한 뒤 install.bat 을 다시 실행하세요."
    } else {
        if (-not (Test-Ollama)) {
            Write-Host "  Ollama 를 켭니다"
            $app = Join-Path (Split-Path (Get-Command ollama).Source) "ollama app.exe"
            if (Test-Path -LiteralPath $app) { Start-Process -FilePath $app -WindowStyle Hidden }
            else { Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden }
            for ($i = 0; $i -lt 30 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 1 }
        }
        if (-not (Test-Ollama)) {
            Problem "Ollama 가 응답하지 않습니다($ollamaHost). Ollama 를 실행한 뒤 install.bat 을 다시 실행하세요."
        } else {
            $have = @((Invoke-RestMethod "$ollamaHost/api/tags").models | ForEach-Object { $_.name })
            foreach ($m in $models) {
                if ($have -contains $m -or $have -contains "${m}:latest") { Write-Host "  이미 있음: $m"; continue }
                Write-Host "  받는 중: $m" -ForegroundColor Green
                & ollama pull $m
                if ($LASTEXITCODE -ne 0) { Problem "번역 모델을 받지 못했습니다: $m (다시 실행하면 이어서 받습니다)" }
            }
        }
    }
}

# ---- 5. 로컬 모델 --------------------------------------------------------
if (-not $SkipModels) {
    Step "탐지·글자 판독·분할·지우기 모델 (약 1.5GB)"
    $dlArgs = @("scripts/download_models.py")
    if ($Anytext) { $dlArgs += "--anytext" }
    & $py @dlArgs
    if ($LASTEXITCODE -ne 0) { Problem "모델을 다 받지 못했습니다. 다시 실행하거나, 처음 번역할 때 자동으로 받습니다." }
}

# ---- 6. 점검 -------------------------------------------------------------
Step "점검"
& $py scripts/setup_check.py
if ($LASTEXITCODE -ne 0) { $problems.Add("점검에서 빠진 항목이 있습니다(위 '점검' 내용 참고).") }

# ---- 7. 바로가기 ---------------------------------------------------------
if (-not $NoShortcut) {
    Step "바탕 화면 바로가기"
    & $py scripts/make_shortcut.py
    if ($LASTEXITCODE -ne 0) { Problem "바로가기를 만들지 못했습니다. uv run python gui.py 로 여세요." }
}

if ($problems.Count) {
    Write-Host "`n설치가 다 끝나지 않았습니다. 남은 문제:" -ForegroundColor Yellow
    $problems | ForEach-Object { Write-Host "  - $_" }
    Write-Host "고친 뒤 install.bat 을 다시 실행하면 이미 된 것은 건너뜁니다."
    exit 1
}
Write-Host "`n설치 완료." -ForegroundColor Green
if (-not $NoShortcut) { Write-Host "  바탕 화면의 Skaldi 를 두 번 눌러 여세요." }
Write-Host "  uv run python gui.py             # 창으로 쓰기"
Write-Host "  uv run python -m skaldi book.zip # 명령줄로 쓰기"
exit 0
