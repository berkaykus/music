<#
stemlab - Windows kurulumu.

Yaptıkları:
  1. uv aracını (Python ve paket yöneticisi) yoksa indirir.
  2. Python 3.12 ile sanal ortamı kurar; NVIDIA ekran kartı varsa CUDA sürümünü seçer.
  3. ffmpeg ve ffprobe yoksa indirir.
  4. Masaüstüne ve Başlat menüsüne "stemlab" kısayolu koyar.

Yönetici yetkisi gerekmez. Her şey bu klasöre ve %LOCALAPPDATA%\stemlab altına yazılır.
#>
param(
    [ValidateSet('auto', 'cpu', 'gpu')]
    [string]$Device = 'auto',
    [switch]$NoShortcut,
    [switch]$Dev
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = Split-Path -Parent $PSScriptRoot
$AppRoot = if ($env:STEMLAB_HOME) { $env:STEMLAB_HOME } else { Join-Path $env:LOCALAPPDATA 'stemlab' }
$ToolsDir = Join-Path $AppRoot 'tools'
$BinDir = Join-Path $AppRoot 'bin'
New-Item -ItemType Directory -Force -Path $ToolsDir, $BinDir | Out-Null

function Step([string]$Text) { Write-Host ""; Write-Host "== $Text" -ForegroundColor Cyan }

function Get-Zip([string]$Url, [string]$Target) {
    $zip = Join-Path $env:TEMP ("stemlab-" + [Guid]::NewGuid().ToString('N') + ".zip")
    Invoke-WebRequest -Uri $Url -OutFile $zip -UseBasicParsing
    if (Test-Path $Target) { Remove-Item -Recurse -Force $Target }
    Expand-Archive -Path $zip -DestinationPath $Target
    Remove-Item -Force $zip
}

# --- 1. uv ---------------------------------------------------------------
Step "uv aranıyor"
$uv = $null
$found = Get-Command uv -ErrorAction SilentlyContinue
if ($found) { $uv = $found.Source }
$localUv = Join-Path $ToolsDir 'uv.exe'
if (-not $uv -and (Test-Path $localUv)) { $uv = $localUv }
if (-not $uv) {
    Write-Host "uv indiriliyor..."
    $tmp = Join-Path $env:TEMP ("stemlab-uv-" + [Guid]::NewGuid().ToString('N'))
    Get-Zip 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' $tmp
    $exe = Get-ChildItem -Path $tmp -Recurse -Filter 'uv.exe' | Select-Object -First 1
    if (-not $exe) { throw "uv.exe indirilen pakette bulunamadı." }
    Copy-Item $exe.FullName $localUv -Force
    Remove-Item -Recurse -Force $tmp
    $uv = $localUv
}
Write-Host "uv: $uv"

# --- 2. Aygıt seçimi -----------------------------------------------------
if ($Device -eq 'auto') {
    $Device = 'cpu'
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi *> $null
        if ($LASTEXITCODE -eq 0) { $Device = 'gpu' }
    }
}
if ($Device -eq 'gpu') {
    Step "NVIDIA ekran kartı için CUDA sürümü kurulacak (yaklaşık 3 GB indirme)"
} else {
    Step "İşlemci (CPU) sürümü kurulacak (yaklaşık 500 MB indirme)"
}

# --- 3. Python ortamı ----------------------------------------------------
Push-Location $Repo
try {
    $syncArgs = @('sync', '--locked', '--python', '3.12', '--extra', $Device, '--extra', 'desktop')
    if ($Dev) { $syncArgs += @('--extra', 'dev') }
    & $uv @syncArgs
    if ($LASTEXITCODE -ne 0) { throw "Paket kurulumu başarısız oldu (uv sync)." }
} finally {
    Pop-Location
}
$Python = Join-Path $Repo '.venv\Scripts\python.exe'
$AppExe = Join-Path $Repo '.venv\Scripts\stemlab-app.exe'
if (-not (Test-Path $AppExe)) { throw "Başlatıcı oluşmadı: $AppExe" }

# --- 4. ffmpeg -----------------------------------------------------------
Step "ffmpeg aranıyor"
$haveBundled = (Test-Path (Join-Path $BinDir 'ffmpeg.exe')) -and (Test-Path (Join-Path $BinDir 'ffprobe.exe'))
$haveSystem = (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and (Get-Command ffprobe -ErrorAction SilentlyContinue)
if ($haveBundled) {
    Write-Host "ffmpeg hazır: $BinDir"
} elseif ($haveSystem) {
    Write-Host "Sistemdeki ffmpeg kullanılacak."
} else {
    Write-Host "ffmpeg indiriliyor (yaklaşık 100 MB)..."
    $tmp = Join-Path $env:TEMP ("stemlab-ffmpeg-" + [Guid]::NewGuid().ToString('N'))
    # Tek bir indirme adresine bağlı kalınmaz: biri yanıt vermezse sıradaki denenir.
    $sources = @(
        'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip',
        'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-lgpl-8.1.zip',
        'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip')
    $downloaded = $false
    foreach ($source in $sources) {
        try { Get-Zip $source $tmp; $downloaded = $true; break }
        catch { Write-Host "  indirilemedi ($source): $($_.Exception.Message)" }
    }
    if (-not $downloaded) { throw "ffmpeg indirilemedi. İnternet bağlantınızı denetleyip betiği yeniden çalıştırın." }
    foreach ($name in @('ffmpeg.exe', 'ffprobe.exe')) {
        $exe = Get-ChildItem -Path $tmp -Recurse -Filter $name | Select-Object -First 1
        if (-not $exe) { throw "$name indirilen pakette bulunamadı." }
        Copy-Item $exe.FullName (Join-Path $BinDir $name) -Force
    }
    Remove-Item -Recurse -Force $tmp
    Write-Host "ffmpeg kuruldu: $BinDir"
}

# --- 5. Denetim ----------------------------------------------------------
Step "Kurulum denetleniyor"
& $Python -c "import stemlab, torch; from stemlab import paths; import subprocess; print('stemlab', stemlab.__version__, '| torch', torch.__version__, '| CUDA:', torch.cuda.is_available()); subprocess.run([paths.ffmpeg_exe(), '-version'], check=True, capture_output=True); subprocess.run([paths.ffprobe_exe(), '-version'], check=True, capture_output=True); print('ffmpeg:', paths.ffmpeg_exe())"
if ($LASTEXITCODE -ne 0) { throw "Kurulum denetimi başarısız oldu." }

# --- 6. Kısayollar -------------------------------------------------------
if (-not $NoShortcut) {
    Step "Kısayollar oluşturuluyor"
    $shell = New-Object -ComObject WScript.Shell
    $targets = @(
        (Join-Path ([Environment]::GetFolderPath('Desktop')) 'stemlab.lnk'),
        (Join-Path ([Environment]::GetFolderPath('Programs')) 'stemlab.lnk')
    )
    foreach ($path in $targets) {
        $link = $shell.CreateShortcut($path)
        $link.TargetPath = $AppExe
        $link.WorkingDirectory = $Repo
        $link.Description = 'stemlab - şarkıyı enstrüman kanallarına ayırır'
        $link.Save()
        Write-Host "Kısayol: $path"
    }
}

Write-Host ""
Write-Host "Kurulum tamamlandı. Masaüstündeki 'stemlab' kısayolu ile başlatabilirsiniz." -ForegroundColor Green
Write-Host "İlk ayırmada model dosyaları indirilir (ön ayara göre 50 MB - 1,5 GB)."
