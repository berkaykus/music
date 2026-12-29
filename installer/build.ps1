<#
stemlab - Windows kurulum programini (Setup.exe) derler.

Adimlar:
  1. Tasinabilir Python 3.12 (python-build-standalone) -> build\app\python
  2. Kilitli surumlerle paketler (CPU PyTorch) ve stemlab'in kendisi
  3. Gereksiz dosyalarin ayiklanmasi, Visual C++ calisma zamani DLL'leri
  4. ffmpeg + ffprobe (LGPL derlemesi) -> build\app\ffmpeg
  5. Edge WebView2 kurucusu -> build\redist
  6. Baslaticilar (stemlab.exe, stemlab-cli.exe)
  7. Inno Setup ile build\installer\stemlab-<surum>-setup.exe

Gerekenler: uv, .NET Framework 4 (csc.exe; Windows'ta hazir gelir), Inno Setup 6
(yoksa Chocolatey ile kurulur). Internet baglantisi gerekir.
#>
param(
    [string]$Version = '',
    [switch]$SkipInstaller
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Repo = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $Repo 'build'
$App = Join-Path $Build 'app'
$Redist = Join-Path $Build 'redist'
$Python = Join-Path $App 'python\python.exe'

function Step([string]$Text) { Write-Host ""; Write-Host "== $Text" -ForegroundColor Cyan }

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe basarisiz oldu (cikis kodu $LASTEXITCODE): $($Arguments -join ' ')" }
}

function Get-FolderMB([string]$Path) {
    $sum = (Get-ChildItem -Path $Path -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    return [math]::Round($sum / 1MB)
}

if (-not $Version) {
    $match = Select-String -Path (Join-Path $Repo 'pyproject.toml') -Pattern '^version = "(.+)"' | Select-Object -First 1
    $Version = $match.Matches[0].Groups[1].Value
}
Write-Host "stemlab $Version kurulum programi derleniyor"

if (Test-Path $Build) { Remove-Item -Recurse -Force $Build }
New-Item -ItemType Directory -Force -Path $App, $Redist | Out-Null

# --- 1. Python -------------------------------------------------------------
Step "Python 3.12"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Build 'uv-python'
Invoke-Checked 'uv' @('python', 'install', '3.12')
$pyDir = Get-ChildItem -Path $env:UV_PYTHON_INSTALL_DIR -Directory |
    Where-Object { $_.Name -match '^cpython-3\.12\.\d+' -and -not $_.LinkType } |
    Select-Object -First 1
if (-not $pyDir) { throw "uv'nin indirdigi Python klasoru bulunamadi." }
Copy-Item -Path $pyDir.FullName -Destination (Join-Path $App 'python') -Recurse
Remove-Item -Force (Join-Path $App 'python\Lib\EXTERNALLY-MANAGED') -ErrorAction SilentlyContinue
Invoke-Checked $Python @('-I', '-c', 'import sys; print(sys.version)')

# --- 2. Paketler -----------------------------------------------------------
Step "Paketler (kilitli surumler, CPU PyTorch)"
Push-Location $Repo
try {
    $req = Join-Path $Build 'requirements.txt'
    Invoke-Checked 'uv' @('export', '--quiet', '--locked', '--extra', 'cpu', '--extra', 'desktop', '--no-emit-project', '--no-hashes', '--python', '3.12', '-o', $req)
    Invoke-Checked 'uv' @('pip', 'install', '--quiet', '--python', $Python, '--break-system-packages', '-r', $req)
    Invoke-Checked 'uv' @('build', '--wheel', '--out-dir', (Join-Path $Build 'wheel'))
    $wheel = Get-ChildItem -Path (Join-Path $Build 'wheel') -Filter 'stemlab-*.whl' | Select-Object -First 1
    Invoke-Checked 'uv' @('pip', 'install', '--python', $Python, '--break-system-packages', '--no-deps', $wheel.FullName)
} finally {
    Pop-Location
}
$check = "import stemlab, torch, torchvision, webview, audio_separator, pip; from stemlab.server.web import web_dist_dir; d = web_dist_dir(); assert (d / 'index.html').is_file(), d; from stemlab.desktop import icon_path; assert icon_path().is_file(); print('stemlab', stemlab.__version__, 'torch', torch.__version__, 'arayuz', d)"
Invoke-Checked $Python @('-I', '-c', $check)

# --- 3. Ayiklama ve calisma zamani DLL'leri --------------------------------
Step "Gereksiz dosyalar ayiklaniyor"
$before = Get-FolderMB $App
$site = Join-Path $App 'python\Lib\site-packages'
$remove = @(
    'python\Lib\test', 'python\Lib\idlelib', 'python\Lib\tkinter', 'python\Lib\turtledemo',
    'python\tcl', 'python\include', 'python\libs',
    'python\Lib\site-packages\torch\include'
)
foreach ($item in $remove) {
    $path = Join-Path $App $item
    if (Test-Path $path) { Remove-Item -Recurse -Force $path }
}
Get-ChildItem -Path (Join-Path $site 'torch\lib') -Filter '*.lib' -ErrorAction SilentlyContinue | Remove-Item -Force
# Kurulum sirasinda uretilen baslaticilar derleme makinesindeki yolu icerir; kullanilmaz.
Get-ChildItem -Path (Join-Path $App 'python\Scripts') -Filter '*.exe' -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem -Path $App -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force

# Visual C++ calisma zamani: hedef bilgisayarda kurulu olmayabilir, uygulamanin yanina konur.
# Python ile gelen eski kopyalarin uzerine yazilir: PyTorch daha yeni surumu ister.
$runtime = @('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'msvcp140_atomic_wait.dll',
    'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll',
    'vcomp140.dll', 'concrt140.dll')
foreach ($dll in $runtime) {
    $source = Join-Path $env:SystemRoot "System32\$dll"
    if (Test-Path $source) { Copy-Item $source (Join-Path $App "python\$dll") -Force }
}
# Paketlerin istedigi her Visual C++ kitapligi klasorde olmali; biri eksikse derleme durur
# (temiz Windows'ta PyTorch'un yuklenememesinin nedeni buydu).
& $Python -I (Join-Path $Repo 'scripts\pe_imports.py') --ignore tbb12.dll --shipped vcruntime,msvcp,vcomp,concrt (Join-Path $App 'python')
if ($LASTEXITCODE -ne 0) { throw "Uygulama klasorunde eksik kitaplik var (yukaridaki liste)" }
Write-Host "Uygulama klasoru: $before MB -> $(Get-FolderMB $App) MB"

# --- 4. ffmpeg -------------------------------------------------------------
Step "ffmpeg (LGPL, paylasimli kitaplikli derleme)"
# BtbN derlemeleri: en yeni iki kararli dal "latest" surumunde tutulur. Paylasimli (shared)
# derleme hem daha kucuktur hem de LGPL kosullarina (kitapliklarin degistirilebilmesi) uyar.
$ffBase = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest'
$ffNames = @(
    'ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip',
    'ffmpeg-n8.0-latest-win64-lgpl-shared-8.0.zip',
    'ffmpeg-n7.1-latest-win64-lgpl-shared-7.1.zip',
    'ffmpeg-master-latest-win64-lgpl-shared.zip'
)
$zip = Join-Path $Build 'ffmpeg.zip'
$ffName = $null
foreach ($name in $ffNames) {
    try {
        Invoke-WebRequest -Uri "$ffBase/$name" -OutFile $zip -UseBasicParsing
        $ffName = $name
        break
    } catch {
        Write-Host "  $name indirilemedi: $($_.Exception.Message)"
    }
}
if (-not $ffName) { throw "Uygun ffmpeg paketi indirilemedi." }
Write-Host "ffmpeg paketi: $ffName"
$unpacked = Join-Path $Build 'ffmpeg-unpacked'
# Expand-Archive, PowerShell 7 icinden cagrilan Windows PowerShell 5.1'de yanlis modulu
# yukleyip hata verebiliyor; .NET dogrudan kullanilir.
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $unpacked)
$ffDir = Join-Path $App 'ffmpeg'
New-Item -ItemType Directory -Force -Path $ffDir | Out-Null
$ffBin = Get-ChildItem -Path $unpacked -Recurse -Filter 'ffmpeg.exe' | Select-Object -First 1
if (-not $ffBin) { throw "ffmpeg.exe ffmpeg paketinde bulunamadi." }
Get-ChildItem -Path $ffBin.DirectoryName -File |
    Where-Object { $_.Name -ne 'ffplay.exe' } |
    ForEach-Object { Copy-Item $_.FullName (Join-Path $ffDir $_.Name) }
if (-not (Test-Path (Join-Path $ffDir 'ffprobe.exe'))) { throw "ffprobe.exe ffmpeg paketinde bulunamadi." }
$license = Get-ChildItem -Path $unpacked -Recurse -Filter 'LICENSE*' | Select-Object -First 1
if ($license) { Copy-Item $license.FullName (Join-Path $ffDir 'LICENSE.txt') }
Set-Content -Path (Join-Path $ffDir 'KAYNAK.txt') -Encoding UTF8 -Value @"
Bu klasordeki ffmpeg.exe, ffprobe.exe ve *.dll dosyalari FFmpeg projesinin LGPL lisansli,
paylasimli kitaplikli derlemesidir; degistirilmeden dagitilmaktadir.
Paket: $ffName
Derleme kaynagi: https://github.com/BtbN/FFmpeg-Builds
FFmpeg kaynak kodu: https://ffmpeg.org/download.html
"@
Remove-Item -Recurse -Force $unpacked, $zip
$encoders = & (Join-Path $ffDir 'ffmpeg.exe') -hide_banner -encoders | Out-String
if ($LASTEXITCODE -ne 0) { throw "ffmpeg calismadi (cikis kodu $LASTEXITCODE)." }
foreach ($needed in @('libmp3lame', 'libvorbis', ' aac ', ' flac ')) {
    if ($encoders -notmatch [regex]::Escape($needed)) { throw "ffmpeg derlemesinde '$needed' kodlayicisi yok." }
}
Write-Host "ffmpeg klasoru: $(Get-FolderMB $ffDir) MB"

# --- 5. WebView2 kurucusu --------------------------------------------------
Step "Edge WebView2 kurucusu"
$webview = Join-Path $Redist 'MicrosoftEdgeWebview2Setup.exe'
Invoke-WebRequest -Uri 'https://go.microsoft.com/fwlink/p/?LinkId=2124703' -OutFile $webview -UseBasicParsing
if ((Get-Item $webview).Length -lt 500KB) { throw "WebView2 kurucusu indirilemedi." }

# --- 6. Baslaticilar -------------------------------------------------------
Step "Baslaticilar"
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "csc.exe bulunamadi: $csc" }
$source = Join-Path $PSScriptRoot 'launcher\Launcher.cs'
$icon = Join-Path $Repo 'src\stemlab\assets\stemlab.ico'
Invoke-Checked $csc @('/nologo', '/optimize+', '/platform:x64', '/target:winexe', "/win32icon:$icon", "/out:$(Join-Path $App 'stemlab.exe')", $source)
Invoke-Checked $csc @('/nologo', '/optimize+', '/platform:x64', '/target:exe', '/define:CLI', "/win32icon:$icon", "/out:$(Join-Path $App 'stemlab-cli.exe')", $source)
Invoke-Checked (Join-Path $App 'stemlab-cli.exe') @('--version')

# --- 7. Onbellek ve bildirimler --------------------------------------------
Step "Python dosyalari onceden derleniyor"
# Kurulum programi dosya saatlerini yuvarlar; saat yerine icerik ozetine dayali, denetimsiz
# onbellek dosyalari kullanilir ki ilk acilista yeniden derleme olmasin.
& $Python -I -m compileall -q -j 0 --invalidation-mode unchecked-hash (Join-Path $App 'python\Lib') | Out-Null
Set-Content -Path (Join-Path $App 'surum.txt') -Encoding ASCII -Value $Version
Set-Content -Path (Join-Path $App 'LISANSLAR.txt') -Encoding UTF8 -Value @"
stemlab $Version

Bu kurulum ucuncu taraf yazilimlar icerir; her biri kendi lisansiyla dagitilir:
- Python (PSF License) - python\LICENSE.txt
- PyTorch, torchvision (BSD), NumPy, SciPy, librosa, soundfile, soxr, FastAPI, uvicorn,
  audio-separator (MIT) ve bagimliliklari - lisans metinleri python\Lib\site-packages
  altindaki her paketin *.dist-info klasorundedir.
- alphaTab (MPL 2.0) ve Bravura yazi tipi (SIL OFL 1.1) - web arayuzunun nota gorunumu
- FFmpeg (LGPL) - ffmpeg\LICENSE.txt ve ffmpeg\KAYNAK.txt
- Microsoft Visual C++ calisma zamani ve Edge WebView2 (Microsoft lisans kosullari)

Ayirma modelleri kurulumda yer almaz; ilk kullanimda internetten indirilir ve kendi
lisans kosullarina tabidir.
"@
Write-Host "Uygulama klasoru (son): $(Get-FolderMB $App) MB"

if ($SkipInstaller) { return }

# --- 8. Kurulum programi ---------------------------------------------------
Step "Inno Setup"
$iscc = $null
$candidates = @(
    (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
    (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe')
)
foreach ($candidate in $candidates) { if (Test-Path $candidate) { $iscc = $candidate; break } }
if (-not $iscc) {
    $found = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($found) { $iscc = $found.Source }
}
if (-not $iscc) {
    Write-Host "Inno Setup bulunamadi; Chocolatey ile kuruluyor..."
    Invoke-Checked 'choco' @('install', 'innosetup', '-y', '--no-progress')
    $iscc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $iscc) { throw "Inno Setup (ISCC.exe) bulunamadi." }
Invoke-Checked $iscc @('/Qp', "/DAppVersion=$Version", (Join-Path $PSScriptRoot 'stemlab.iss'))

$setup = Get-ChildItem -Path (Join-Path $Build 'installer') -Filter '*-setup.exe' | Select-Object -First 1
$hash = (Get-FileHash -Algorithm SHA256 $setup.FullName).Hash
Write-Host ""
Write-Host "Kurulum programi: $($setup.FullName)" -ForegroundColor Green
Write-Host "Boyut: $([math]::Round($setup.Length / 1MB)) MB   SHA-256: $hash"
Set-Content -Path "$($setup.FullName).sha256" -Encoding ASCII -Value "$hash  $($setup.Name)"
