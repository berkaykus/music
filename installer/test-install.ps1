<#
stemlab kurulum programini sinar: sessiz kurulum, kurulu programla gercek ayirma,
tum disa aktarma bicimleri, pencere oz sinamasi, NVIDIA paketi mekanizmasi ve kaldirma.

Ornek: .\installer\test-install.ps1 -Setup build\installer\stemlab-0.1.0-setup.exe -OutDir out
  -NoGui     : pencere oz sinamasini atlar (masaustu oturumu olmayan ortamlar, or. kapsayici)
  -GpuPack   : NVIDIA hizlandirma paketini de indirip dener (2,6 GB)
#>
param(
    [Parameter(Mandatory = $true)][string]$Setup,
    [string]$OutDir = (Join-Path $env:TEMP 'stemlab-install-test'),
    [switch]$NoGui,
    [switch]$GpuPack,
    [switch]$KeepInstalled
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Repo = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$Setup = (Resolve-Path $Setup).Path
$AppDir = Join-Path $env:LOCALAPPDATA 'Programs\stemlab'
$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F2B8C1E-3A47-4D0B-9E55-71C2A9D4B803}_is1'
$Shortcuts = @()
foreach ($special in @('Programs', 'Desktop')) {
    $folder = [Environment]::GetFolderPath($special)
    if ($folder) { $Shortcuts += (Join-Path $folder 'stemlab.lnk') }
}

function Step([string]$Text) { Write-Host ""; Write-Host "== $Text" -ForegroundColor Cyan }
function Assert([bool]$Condition, [string]$Message) { if (-not $Condition) { throw "BASARISIZ: $Message" } else { Write-Host "  tamam: $Message" } }
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe basarisiz oldu (cikis kodu $LASTEXITCODE): $($Arguments -join ' ')" }
}

Step "Sessiz kurulum"
$watch = [Diagnostics.Stopwatch]::StartNew()
$process = Start-Process -FilePath $Setup -Wait -PassThru -ArgumentList @(
    '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CURRENTUSER', '/TASKS=desktopicon', "/LOG=$OutDir\install.log")
Assert ($process.ExitCode -eq 0) "kurulum cikis kodu 0 ($($process.ExitCode)), $([int]$watch.Elapsed.TotalSeconds) sn"
foreach ($file in @('stemlab.exe', 'stemlab-cli.exe', 'python\python.exe', 'python\pythonw.exe', 'ffmpeg\ffmpeg.exe', 'ffmpeg\ffprobe.exe', 'unins000.exe')) {
    Assert (Test-Path (Join-Path $AppDir $file)) "kuruldu: $file"
}
if (-not $NoGui) { foreach ($shortcut in $Shortcuts) { Assert (Test-Path $shortcut) "kisayol: $shortcut" } }
Assert (Test-Path $UninstallKey) "Program Ekle/Kaldir kaydi"
$sizeMB = [math]::Round(((Get-ChildItem $AppDir -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB)
Write-Host "  kurulu boyut: $sizeMB MB"

$Cli = Join-Path $AppDir 'stemlab-cli.exe'
$Py = Join-Path $AppDir 'python\python.exe'

Step "Sistem kitapliklari (programla gelen ffmpeg ve Python neye bagli)"
$imports = Join-Path $Repo 'scripts\pe_imports.py'
& $Py -I -X utf8 $imports (Join-Path $AppDir 'ffmpeg')
Assert ($LASTEXITCODE -eq 0) "ffmpeg icin gereken sistem kitapliklari bu Windows'ta var"
& $Py -I -X utf8 $imports --ignore tbb12.dll (Join-Path $AppDir 'python')
Assert ($LASTEXITCODE -eq 0) "Python ve paketler icin gereken sistem kitapliklari bu Windows'ta var"

Step "Komut satiri"
Invoke-Checked $Cli @('--version')
Invoke-Checked $Cli @('presets')

Step "Komut satirindan gercek ayirma (Hizli on ayar)"
$clipDir = Join-Path $OutDir 'Deneme Klasoru'
New-Item -ItemType Directory -Force -Path $clipDir | Out-Null
$clip = Join-Path $clipDir 'deneme.wav'
Invoke-Checked (Join-Path $AppDir 'ffmpeg\ffmpeg.exe') @('-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=220:duration=8', '-ac', '2', '-ar', '44100', $clip)
# Goreli yollar kullanicinin bulundugu klasore gore cozulmeli (kurulum klasorune gore degil).
Push-Location $clipDir
try {
    Invoke-Checked $Cli @('separate', 'deneme.wav', '-o', 'cikti', '--preset', 'fast', '--format', 'wav', '--bit-depth', '24')
} finally {
    Pop-Location
}
$written = @(Get-ChildItem (Join-Path $clipDir 'cikti') -Filter '*.wav')
Assert ($written.Count -eq 6) "6 kanal dosyasi goreli yolla dogru klasore yazildi ($($written.Count))"
Assert (-not (Test-Path (Join-Path $AppDir 'cikti'))) "kurulum klasorune dosya yazilmadi"

Step "Sunucu uzerinden: Hizli on ayar + tum disa aktarma bicimleri"
Invoke-Checked $Py @('-I', '-X', 'utf8', (Join-Path $Repo 'scripts\smoke_server.py'), '--preset', 'fast', '--formats')

Step "Sunucu uzerinden: Dengeli on ayar (varsayilan model)"
Invoke-Checked $Py @('-I', '-X', 'utf8', (Join-Path $Repo 'scripts\smoke_server.py'), '--preset', 'balanced', '--seconds', '10', '--auto')

if (-not $NoGui) {
    Step "Pencere oz sinamasi (gercek pencere, gercek model)"
    $env:STEMLAB_SELFTEST_DIR = Join-Path $OutDir 'selftest'
    $gui = Start-Process -FilePath (Join-Path $AppDir 'stemlab.exe') -ArgumentList '--self-test' -Wait -PassThru
    $logRoot = if ($env:STEMLAB_HOME) { $env:STEMLAB_HOME } else { Join-Path $env:LOCALAPPDATA 'stemlab' }
    $log = Join-Path $logRoot 'logs\app.log'
    if (Test-Path $log) {
        Copy-Item $log (Join-Path $OutDir 'app.log') -Force
        Get-Content $log -Encoding UTF8 | Where-Object { $_ -notmatch '^INFO:' } | Select-Object -Last 40 | ForEach-Object { Write-Host "  | $_" }
    }
    Assert ($gui.ExitCode -eq 0) "pencere oz sinamasi cikis kodu 0 ($($gui.ExitCode))"
}

if ($GpuPack) {
    Step "NVIDIA hizlandirma paketi (indir, etkinlestir, ekran karti yokken islemciye dus)"
    Invoke-Checked $Py @('-I', '-X', 'utf8', '-c', "from stemlab import gpu_pack; raise SystemExit(gpu_pack.main(['install']))")
    Invoke-Checked $Py @('-I', '-X', 'utf8', '-c', "import stemlab, torch; from stemlab import gpu_pack; s = gpu_pack.status(); print(torch.__version__, torch.__file__, s); assert '+cu' in torch.__version__, torch.__version__; assert s.installed; assert gpu_pack.ensure_usable()")
    Invoke-Checked $Py @('-I', '-X', 'utf8', (Join-Path $Repo 'scripts\smoke_server.py'), '--preset', 'fast')
    Invoke-Checked $Py @('-I', '-X', 'utf8', '-c', "from stemlab import gpu_pack; raise SystemExit(gpu_pack.main(['remove']))")
    Invoke-Checked $Py @('-I', '-X', 'utf8', '-c', "import stemlab, torch; assert '+cu' not in torch.__version__, torch.__version__; print('paket kaldirildi, torch', torch.__version__)")
    $packRoot = Join-Path $(if ($env:STEMLAB_HOME) { $env:STEMLAB_HOME } else { Join-Path $env:LOCALAPPDATA 'stemlab' }) 'gpu-pack'
    Assert (-not (Test-Path $packRoot)) "paket klasoru silindi"
    $leftover = @(Get-ChildItem $env:TEMP -Filter 'pip-*' -ErrorAction SilentlyContinue)
    Assert ($leftover.Count -eq 0) "gecici klasorde pip kalintisi yok ($($leftover.Count))"
}

Step "Uzerine kurma (surum yukseltme): eski dosyalar temizlenmeli, kullanicinin dosyalari kalmali"
$stale = Join-Path $AppDir 'python\Lib\site-packages\eski_surumden_kalan.py'
Set-Content -Path $stale -Value 'x = 1' -Encoding ASCII
$mine = Join-Path $AppDir 'kullanicinin dosyasi.txt'
Set-Content -Path $mine -Value 'dokunma' -Encoding ASCII
$again = Start-Process -FilePath $Setup -Wait -PassThru -ArgumentList @(
    '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CURRENTUSER', "/LOG=$OutDir\upgrade.log")
Assert ($again.ExitCode -eq 0) "uzerine kurulum cikis kodu 0 ($($again.ExitCode))"
Assert (-not (Test-Path $stale)) "eski surumden kalan dosya silindi"
Assert (Test-Path $mine) "kullanicinin kurulum klasorundeki dosyasi yerinde"
Invoke-Checked $Cli @('--version')
Invoke-Checked $Py @('-I', '-X', 'utf8', (Join-Path $Repo 'scripts\smoke_server.py'), '--preset', 'fast')

if ($KeepInstalled) { Write-Host ""; Write-Host "KURULUM SINAMASI BASARILI (program kurulu birakildi)" -ForegroundColor Green; return }

Step "Kaldirma"
$dataRoot = if ($env:STEMLAB_HOME) { $env:STEMLAB_HOME } else { Join-Path $env:LOCALAPPDATA 'stemlab' }
$uninstall = Start-Process -FilePath (Join-Path $AppDir 'unins000.exe') -Wait -PassThru -ArgumentList @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART')
Assert ($uninstall.ExitCode -eq 0) "kaldirma cikis kodu 0 ($($uninstall.ExitCode))"
$deadline = (Get-Date).AddSeconds(90)
while ((Test-Path (Join-Path $AppDir 'python')) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
Assert (-not (Test-Path (Join-Path $AppDir 'python'))) "program dosyalari silindi"
Assert (Test-Path $mine) "kaldirma kullanicinin kurulum klasorundeki dosyasina dokunmadi"
Remove-Item -Force $mine
foreach ($shortcut in $Shortcuts) { Assert (-not (Test-Path $shortcut)) "kisayol silindi: $shortcut" }
Assert (-not (Test-Path $UninstallKey)) "Program Ekle/Kaldir kaydi silindi"
Assert (Test-Path $dataRoot) "kullanici verisi yerinde birakildi: $dataRoot"

Write-Host ""
Write-Host "KURULUM SINAMASI BASARILI" -ForegroundColor Green
