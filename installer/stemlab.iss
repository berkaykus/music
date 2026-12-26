; stemlab - Windows kurulum programı (Inno Setup 6)
;
; Derleme: installer\build.ps1 önce build\app klasörünü hazırlar, sonra bu betiği derler.
;   ISCC.exe /DAppVersion=0.1.0 installer\stemlab.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#define AppName "stemlab"
#define AppExe "stemlab.exe"

[Setup]
AppId={{6F2B8C1E-3A47-4D0B-9E55-71C2A9D4B803}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=stemlab
VersionInfoVersion={#AppVersion}.0
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
; Yönetici yetkisi gerekmez. Tüm kullanıcılar için kurmak isteyen /ALLUSERS ile çalıştırır.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
UsedUserAreasWarning=no
#if Ver >= 0x06030000
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#else
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
#endif
MinVersion=10.0.17763
OutputDir=..\build\installer
OutputBaseFilename=stemlab-{#AppVersion}-setup
SetupIconFile=..\src\stemlab\assets\stemlab.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
Compression=lzma2/normal
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
; Açık uygulamayı algıla ve kapatılmasını iste (desktop.py aynı adla bir kilit tutar).
AppMutex=stemlab-app-running
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
; Inno Setup'ın Türkçe dil dosyasındaki yazım hatasının düzeltilmişi ("icin").
turkish.SelectDirBrowseLabel=İlerlemek için Sonraki üzerine tıklayın. Farklı bir klasör seçmek için Göz at üzerine tıklayın.

[CustomMessages]
turkish.WebView2Status=Microsoft Edge WebView2 kuruluyor...
english.WebView2Status=Installing Microsoft Edge WebView2...
turkish.RemoveData=İndirilen modeller, ayrılmış kanallar ve ayarlar da silinsin mi?%n%n%1%n%nHayır derseniz bu veriler yerinde kalır ve programı yeniden kurduğunuzda kullanılır.
english.RemoveData=Also delete downloaded models, separated stems and settings?%n%n%1%n%nIf you choose No they are kept and reused when you install again.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\build\app\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "..\build\redist\MicrosoftEdgeWebview2Setup.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall; Check: NeedsWebView2

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "stemlab.app"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "stemlab.app"; Tasks: desktopicon

[Run]
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "{cm:WebView2Status}"; Check: NeedsWebView2; Flags: waituntilterminated
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[InstallDelete]
; Sürüm yükseltmede eski sürümün dosyaları yenileriyle karışmasın.
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\ffmpeg"

[UninstallDelete]
; Yalnızca programın kendi klasörleri silinir (Python çalışırken oluşan dosyalar dahil).
; Kullanıcı kurulum için dolu bir klasör seçmiş olabilir; {app} ancak boşsa kaldırılır.
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: dirifempty; Name: "{app}"

[Code]
const
  WebView2ClientKey = 'Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

function HasWebView2Version(RootKey: Integer; const SubKey: String): Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(RootKey, SubKey, 'pv', Version)
    and (Version <> '') and (Version <> '0.0.0.0');
end;

function NeedsWebView2: Boolean;
begin
  Result := not (
    HasWebView2Version(HKLM32, 'SOFTWARE\' + WebView2ClientKey) or
    HasWebView2Version(HKLM64, 'SOFTWARE\' + WebView2ClientKey) or
    HasWebView2Version(HKCU, 'Software\' + WebView2ClientKey));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep <> usPostUninstall then
    exit;
  DataDir := ExpandConstant('{localappdata}\stemlab');
  if not DirExists(DataDir) then
    exit;
  { Sessiz kaldırmada kullanıcı verisine dokunulmaz. }
  if UninstallSilent then
    exit;
  if MsgBox(FmtMessage(CustomMessage('RemoveData'), [DataDir]), mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
    DelTree(DataDir, True, True, True);
end;
