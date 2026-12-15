; Inno Setup betiği (v0.25). Derleme: "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" packaging\CableVisionAnalyzer.iss
; Önce: pyinstaller packaging\cva.spec --noconfirm  (dist\CableVisionAnalyzer oluşur). PAKETLE.bat bunu yapar ve
; kurulumdan önce exe'nin öz-denetimini (--self-test) çalıştırır; başarısızsa kurulum dosyası üretilmez.
; Lisans uyarısı: PyQt5 GPL v3'tür; kapalı kaynak ticari dağıtım için Riverbank ticari lisansı veya PySide6
; (LGPL) geçişi gerekir. Ultralytics (AGPL) pakete DAHİL EDİLMEZ.

#define AppName "Cable Vision Analyzer"
#define AppVersion "0.25.0"
#define AppExe "CableVisionAnalyzer.exe"

[Setup]
AppId={{6C1E3B0A-5E43-4B7B-9E0E-CA7B1E0A0170}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Cable Vision Analyzer
DefaultDirName={autopf}\CableVisionAnalyzer
DefaultGroupName={#AppName}
OutputDir=..\dist\kurulum
OutputBaseFilename=CableVisionAnalyzer_{#AppVersion}_kurulum
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
VersionInfoVersion={#AppVersion}
CloseApplications=yes
SetupLogging=yes

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\CableVisionAnalyzer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Veri klasörü (ölçümler, raporlar)"; Filename: "{localappdata}\CableVisionAnalyzer"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Dirs]
Name: "{localappdata}\CableVisionAnalyzer"

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

; Kaldırırken ölçüm verileri (LOCALAPPDATA) SİLİNMEZ.
