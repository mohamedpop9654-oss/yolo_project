; Inno Setup 6.3+ script. Build with build_installer.bat (needs dist\SmartAssistant from build_app.bat).
#define AppName "Smart Visual Assistant"
#define AppExe "SmartAssistant.exe"

[Setup]
AppId={{B6E5C2A0-7C1F-4D55-9A41-5A1D3E5F7C10}
AppName={#AppName}
AppVersion=1.0
DefaultDirName={autopf}\SmartAssistant
DefaultGroupName={#AppName}
OutputDir=installer
OutputBaseFilename=SmartAssistant_Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayName={#AppName}

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "startup"; Description: "Start automatically when Windows starts"; GroupDescription: "Options:"; Flags: unchecked

[Files]
Source: "dist\SmartAssistant\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Assistant Settings"; Filename: "{app}\{#AppExe}"; Parameters: "--settings"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon
Name: "{userstartup}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: startup

[Run]
Filename: "{app}\{#AppExe}"; Parameters: "--settings"; Description: "Open settings now"; Flags: postinstall nowait skipifsilent
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: postinstall nowait skipifsilent unchecked
