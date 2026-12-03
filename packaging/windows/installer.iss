; Inno Setup 6. Built by build-windows.ps1 with /DAppVersion /DStageDir.
; Binaries go to Program Files; everything writable lives in %ProgramData%\PythonAPIServer, which
; the installer never deletes: upgrades and (by default) uninstall keep config, secrets, models, data.
#ifndef AppVersion
#define AppVersion "0.0.0"
#endif
#define AppName "Python API Server"

[Setup]
AppId={{6B0F2C3A-5D1E-4C57-9A6B-7A0E5E3F1A11}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=PT Sinergi Abadi Sentosa
DefaultDirName={autopf}\PythonAPIServer
DefaultGroupName={#AppName}
OutputBaseFilename=Python-API-Server-Setup-x64
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
PrivilegesRequired=admin
CloseApplications=yes
RestartApplications=no
UninstallDisplayName={#AppName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "Create a &desktop shortcut"; Flags: unchecked
Name: autostart; Description: "Start the Control Panel (minimised to the tray) when I sign in"; Flags: unchecked
Name: winservices; Description: "Install the API services as Windows services (run without sign-in, start with Windows)"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
Name: "{commonappdata}\PythonAPIServer"; Permissions: users-modify

[Icons]
Name: "{group}\{#AppName} Control Panel"; Filename: "{app}\ControlPanel.exe"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\ControlPanel.exe"; Tasks: desktopicon
Name: "{commonstartup}\{#AppName}"; Filename: "{app}\ControlPanel.exe"; Parameters: "--minimized"; Tasks: autostart

[Run]
Filename: "{app}\ControlPanel.exe"; Parameters: "--install-services"; StatusMsg: "Installing Windows services..."; Flags: runhidden waituntilterminated; Tasks: winservices
Filename: "{app}\ControlPanel.exe"; Description: "Open the Control Panel"; Flags: postinstall nowait skipifsilent

[UninstallRun]
; Only services this panel generated are removed (the panel refuses any other).
Filename: "{app}\ControlPanel.exe"; Parameters: "--uninstall-services"; Flags: runhidden waituntilterminated; RunOnceId: "RemoveServices"

[Code]
function VcRuntimeInstalled: Boolean;
var Installed: Cardinal;
begin
  Result := RegQueryDWordValue(HKLM64, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'Installed', Installed) and (Installed = 1);
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  if not VcRuntimeInstalled then
  begin
    MsgBox('The Microsoft Visual C++ 2015-2022 Redistributable (x64) is required but was not found.' + #13#10 +
           'Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and run this setup again.', mbError, MB_OK);
    Result := False;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and (not UninstallSilent) then
    if MsgBox('Also delete your configuration, API keys, models, logs and data in ' + ExpandConstant('{commonappdata}\PythonAPIServer') + '?' + #13#10 + 'Choose No to keep them (default).', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(ExpandConstant('{commonappdata}\PythonAPIServer'), True, True, True);
end;
