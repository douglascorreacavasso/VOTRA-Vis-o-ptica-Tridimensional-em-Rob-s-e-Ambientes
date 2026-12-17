# -*- coding: utf-8 -*-
"""Gera o script Inno Setup a partir do instalador.json.

  python gerar_iss.py --projeto <pasta> --payload <pasta do programa> --repo dono/repo
                      --saida <pasta do .exe> --iss <arquivo .iss> [--versao X.Y.Z]

--versao sobrescreve a versão do instalador.json (usado no CI para gerar a "versão anterior"
sintética que testa atualização e bloqueio de downgrade).
"""
import argparse
import json
import sys
from pathlib import Path
from string import Template

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import configuracao  # noqa: E402

MODELO = Template(r'''; Gerado por instalador-universal/gerar_iss.py — não editar à mão.
#define AppVersao "$versao"
[Setup]
AppId=$app_id
AppName=$nome
AppVersion={#AppVersao}
AppVerName=$nome {#AppVersao}
VersionInfoVersion={#AppVersao}
AppPublisher=Douglas Correa Cavasso
AppPublisherURL=https://github.com/$repo
AppSupportURL=https://github.com/$repo/issues
AppUpdatesURL=https://github.com/$repo/releases
DefaultDirName={localappdata}\Programs\$pasta
DefaultGroupName=$nome
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UsePreviousAppDir=yes
UsePreviousTasks=yes
DisableDirPage=auto
CloseApplications=yes
RestartApplications=no
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
SetupLogging=yes
UninstallDisplayIcon={app}\$executavel
UninstallDisplayName=$nome
OutputDir=$saida
OutputBaseFilename=$base_saida
$icone_setup
[Languages]
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "autoatualizar"; Description: "Verificar e instalar atualizações automaticamente (diariamente, só com o programa fechado)"; GroupDescription: "Atualizações:"

[Files]
Source: "$payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "$central\atualizador.ps1"; DestDir: "{app}\_atualizador"; Flags: ignoreversion
Source: "$atualizacao_json"; DestDir: "{app}\_atualizador"; DestName: "atualizacao.json"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\$nome"; Filename: "{app}\$executavel"; WorkingDir: "{app}"
Name: "{autoprograms}\$nome - Verificar atualizações"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\_atualizador\atualizador.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\$executavel"
Name: "{autodesktop}\$nome"; Filename: "{app}\$executavel"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\_atualizador\atualizador.ps1"" -Registrar"; Flags: runhidden waituntilterminated; Tasks: autoatualizar
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\_atualizador\atualizador.ps1"" -Remover"; Flags: runhidden waituntilterminated; Tasks: not autoatualizar
Filename: "{app}\$executavel"; Description: "{cm:LaunchProgram,$nome}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\_atualizador\atualizador.ps1"" -Remover"; Flags: runhidden waituntilterminated; RunOnceId: "RemoverTarefaAtualizacao"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_atualizador"

[Code]
const
  ChaveDesinstalar = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\${app_id}_is1';
var
  EhAtualizacao: Boolean;
  VersaoAnterior: String;

function LerParte(var S: String; var Valor: Integer; PrecisaPonto: Boolean): Boolean;
var P, I: Integer; Parte: String;
begin
  P := Pos('.', S); Result := False;
  if PrecisaPonto then begin
    if P < 2 then Exit;
    Parte := Copy(S, 1, P - 1); Delete(S, 1, P);
  end else begin
    if P <> 0 then Exit;
    Parte := S; S := '';
  end;
  if Length(Parte) = 0 then Exit;
  for I := 1 to Length(Parte) do
    if (Parte[I] < '0') or (Parte[I] > '9') then Exit;
  Valor := StrToIntDef(Parte, -1);
  Result := (Valor >= 0) and (Valor <= 9999);
end;

function LerVersao(S: String; var A, B, C: Integer): Boolean;
begin
  Result := LerParte(S, A, True) and LerParte(S, B, True) and LerParte(S, C, False);
end;

function InitializeSetup(): Boolean;
var Atual: String; CA, CB, CC, NA, NB, NC: Integer;
begin
  Result := True;
  if RegQueryStringValue(HKCU, ChaveDesinstalar, 'DisplayVersion', Atual) then begin
    if (not LerVersao(Atual, CA, CB, CC)) or (not LerVersao('{#AppVersao}', NA, NB, NC)) then begin
      Log('Versão instalada desconhecida: ' + Atual + '; nada alterado.');
      if not WizardSilent then MsgBox('Versão instalada desconhecida (' + Atual + '). Nenhuma alteração realizada.', mbError, MB_OK);
      Result := False; Exit;
    end;
    if (CA > NA) or ((CA = NA) and (CB > NB)) or ((CA = NA) and (CB = NB) and (CC > NC)) then begin
      Log('Downgrade bloqueado: ' + Atual + ' > {#AppVersao}.');
      if not WizardSilent then MsgBox('$nome ' + Atual + ' já está instalado (mais novo que {#AppVersao}). Downgrade bloqueado.', mbInformation, MB_OK);
      Result := False; Exit;
    end;
    if (CA = NA) and (CB = NB) and (CC = NC) then begin
      Log('Mesma versão instalada: reparo.');
      if (not WizardSilent) and (MsgBox('$nome ' + Atual + ' já está instalado. Reinstalar mesmo assim (reparar)?', mbConfirmation, MB_YESNO) = IDNO) then begin
        Result := False; Exit;
      end;
    end;
    EhAtualizacao := True; VersaoAnterior := Atual;
    Log('Instalação existente ' + Atual + ': atualização na mesma pasta, sem perguntas.');
  end;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := EhAtualizacao and ((PageID = wpWelcome) or (PageID = wpSelectDir) or (PageID = wpSelectProgramGroup) or (PageID = wpSelectTasks) or (PageID = wpReady));
end;

const
  WebView2Cliente = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

function WebView2Instalado(): Boolean;
var V: String;
begin
  Result :=
    (RegQueryStringValue(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\' + WebView2Cliente, 'pv', V) and (V <> '') and (V <> '0.0.0.0')) or
    (RegQueryStringValue(HKLM, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + WebView2Cliente, 'pv', V) and (V <> '') and (V <> '0.0.0.0')) or
    (RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\' + WebView2Cliente, 'pv', V) and (V <> '') and (V <> '0.0.0.0'));
end;

{ Prepara o ambiente do computador: instala o WebView2 Runtime se faltar. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var Codigo: Integer;
begin
  Result := '';
  if WebView2Instalado() then Exit;
  try
    DownloadTemporaryFile('https://go.microsoft.com/fwlink/p/?LinkId=2124703', 'MicrosoftEdgeWebview2Setup.exe', '', nil);
    if not Exec(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'), '/silent /install', '', SW_HIDE, ewWaitUntilTerminated, Codigo) then
      Log('WebView2: falha ao executar o instalador');
  except
    Log('WebView2: download falhou: ' + GetExceptionMessage);
  end;
  if (not WebView2Instalado()) and $webview2_obrigatorio then
    Result := 'Nao foi possivel instalar o Microsoft Edge WebView2 Runtime, necessario para este programa. Verifique a internet e tente de novo.';
end;

procedure InitializeWizard();
begin
  if EhAtualizacao then WizardForm.Caption := 'Atualizar $nome ' + VersaoAnterior + ' para {#AppVersao}';
end;
''')


def gerar(projeto, payload, repo, saida, iss, versao=None):
    cfg = configuracao.carregar(Path(projeto) / "instalador.json")
    if versao:
        if not configuracao.RE_VERSAO.match(versao):
            raise SystemExit("--versao inválida")
        cfg["versao"] = versao
    if not repo or repo.count("/") != 1:
        raise SystemExit("--repo precisa ser dono/repositorio")
    payload = Path(payload).resolve()
    if not (payload / cfg["executavel"]).is_file():
        raise SystemExit(f"Payload sem {cfg['executavel']}: {payload}")
    iss = Path(iss).resolve()
    iss.parent.mkdir(parents=True, exist_ok=True)
    atualizacao = iss.with_name(iss.stem + "-atualizacao.json")
    atualizacao.write_text(json.dumps({
        "app_id": cfg["app_id"], "nome": cfg["nome"], "pasta": cfg["pasta"], "versao": cfg["versao"],
        "repo": repo, "instalador": cfg["instalador"], "executavel": cfg["executavel"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    icone = (Path(projeto) / cfg["icone"]).resolve() if cfg["icone"] else None
    texto = MODELO.substitute(
        versao=cfg["versao"], app_id=cfg["app_id"], nome=cfg["nome"], pasta=cfg["pasta"], repo=repo,
        executavel=cfg["executavel"], saida=str(Path(saida).resolve()),
        base_saida=Path(cfg["instalador"]).stem if not versao else f"anterior-{versao}",
        icone_setup=f"SetupIconFile={icone}" if icone and icone.is_file() else "",
        payload=str(payload), central=str(AQUI), atualizacao_json=str(atualizacao),
        webview2_obrigatorio="True" if cfg.get("webview2") else "False",
    )
    # Inno Setup 6 lê .iss UTF-8 com BOM (acentos corretos nas mensagens).
    iss.write_text(texto, encoding="utf-8-sig", newline="\r\n")
    return iss


def main():
    ap = argparse.ArgumentParser()
    for nome in ("projeto", "payload", "repo", "saida", "iss"):
        ap.add_argument("--" + nome, required=True)
    ap.add_argument("--versao")
    a = ap.parse_args()
    print(gerar(a.projeto, a.payload, a.repo, a.saida, a.iss, a.versao))


if __name__ == "__main__":
    main()
