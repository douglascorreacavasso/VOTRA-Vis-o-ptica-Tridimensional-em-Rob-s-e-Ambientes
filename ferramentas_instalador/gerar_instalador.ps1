﻿# Gera um instalador Windows a partir do que está NESTA pasta do projeto, agora.
# Chamado por GERAR_INSTALADOR.bat. Prepara o ambiente sozinho: instala o que faltar
# (Python 3.12, Inno Setup 6 e, se o projeto pedir, .NET SDK 8) sem perguntar.
# Nada vem de um .exe antigo: o instalador sempre reflete o código e a versão da pasta.
$SemAbrirPasta = [bool]($args -contains '-SemAbrirPasta')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Ferramentas = $PSScriptRoot
$Projeto = (Resolve-Path (Join-Path $Ferramentas '..')).Path
$Saida = Join-Path $Projeto 'instalador_gerado'
$Build = Join-Path $Projeto '_build_instalador'
New-Item -ItemType Directory -Force -Path $Saida, $Build | Out-Null
$Carimbo = Get-Date -Format 'yyyyMMdd_HHmmss'
$Log = Join-Path $Saida "log_$Carimbo.txt"
Start-Transcript -Path $Log -Force | Out-Null

function Etapa([string]$Texto) { Write-Host ''; Write-Host "==> $Texto" -ForegroundColor Cyan }
function Parar-Log { try { Stop-Transcript | Out-Null } catch { } }
function Falha([string]$Texto) { Write-Host ''; Write-Host "ERRO: $Texto" -ForegroundColor Red; Write-Host "Log completo: $Log"; Parar-Log; exit 1 }
function Conferir([string]$Etapa) { if ($LASTEXITCODE -ne 0) { Falha "$Etapa falhou (código $LASTEXITCODE)." } }

function Atualizar-Path {
    $m = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $u = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:PATH = "$m;$u;$env:PATH"
}

function Instalar-Winget([string]$Id, [string]$Extra = '') {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { return $false }
    Write-Host "Instalando $Id pelo winget..."
    $argumentos = @('install', '-e', '--id', $Id, '--silent', '--accept-source-agreements', '--accept-package-agreements', '--disable-interactivity')
    if ($Extra) { $argumentos += @('--override', $Extra) }
    & winget @argumentos
    Atualizar-Path
    return $true
}

function Baixar([string]$Url, [string]$Arquivo) {
    $destino = Join-Path $Build $Arquivo
    Write-Host "Baixando $Url"
    Invoke-WebRequest -Uri $Url -OutFile $destino -UseBasicParsing
    return $destino
}

# ---------- Python
function Achar-Python {
    foreach ($v in @('-3.12', '-3.13', '-3.11')) {
        try { $exe = & py $v -c 'import sys;print(sys.executable)' 2>$null; if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() } } catch { }
    }
    foreach ($c in @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe", "$env:ProgramFiles\Python312\python.exe", "$env:ProgramFiles\Python313\python.exe")) {
        if (Test-Path $c) { return $c }
    }
    return $null
}
function Garantir-Python {
    $p = Achar-Python
    if ($p) { return $p }
    Write-Host 'Python 3.12 não encontrado: instalando automaticamente.' -ForegroundColor Yellow
    Instalar-Winget 'Python.Python.3.12' | Out-Null
    $p = Achar-Python
    if ($p) { return $p }
    $inst = Baixar 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' 'python-3.12.10-amd64.exe'
    $proc = Start-Process -FilePath $inst -ArgumentList '/quiet', 'InstallAllUsers=0', 'PrependPath=1', 'Include_launcher=1', 'Include_test=0' -Wait -PassThru
    Atualizar-Path
    $p = Achar-Python
    if (-not $p) { Falha "Não consegui instalar o Python 3.12 automaticamente (código $($proc.ExitCode))." }
    return $p
}

# ---------- Inno Setup
function Achar-Iscc {
    return @("${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") |
        Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}
function Garantir-Iscc {
    $i = Achar-Iscc
    if ($i) { return $i }
    Write-Host 'Inno Setup 6 não encontrado: instalando automaticamente.' -ForegroundColor Yellow
    Instalar-Winget 'JRSoftware.InnoSetup' | Out-Null
    $i = Achar-Iscc
    if ($i) { return $i }
    $inst = Baixar 'https://jrsoftware.org/download.php/is.exe' 'innosetup.exe'
    $proc = Start-Process -FilePath $inst -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CURRENTUSER' -Wait -PassThru
    $i = Achar-Iscc
    if (-not $i) { Falha "Não consegui instalar o Inno Setup 6 automaticamente (código $($proc.ExitCode))." }
    return $i
}

# ---------- .NET SDK 8 (só quando o projeto declara "requisitos": ["dotnet8"])
function Tem-Dotnet8 {
    $d = Get-Command dotnet -ErrorAction SilentlyContinue
    if (-not $d) { return $false }
    $sdks = (& dotnet --list-sdks 2>$null) -join "`n"
    return ($sdks -match '(^|\n)(8|9|1\d)\.')
}
function Garantir-Dotnet8 {
    if (Tem-Dotnet8) { return }
    Write-Host '.NET SDK 8 não encontrado: instalando automaticamente.' -ForegroundColor Yellow
    Instalar-Winget 'Microsoft.DotNet.SDK.8' | Out-Null
    $env:PATH = "$env:ProgramFiles\dotnet;$env:PATH"
    if (Tem-Dotnet8) { return }
    $script = Baixar 'https://dot.net/v1/dotnet-install.ps1' 'dotnet-install.ps1'
    $dir = Join-Path $env:LOCALAPPDATA 'Microsoft\dotnet'
    & powershell -NoProfile -ExecutionPolicy Bypass -File $script -Channel 8.0 -InstallDir $dir
    $env:PATH = "$dir;$env:PATH"; $env:DOTNET_ROOT = $dir
    [Environment]::SetEnvironmentVariable('Path', "$dir;" + [Environment]::GetEnvironmentVariable('Path', 'User'), 'User')
    if (-not (Tem-Dotnet8)) { Falha 'Não consegui instalar o .NET SDK 8 automaticamente.' }
}

try {
    Etapa "Projeto: $Projeto"

    Etapa 'Preparando o ambiente: Python'
    $Python = Garantir-Python
    Write-Host "Python: $Python"

    $Config = Join-Path $Projeto 'instalador.json'
    if (-not (Test-Path $Config)) {
        Etapa 'Primeira vez neste projeto: detectando como ele roda'
        & $Python (Join-Path $Ferramentas 'detectar.py') $Projeto
        if ($LASTEXITCODE -eq 3) { Falha 'Não consegui detectar o tipo do projeto. Veja ferramentas_instalador\LEIA-ME.md.' }
        Conferir 'Detecção'
    }
    Etapa 'Lendo instalador.json'
    $CfgCompleta = Join-Path $Build 'config.json'
    & $Python (Join-Path $Ferramentas 'configuracao.py') $Config --salvar $CfgCompleta
    Conferir 'Validação do instalador.json'
    $Cfg = Get-Content $CfgCompleta -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Host ("{0} · versão {1} · modo {2}" -f $Cfg.nome, $Cfg.versao, $Cfg.modo) -ForegroundColor Green

    Etapa 'Preparando o ambiente: Inno Setup'
    $Iscc = Garantir-Iscc
    Write-Host "Inno Setup: $Iscc"

    if (@($Cfg.requisitos) -contains 'dotnet8') {
        Etapa 'Preparando o ambiente: .NET SDK 8'
        Garantir-Dotnet8
        Write-Host '.NET SDK 8: ok'
    }

    Etapa 'Preparando o ambiente: Python isolado do build'
    $Venv = Join-Path $Build 'venv'
    $VenvPy = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path $VenvPy)) { & $Python -m venv $Venv; Conferir 'Criação do ambiente' }
    & $VenvPy -m pip install --disable-pip-version-check -q --upgrade pip
    Conferir 'Atualização do pip'
    $env:PATH = (Join-Path $Venv 'Scripts') + ';' + $env:PATH
    $env:PYTHONUNBUFFERED = '1'

    Etapa 'Montando o programa (pode demorar alguns minutos na primeira vez)'
    $Pacote = Join-Path $Build 'pacote'
    if (Test-Path $Pacote) { Remove-Item $Pacote -Recurse -Force }
    & $VenvPy (Join-Path $Ferramentas 'construir.py') --projeto $Projeto --saida $Pacote | Tee-Object -Variable saidaConstruir
    Conferir 'Montagem do programa'
    $Payload = ($saidaConstruir | Where-Object { $_ -like 'PAYLOAD=*' } | Select-Object -Last 1) -replace '^PAYLOAD=', ''
    if (-not $Payload) { Falha 'Montagem não informou a pasta do programa.' }

    Etapa 'Gerando o instalador'
    $NomeSaida = "{0}-Setup-{1}" -f $Cfg.pasta, $Cfg.versao
    $Alvo = Join-Path $Saida "$NomeSaida.exe"
    if (Test-Path $Alvo) {
        try { $fs = [IO.File]::Open($Alvo, 'Open', 'ReadWrite', 'None'); $fs.Close() }
        catch { $NomeSaida = "$NomeSaida-$Carimbo"; Write-Host "O instalador anterior está aberto/em uso; o novo sai como $NomeSaida.exe" -ForegroundColor Yellow }
    }
    $IssProprio = ''
    if ($Cfg.modo -eq 'pronto' -and $Cfg.pronto.iss) { $IssProprio = Join-Path $Projeto $Cfg.pronto.iss }
    if ($IssProprio) {
        & $Iscc "/DPackageVersion=$($Cfg.versao)" "/DOutputFile=$NomeSaida" "/O$Saida" $IssProprio
        Conferir 'Inno Setup'
    } else {
        $Repo = 'local/' + $Cfg.pasta
        try {
            $url = (& git -C $Projeto remote get-url origin 2>$null)
            if ($url -match 'github\.com[:/]([^/]+)/([^/]+?)(\.git)?$') { $Repo = "$($Matches[1])/$($Matches[2])" }
        } catch { }
        $Iss = Join-Path $Build 'instalador.iss'
        & $VenvPy (Join-Path $Ferramentas 'gerar_iss.py') --projeto $Projeto --payload $Payload --repo $Repo --saida $Saida --iss $Iss
        Conferir 'Geração do script do instalador'
        & $Iscc "/F$NomeSaida" $Iss
        Conferir 'Inno Setup'
    }
    $Exe = Join-Path $Saida "$NomeSaida.exe"
    if (-not (Test-Path $Exe)) { Falha "Instalador não encontrado em $Exe" }
    $Hash = (Get-FileHash $Exe -Algorithm SHA256).Hash
    Set-Content -Path (Join-Path $Saida "$NomeSaida.sha256.txt") -Value "$Hash  $NomeSaida.exe" -Encoding ASCII

    Etapa 'PRONTO'
    Write-Host "Instalador: $Exe" -ForegroundColor Green
    Write-Host "Versão: $($Cfg.versao)  ·  SHA256: $Hash"
    Write-Host 'Ao executar, o instalador prepara o que faltar no PC (ex.: WebView2) e mantém os dados do programa.'
    Parar-Log
    if (-not $SemAbrirPasta) { Start-Process explorer.exe "/select,`"$Exe`"" }
    exit 0
} catch {
    Falha $_.Exception.Message
}
