#requires -Version 5.1
# Build do modo "pronto" com Python embutido (instalador universal).
# Copia o Python completo do runner (com tkinter), instala as dependências dentro dele,
# copia o programa e compila o lançador .exe. Configuração em instalador/embutido.json.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
trap { Write-Host "::error title=build_embutido::$($_.Exception.Message) (linha $($_.InvocationInfo.ScriptLineNumber))"; break }
$raiz = Split-Path -Parent $PSScriptRoot
$inst = Get-Content -Raw -Encoding UTF8 (Join-Path $raiz 'instalador.json') | ConvertFrom-Json
$cfg = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot 'embutido.json') | ConvertFrom-Json
function Opc($nome, $padrao) { if ($cfg.PSObject.Properties.Name -contains $nome) { return $cfg.$nome } return $padrao }
$stem = [IO.Path]::GetFileNameWithoutExtension($inst.executavel)
$dest = Join-Path $raiz ("dist\" + $stem)
$saidaCurta = Opc 'saida' ''
if ($saidaCurta) { $dest = $saidaCurta }  # pasta curta: evita caminho > 260 no Inno quando o nome do repo é longo
if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
New-Item -ItemType Directory -Force -Path $dest | Out-Null

# 1) Python completo
$pyExe = (Get-Command python -ErrorAction Stop).Source
# sys.base_prefix: a instalação real do Python, mesmo quando 'python' no PATH é um venv (gerador local)
$pyHome = (& $pyExe -c "import sys;print(sys.base_prefix)").Trim()
if (!(Test-Path -LiteralPath (Join-Path $pyHome 'python.exe'))) { throw "Python base não encontrado em $pyHome" }
Write-Host "Python de origem: $pyHome"
$pyDest = Join-Path $dest 'python'
& robocopy $pyHome $pyDest /E /NFL /NDL /NJH /NJS /NP /XD __pycache__ test tests idlelib turtledemo Doc /XF *.pyc | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy do Python falhou ($LASTEXITCODE)" }
$py = Join-Path $pyDest 'python.exe'
if (!(Test-Path -LiteralPath $py)) { throw 'python.exe não foi copiado' }

# 2) Dependências dentro do Python embutido
& $py -m pip install --disable-pip-version-check --no-warn-script-location --upgrade pip | Out-Host
foreach ($req in @(Opc 'requirements' @())) {
    if (!$req) { continue }
    $arq = Join-Path $raiz $req
    if (!(Test-Path -LiteralPath $arq)) { throw "requirements ausente: $req" }
    & $py -m pip install --disable-pip-version-check --no-warn-script-location -r $arq | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "pip falhou em $req" }
}
foreach ($pac in @(Opc 'pacotes' @())) {
    if (!$pac) { continue }
    $partes = @($pac -split '\s+' | Where-Object { $_ })
    & $py -m pip install --disable-pip-version-check --no-warn-script-location @partes | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "pip falhou em $pac" }
}

# 2b) Remove do Python o que só serve para compilar (cabeçalhos, cmake, testes)
foreach ($rel in @(Opc 'remover' @())) {
    if (!$rel) { continue }
    $alvoRem = Join-Path $pyDest $rel
    if (Test-Path -LiteralPath $alvoRem) { Remove-Item -LiteralPath $alvoRem -Recurse -Force; Write-Host "removido: $rel" }
}

# 3) Programa
$excluir = @('.git', '.github', '__pycache__', 'node_modules', '.venv', 'venv', 'dist') + @(Opc 'excluir' @() | Where-Object { $_ })
foreach ($item in @($cfg.incluir)) {
    $origem = Join-Path $raiz $item
    if (!(Test-Path -LiteralPath $origem)) { throw "incluir: não existe $item" }
    $alvo = Join-Path $dest $item
    if (Test-Path -LiteralPath $origem -PathType Container) {
        & robocopy $origem $alvo /E /NFL /NDL /NJH /NJS /NP /XD $excluir /XF *.pyc | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "robocopy de $item falhou ($LASTEXITCODE)" }
    } else {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $alvo) | Out-Null
        Copy-Item -LiteralPath $origem -Destination $alvo -Force
    }
}
$entrada = Join-Path $dest $cfg.entrada
if (!(Test-Path -LiteralPath $entrada)) { throw "entrada não copiada: $($cfg.entrada)" }

# 4) Confere a sintaxe da entrada e se as importações principais carregam
& $py -m py_compile $entrada
if ($LASTEXITCODE -ne 0) { throw 'erro de sintaxe na entrada' }
foreach ($mod in @(Opc 'importar' @())) {
    if (!$mod) { continue }
    & $py -c "import $mod"
    if ($LASTEXITCODE -ne 0) { throw "não importa: $mod" }
}

# 4b) Caminhos longos quebram o Inno Setup: avisa e falha cedo
$longos = @(Get-ChildItem -LiteralPath $dest -Recurse -File -Force | Where-Object { $_.FullName.Length - $dest.Length -gt 200 })
if ($longos.Count) { $longos | Select-Object -First 8 | ForEach-Object { Write-Host "::error title=caminho longo::$($_.FullName.Substring($dest.Length))" }; throw "$($longos.Count) arquivos com caminho relativo acima de 200 caracteres" }

$mb = [math]::Round(((Get-ChildItem -LiteralPath $dest -Recurse -File -Force | Measure-Object Length -Sum).Sum)/1MB)
Write-Host "::notice title=tamanho do pacote::$mb MB"

# 5) Lançador
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (!(Test-Path -LiteralPath $csc)) { throw 'csc.exe ausente' }
$alvoTipo = '/target:winexe'
if ((Opc 'janela' $true) -eq $false) { $alvoTipo = '/target:exe' }
$cscArgs = @('/nologo', $alvoTipo, '/platform:x64', '/optimize+', "/out:$(Join-Path $dest $inst.executavel)")
$icone = Opc 'icone' ''
if ($icone) { $cscArgs += "/win32icon:$(Join-Path $raiz $icone)" }
$cscArgs += (Join-Path $PSScriptRoot 'Lancador.cs')
& $csc @cscArgs
if ($LASTEXITCODE -ne 0) { throw "csc falhou ($LASTEXITCODE)" }
$janela = '1'; if ((Opc 'janela' $true) -eq $false) { $janela = '0' }
$linhas = @("nome=$(Opc 'nome_dados' $stem)", "entrada=$($cfg.entrada)", "janela=$janela", "pasta_trabalho=$(Opc 'pasta_trabalho' '')", "argumentos=$(Opc 'argumentos' '')", "modulo=$(Opc 'modulo' '')")
[IO.File]::WriteAllLines((Join-Path $dest 'lancador.cfg'), $linhas, (New-Object Text.UTF8Encoding($false)))
Write-Host "Build embutido pronto em $dest"
