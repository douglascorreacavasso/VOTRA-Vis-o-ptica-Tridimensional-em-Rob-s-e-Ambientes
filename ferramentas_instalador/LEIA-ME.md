# Gerar instalador a partir da pasta

Clique em **GERAR_INSTALADOR.bat** (na raiz do projeto). Ele:

1. Lê o código e a versão **que estão nesta pasta agora** (nada vem de um .exe antigo).
2. Na primeira vez, cria o `instalador.json` sozinho, detectando o tipo do projeto.
3. Monta o programa num ambiente isolado (`_build_instalador\`, não mexe no teu Python).
4. Gera `instalador_gerado\<Nome>-Setup-<versão>.exe` e abre a pasta.

Depois é só executar o instalador gerado. Os dados do programa (pasta do usuário) não são apagados.

## Preparação automática do ambiente
O .bat instala sozinho, sem perguntar, o que faltar para gerar o instalador:
- **Python 3.12** (winget; se não houver winget, baixa do python.org);
- **Inno Setup 6** (winget; senão, baixa do jrsoftware.org);
- **.NET SDK 8**, só se o `instalador.json` tiver `"requisitos": ["dotnet8"]`.

O instalador gerado, ao ser executado em qualquer PC, também prepara o ambiente:
instala o **Microsoft Edge WebView2 Runtime** se faltar. O programa já vai com o Python
embutido, então o PC de destino não precisa de Python.

## instalador.json
| campo | o que é |
|---|---|
| `nome`, `app_id`, `executavel` | identidade do programa (não mude o `app_id` depois de instalar) |
| `versao` ou `versao_arquivo` | versão fixa, ou arquivo do projeto de onde ler (ex.: `VERSION`) |
| `modo` | `python` (programa .py), `web` (index.html), `pronto` (o projeto tem build próprio) |
| `python.entrada` | arquivo .py que abre o programa |
| `python.dados` | pastas a levar junto, `origem;destino` |
| `web.raiz` | pasta onde está o index.html |
| `pronto.comando` / `pronto.pasta_saida` / `pronto.iss` | build próprio, pasta com o .exe e, se houver, o .iss próprio |
| `requisitos` | ferramentas extras para o build (hoje: `dotnet8`) |
| `webview2` | `true` se o programa não abre sem o WebView2 (o instalador para com aviso se não conseguir instalá-lo) |

Se a detecção errar, corrija o `instalador.json` e clique no .bat de novo.
As pastas `instalador_gerado\` e `_build_instalador\` não vão para o GitHub.
