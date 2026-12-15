# VOTRA — Visão Óptica Tridimensional em Robôs e Ambientes
**V0.4.0 — varredura ampliada, diagnóstico óptico e par USB experimental.** Autor: Douglas Corrêa Cavasso.

Visão computacional do ambiente físico, não da tela. Reconhecimento de objetos próximos e distantes, posição, profundidade, movimento e relações espaciais, com abstenção quando não há evidência. VOTRA é independente de OTA e OCROTA, com código dos motores preservado (ORIGEM.md).

## Instalação e execução
Python 3.11 recomendado. Windows: executar instalar.bat, depois iniciar.bat. Linux/macOS: sh instalar.sh; sh iniciar.sh. São scripts, não instaladores empacotados. A primeira execução baixa os pesos DETR e Depth Anything V2; as próximas podem operar offline via comando Python sem --download-models. CUDA é usada apenas quando o PyTorch instalado a detecta; a instalação de CUDA depende da máquina.

    python -m votra --source 0 --download-models
    python -m votra --source 1 --tiles
    python -m votra --source video.mp4 --headless --max-frames 30 --export-every 10
    python -m votra --source rtsp://CAMERA/STREAM
    python -m votra --source stereo.mp4 --mode stereo-sbs --intrinsics 700 700 320 240 --baseline-m 0.12

Use o Python do ambiente virtual. O exemplo estéreo tem números ilustrativos: substitua pela calibração real da metade esquerda de um stream sincronizado e retificado. Não use duas câmeras quaisquer sem calibração. O modo rgb detecta sem profundidade. Q/Esc encerra, S exporta antes/depois, mapa de profundidade, JSON e PLY quando há profundidade métrica. Nenhum quadro é salvo automaticamente sem --export-every ou S. Não compartilhe URLs com credenciais.

## Motor inicial
- USB, arquivo e streams de rede que o backend OpenCV instalado consiga decodificar.
- DETR com classes pré-treinadas; varredura opcional em blocos sobrepostos para objetos pequenos. Não identifica todas as categorias do mundo nem inventa rótulos para objetos não detectados.
- Profundidade monocular relativa OTA; estéreo OCROTA com verificação esquerda-direita e escala calibrada.
- Distância Z óptica estimada em superfície central da caixa, não distância exata do objeto inteiro. Dispersão e cobertura insuficientes retornam desconhecido. Sem metros no modo monocular.
- IDs temporários e relações espaciais OTA. Relações de oclusão são hipóteses; proximidade de centros não comprova contato. Métrica de movimento só com câmera fixa explicitamente indicada.
- Processamento sequencial, sem garantia de FPS em hardware desconhecido. Não há identificação biométrica, gravação automática padrão nem acionamento de robôs.

## Próximos marcos
Calibrador, suporte a pares independentes sincronizados, RGB-D/ToF/LiDAR, ONVIF e SDKs específicos; segmentação por instância e reconhecimento aberto, pose e mapa persistente, fusão multicâmera, oclusões e interações verificadas, interface desktop e instaladores. Validar erros em distâncias medidas (1/3/5/10 m e conforme alcance óptico), diferentes lentes, luz e movimento. A V0.1 não tem medições reais de precisão, compatibilidade universal ou benchmark de hardware. Testes sintéticos: python -m unittest discover -s tests -v.

Contato: perfil GitHub do autor. O index é somente vitrine, não solicita acesso à câmera.

## Continuidade — base temporal de rastreamento
Arquivos locais usam índice de quadro dividido pelo FPS nominal, independentemente da latência de inferência. Com FPS inválido, a associação usa índices de quadro e não exporta velocidades por segundo. Câmeras/streams usam relógio monotônico no retorno da captura (aproximado, sujeito a buffer e processamento). O JSON identifica tracking_timestamp, tracking_time_source, tracking_time_unit e velocity_time_basis; timestamp_monotonic_s conserva o instante local do retorno. FPS nominal não substitui PTS em vídeo de taxa variável; velocidades permanecem aproximadas, não homologadas. Testes: python -m unittest discover -s tests -v.


## V0.2 — calibração óptica verificável
Fotografe um tabuleiro com as duas câmeras fixadas rigidamente, usando a mesma resolução, foco e zoom da captura final. Mínimo 12 pares simultâneos e nítidos com nomes iguais nas duas pastas, variando posição, distância e inclinação. Informe o número de cantos internos e o tamanho real de um quadrado em metros (exemplo ilustrativo):
    
    python -m votra.calibration --left fotos/esq --right fotos/dir --cols 9 --rows 6 --square-m 0.025 --out calibracao.json
    python -m votra --source stereo.mp4 --mode stereo-sbs --stereo-profile calibracao.json

O perfil registra intrínsecos, distorção, retificação, projeções, RMS e erro epipolar em pares reservados. O motor rejeita resolução incompatível, calibração vertical/invertida, bordas inválidas e perfis misturados com parâmetros manuais. O teste epipolar não comprova exatidão em metros: valide distâncias reais separadamente e recalibre após mover lentes ou câmeras. A entrada ao vivo ainda exige um stream lado a lado sincronizado; não há sincronização automática de câmeras independentes. O rastreador não associa classes conhecidas incompatíveis (pode fragmentar IDs quando o modelo muda a classe).


## V0.3 — separar objeto e fundo, medir superfícies e conservar histórico
    python -m votra --source 0 --segment --tiles
    python -m votra --source stereo.mp4 --mode stereo-sbs --stereo-profile calibracao.json --segment

O modo opcional --segment tenta separar a silhueta dentro da caixa do detector com GrabCut e rejeita máscaras pequenas, fragmentadas ou com contraste insuficiente. O contorno ciano é uma hipótese baseada em aparência, não uma máscara semântica validada. Quando não há máscara útil, preserva a amostragem central e registra o motivo. Com profundidade calibrada, o JSON distingue Z óptico (distance_m), norma do centro de superfície (range_m) e extensão visível robusta (visible_extent_xyz_m, somente para máscara candidata); não são dimensões totais nem volume do objeto. Sem calibração, não há medidas em metros. O modo segmentado aumenta custo; não foi medido FPS real.

A memória de sessão registra últimas caixas observadas e eventos de desaparecimento/reobservação do mesmo ID temporário. Retém até 30 quadros sem observação e 256 entradas; a posição atual de um item ausente é nula. Não prova oclusão nem identidade após perda do ID, não é mapa global e não salva imagens adicionais. O histórico vai no JSON apenas quando o usuário exporta. Testes usam máscaras e dados sintéticos; ainda é necessário avaliar objetos reais e pequenos, iluminação, texturas, distância e latência.

## Continuidade — pacotes de evidência verificáveis
Os comandos S e --export-every continuam exportando os mesmos arquivos, agora em uma pasta temporária local que só recebe o nome final após escrita completa e criação de manifesto.json (tamanho e SHA-256 por arquivo). Falhas de gravação não publicam pacote parcial; uma interrupção abrupta do processo pode deixar uma pasta oculta .votra-incomplete-* que não é um resultado aprovado. Não há sincronização em nuvem nem exclusão de pacotes anteriores. Verifique um pacote com python -m votra.export_bundle resultados/ID. Código de saída 0 confirma integridade local dos arquivos, não exatidão de medidas, autenticidade, assinatura ou proteção contra adulteração coordenada do manifesto. O formato JSON/PLY anterior permanece; manifesto é aditivo.


## V0.4 — Varredura óptica ampliada
    python -m votra --source 0 --tiles --tile-grid 3 --threshold 0.65

Grades 2/3/4: 4/9/16 recortes sobrepostos além da imagem inteira. Registra origem das detecções, evita duplicatas de caixas cortadas nas bordas internas, inclui tamanho aparente, ângulo quando há intrínsecos, exposição, contraste, nitidez heurística e tempos internos do motor. Mais recortes custam mais inferências e não recuperam detalhe inexistente. Os indicadores não são probabilidades calibradas nem FPS de ponta a ponta. No estéreo, stereo_sensitivity_m_per_half_px é a sensibilidade teórica da profundidade a 0,5 pixel de erro, não intervalo de confiança ou precisão real. A validação em câmeras físicas continua necessária.


## V0.4 — Duas câmeras USB
    python -m votra --source 0 --right-camera 1 --mode stereo-sbs --stereo-profile calibracao.json --static-pair

Com duas USB distintas, exige calibração compatível e cena estática; captura usa grab/retrieve e rejeita pares cujo intervalo de retorno de grab excede a tolerância (30 ms padrão, ajustável via --max-pair-gap-ms). Isso NÃO mede diferença de exposição nem garante sincronização; não usar para objetos em movimento ou controle de robôs. Não reutiliza quadros e interrompe após 30 rejeições consecutivas. Velocidades são desabilitadas no modo de par USB. O perfil deve corresponder exatamente às resoluções, lentes e posição física das duas câmeras. A indicação de cena estática é declarada pelo usuário, não detectada automaticamente. Testar câmeras físicas, calibração e alcance antes de confiar nas distâncias. Para vídeo sincronizado de hardware, continua disponível o modo lado a lado original.

## Candidato PTSA — diagnóstico de movimento dominante
Opção --motion-check usa rastreamento óptico bidirecional e ajuste afim robusto, com distribuição espacial mínima; sem evidência retorna unknown. Se --fixed-camera também estiver ativado, o diagnóstico bloqueia exportação de velocidades métricas quando a imagem não apresenta baixo movimento dominante. Não prova que a câmera está fixa: objeto dominante, paralaxe, corte e desfoque podem confundir. Não é SLAM nem pose 3D. Teste: python -m unittest discover -s tests -p test_motion_check.py -v, com 100 translações e pares idênticos sintéticos. Homologação física pendente.

Quando o diagnóstico de movimento bloqueia velocidades, o histórico métrico do rastreador também é invalidado: a próxima observação não calcula velocidade a partir da posição antiga. IDs e rastreamento visual são preservados. Teste de regressão cobre a retomada após invalidação. O modo ainda não comprova imobilidade física.

## Candidato PTSA rodada 3 — pose relativa métrica
`--relative-pose-static-scene` ativa o motor ORB/PnP do OTA em quadros adjacentes estéreo calibrados e retificados, com declaração explícita de cena estática e verificação de profundidade atual. Rejeita pares com baixa cobertura, evidência insuficiente, lacuna de quadros, calibração alterada ou profundidade inconsistente. Exporta referência e transformação candidata em relative_pose. Não concatena poses, não constrói mapa global, não é SLAM, não prova imobilidade dos objetos. Incompatível com par USB não sincronizado e --fixed-camera. Testes usam imagens renderizadas e profundidades analíticas; validação física em cenas com paralaxe e movimento real permanece necessária.

Bancada neural separada: `PYTHONPATH=. python tests/neural_smoke.py` baixa explicitamente DETR e Depth Anything V2 públicos, executa pipeline em fotografia pública empacotada, exige detecção da classe pessoa e ausência de metros em modo relativo. Gera neural-smoke.json. Não é benchmark de detecção generalizada, identidade ou distância física. Depende de rede e pesos externos.

## Rodada 5 — mapa local persistente
Opção `--map-out nova-pasta` junto a `--relative-pose-static-scene` salva, ao encerrar normalmente, mapa colorido em coordenadas da primeira câmera, PLY de observações, PLY de apoio multiquadro, checkpoint NPZ e trajetória JSON. Reaproveita SceneFusion e SpatialMemory do OTA (a6b10695f9444786974fb4226a6f607400f9e97f). Limites padrão: 300 quadros, 250 mil voxels, voxel 5 cm, stride 4. Interrompe definitivamente a fusão na primeira pose rejeitada, lacuna ou limite, sem reancorar e sem inventar posição; conserva observações anteriores. Não é SLAM, não corrige deriva, não retoma captura a partir do checkpoint; apenas recuperação de dados para consulta. Cena estática é declaração do operador, não máscara de objetos comprovada. Gravação do mapa é explícita; contém geometria e cores, pode ser sensível. Não indicado para navegação ou controle robótico. Testes de encadeamento, limites e restauração exata.

Rodada 6: mapa local também interrompe em mudança de resolução ou intrínsecos. Teste integrado executa ORB/PnP real em sequência renderizada de três quadros com profundidade conhecida e mede translação acumulada, suporte multiquadro e rejeição de quadro sem textura. Não é teste de deriva física.

## Rodada 7 — diagnóstico de revisita espacial
`--revisit-check` junto a `--map-out` verifica até três quadros-chave anteriores (12 em memória, a cada 10 quadros, separação mínima 30), com ORB/PnP e consistência métrica. Informa resíduo de translação/rotação entre trajetória e pose alternativa; guarda candidatos em mapa.json. Não corrige mapa, não relocaliza após interrupção, não é fechamento de ciclo SLAM. Limite de resolução 1920x1080 para quadros-chave. Testes com retorno renderizado, deriva injetada e quadros sem textura.

## Rodada 8 — relocalização candidata após perda de pose
`--relocalization-check` exige `--revisit-check` e `--map-out`. Após interrupção da cadeia, compara quadro a cada 10 frames com referências retidas; exige duas ou mais poses métricas verificadas e concordância de todas as aceitas (0,12 m / 5 graus). Registra até 30 diagnósticos no mapa.json. Não retoma fusão, não corrige trajetória, não certifica localização. Testes reais ORB/PnP com duas imagens renderizadas, referências conflitantes e ausência de textura. Repetição visual e deriva compartilhada ainda podem gerar falso candidato.

## Rodada 9 — correção candidata de deriva translacional offline
`python -m votra.pose_graph mapa-novo/mapa.json --out correcao.json` usa trajetória consecutiva e diagnósticos de revisita, ancora a primeira pose, mantém rotações fixas e otimiza translações por mínimos quadrados. Rejeita loops de baixo suporte, discrepância angular >5°, deslocamento excessivo, degradação de resíduos ou mudança excessiva da odometria. Gera trajetória candidata separada com métricas antes/depois; não modifica PLY/NPZ originais, requer nova fusão de observações para corrigir geometria. Não é SLAM completo, não comprova acurácia física. Testes de 50 trajetórias analíticas com deriva injetada, conflito, lacunas e ausência de loops.

## Rodada 10 — seis prioridades comuns
Núcleo vision_common idêntico nos três projetos: rede MLP supervisionada local de materiais, treino explícito com exemplos próprios ou atributos verificados dos três projetos, cobertura azimutal de poses e análise exata por blocos de diferenças de pixels 4K/8K (CPU ou CUDA explícito). `python -m votra --source video.mp4 --mode rgb --material-model materiais.json` integra candidatos de aparência à descrição de objetos, sem alterar geometria ou rastreamento. Veja `python -m vision_common.material --help`, `python -m vision_common.experience --help`, `python -m vision_common.coverage --help`, `python -m vision_common.hires --backend cpu --out benchmark.json`. Cobertura de vistas não mede superfície completa; CUDA requer hardware. Desktop candidato local: `python vision_install.py --dest "VOTRA local" --profile full`; CPU inclui ferramentas leves, full inclui dependências neurais (pesos baixados somente sob comando). Consulte USO-VISION-DESKTOP.md. Não é pacote nativo assinado nem homologação robótica.

Reconstrução orbital registrada: `python -m vision_common.orbit vistas.json --out orbita --voxel-m 0.05 --step 2`. Manifesto: units=m, depth_kind=optical_z_m, static_scene_declared=true, target_xyz_m=[X,Y,Z], views com id, rgb, depth (NPY Z métrico), intrinsics, world_from_camera e mask tri-state opcional. Exporta PLY observado/multivista, NPZ e cobertura azimutal. Teste de 36 vistas analíticas de esfera; não comprova superfícies invisíveis nem pose física. O menu desktop inclui a ferramenta.

## Pacotes nativos CPU candidatos comprovados
[Windows (ZIP com instalador EXE)](https://github.com/douglascorreacavasso/VOTRA-Vis-o-ptica-Tridimensional-em-Rob-s-e-Ambientes/actions/runs/49628483082/artifacts/16920024362) · [Linux (ZIP com instalador .run)](https://github.com/douglascorreacavasso/VOTRA-Vis-o-ptica-Tridimensional-em-Rob-s-e-Ambientes/actions/runs/49628483082/artifacts/16919579799) · [Perfis fonte](https://github.com/douglascorreacavasso/VOTRA-Vis-o-ptica-Tridimensional-em-Rob-s-e-Ambientes/actions/runs/49628482871) · [Evidências de instalação](https://github.com/douglascorreacavasso/VOTRA-Vis-o-ptica-Tridimensional-em-Rob-s-e-Ambientes/actions/runs/49628483082). Aprovação de instalação, GUI, roteamento de ajuda, 4K/8K em CPU e desinstalação no executável real. Sem assinatura; macOS final em fila; perfil full e CUDA ainda não homologados. Candidato CPU separado da versão existente; captura ao vivo/DETR exige perfil full. Links temporários de artefatos do GitHub Actions.

## Mineração de vídeos e fotos — Aula ilustrada
Botão **Processar vídeos e fotos** no desktop: adicione grupos de arquivos e pastas, escolha destino, idioma, modelo e autorização de download. Salva por arquivo dados.json, transcricao.txt, aula.docx, aula.md, fotos originais, quadros, setas e recortes visuais candidatos. PTS de vídeo, transcrição local faster-whisper por palavras, OCR Tesseract por+eng, manifesto de lote e SHA-256. Setas indicam pixels alterados; não comprovam cliques. Sem limite fixo de arquivos, até 8K por quadro, sujeito a recursos. CLI: `python -m vision_common.media_mining pasta video.mp4 foto.png --out mineracao --language pt --download-model --consent`. Reconhecimento de infogramas é candidato visual, não semântica universal.

### Rodada 12 — painel visual da mineração
Interface escura com acento por projeto, miniatura de foto/vídeo na seleção, contagem de itens, CPU/CUDA explícito, progresso real por quantidade de arquivos finalizados, etapa atual, última evidência e trecho de OCR/fala, botão Abrir resultados. A porcentagem não mede tempo restante. O progress.json é atualizado atomicamente; a captura estabilizada usa PTS da primeira amostra estável e registra separadamente o instante de confirmação. Indicadores ASR de probabilidade e revisão humana, não acurácia. As prévias são amostras, não reprodução em tempo real.

### Rodada 13 — identidade própria e documento A4
OTA Observation Studio (azul/ciano, navegação à esquerda); OCROTA Optical Lab (verde e âmbar, bancada horizontal); VOTRA Spatial Command (roxo e dourado, controle à direita). Símbolos geométricos próprios, cabeçalho e painel com funções existentes. Documento Word padronizado A4: título, metadados, cronologia, figuras e recortes com legenda, avisos de qualidade e paginação. Marca do projeto aplicada no desktop e DOCX. Instalador candidato Windows 0.3.0 com ícone próprio; pipelines nativos recompilam quando identidade ou relatório mudam. Não substitui o perfil full nem versões estáveis.

## Rodada 14 — análise estrutural, fotométrica e profundidade
`python -m vision_common.structure imagem.png --out estrutura` separa bordas cromáticas, intensidade ambígua, baixa luminosidade e geometria suportada por profundidade. --reference referencia.png --static-scene para referência alinhada sob outra iluminação; --mask mascara.png; --depth-npy z.npy --intrinsics FX FY CX CY apenas Z métrico calibrado. Retas, curvas circulares/elípticas candidatas, detalhes em resolução nativa; mapas PNG, JSON e imagem de auditoria. `python -m vision_common.structure_memory remember imagem.png --out memoria.json --consent` e compare zoom.png --memory memoria.json --out comparacao.json registram e comparam descritores locais SIFT. `python -m votra --source video.mp4 --mode stereo-sbs ... --structure` ativa relatório de estrutura por quadro e ajuste de superfície plana/curva em cada região com profundidade válida e intrínsecos corrigidos para a janela. Rejeita descontinuidades, suporte insuficiente e ajuste ruim; resultados são candidatos, não malha reconstruída; modo monocular jamais converte brilho em metros. A tolerância de ruído padrão 3 mm precisa ser calibrada para o sensor real. Maior custo por quadro. Desktop e empacotamento atualizados.
