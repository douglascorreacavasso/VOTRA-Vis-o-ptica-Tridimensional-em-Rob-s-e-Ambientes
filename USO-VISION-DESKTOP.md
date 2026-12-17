# Candidato desktop local — instalação por código-fonte
Python 3.11+ com Tkinter e internet para dependências. Windows: execute install_vision.bat; Linux/macOS: sh install_vision.sh. Por padrão instala perfil full em pasta nova no diretório pessoal. Alternativa: python vision_install.py --dest "pasta nova" --profile cpu. CPU contém ferramentas não neurais e MLP NumPy; full inclui bibliotecas neurais, pesos externos somente sob comando explícito. OCR exige Tesseract e idiomas instalados separadamente. Linux pode exigir python3-tk e bibliotecas gráficas do sistema; macOS pode exigir Python com Tcl/Tk. Após instalar, abra Abrir.bat (Windows), Abrir.command (macOS), Abrir.sh (Linux). Interface local, sem navegador. Cada ferramenta oferece Ajuda e recebe argumentos em lista JSON. Não captura automaticamente; operações com sensores e treinamento precisam de autorização. Para desinstalar, feche o programa e remova a pasta criada (preserve seus resultados). Não é MSI/EXE, DMG, AppImage, pacote assinado nem homologação física. Não substitui instalações existentes.

Alternativa nativa CPU candidata: workflow Vision native CPU installer candidate empacota executável independente de Python (Inno Setup EXE Windows, instalador .run Linux/macOS). Não inclui PyTorch, CUDA, pesos treinados externos ou Tesseract; OCR exige Tesseract no PATH. A distribuição full por fonte é a opção para modelos neurais pré-treinados. Candidatos não assinados, com identificador/pasta separados das versões anteriores. Artefato só publicado se instalação, GUI, ferramentas, benchmark e desinstalação passarem no runner.


## Motor de fala Faster-Whisper
Motor upstream https://github.com/SYSTRAN/faster-whisper, integrado como dependência. Selecione medium (padrão), large-v3 ou large-v3-turbo, CPU ou CUDA compatível. Use Preparar / verificar motor de transcrição com download autorizado, ou modelo já em cache compartilhado VisionSuite/whisper (VISION_WHISPER_CACHE configurável). CLI: python -m vision_common.speech_setup prepare --model medium --download-model --consent. Depois, offline. CLI aceita também pasta de modelo CTranslate2. Não envia áudio. Vídeo sem fala gera aula-parcial.docx e aviso, não aula.docx; saída 2. Instalador 0.3.1 inclui runtime sem pesos; CUDA não homologado. Verificar acurácia.


## Recuperação de transcrição (0.3.2)
Checkpoints de fala e varredura visual completa, SHA-256 da origem e dos ativos. Use Recuperar transcrição (medium/CPU em cache) ou python -m vision_common.media_recovery VIDEO --prior PASTA_DO_ITEM --out NOVA_PASTA --project VOTRA --model medium --consent. Não recaptura vídeo; conserva resultado anterior e publica DOCX novo somente com fala. Retomada no meio da varredura ainda pendente.

Atualização: --reuse-speech reutiliza checkpoint de fala com hash da mídia e validação de timestamps; --reuse-speech --rescan-visual reinicia somente a análise visual se ainda não houver checkpoint visual completo. Não retoma do quadro exato em que parou, mas preserva toda a etapa já concluída.


## Caderno consolidado
Lotes com mais de um arquivo geram caderno.docx ou caderno-parcial.docx, com índice por origem/status e capítulos cronológicos. Limite 500 itens, 2000 eventos e 200 MiB de figuras. Falha preserva documentos individuais. Ferramenta Consolidar documentos de um lote aceita pasta com manifest.json.


## Transcrição longa por blocos (0.3.3)
Acima de 30 s: blocos de 30 s, contexto nas bordas de 1,5 s, checkpoints atômicos vinculados ao áudio e opções, tentativa sem VAD quando suspeita e relatório de revisão. Retomar áudio por blocos: python -m vision_common.speech_chunks VIDEO --out PASTA_DO_ITEM --model medium --consent. Depois Recuperar transcrição com --reuse-speech. Lacunas audíveis geram documento parcial. --block-seconds 0 desativa blocos. Seleção heurística, não garante fidelidade.


## Revisão e legendas (0.3.4)
Exportação SRT/VTT por segmentos, sufixo -parcial quando incompleto. Ferramenta Revisar transcrição (JSON): python -m vision_common.transcript_review template --prior ITEM --out revisao.json; edite corrected_text; python -m vision_common.transcript_review apply VIDEO --prior ITEM --edits revisao.json --out NOVA_PASTA --project VOTRA --consent. Preserva originais, intervalos e lacunas; descarta tempos por palavra após edição. OCR escuro tenta CLAHE/inversão sem mudar coordenadas, seleção heurística auditável.


## Editor visual e apresentação compacta (0.3.5)
Editor de fala abre análise e vídeo original, pesquisa segmentos, filtra intervalos suspeitos, corrige texto, salva e reabre rascunho JSON, exporta trecho WAV e gera novo documento/legendas. Use o WAV em seu player. Origem e horários preservados. DOCX referencia capturas periódicas/finais consecutivas com PNG byte a byte idêntico e OCR igual, sem repetir figura. Não exclui eventos, arquivos, imagens anotadas ou mudanças localizadas. Markdown e JSON mantêm evidências integrais.

## Rodada 21 — áudio e glossário (0.3.6 candidato)
Ouvir trecho reproduz WAV temporário verificado; Parar cancela ou impede início após a decodificação. PortAudio necessário (Linux: libportaudio2). Exportação WAV preservada. Glossário manual, TXT UTF-8 de até 1000 termos por sessão, sem alterar ASR ou treinar modelo. Testes simulam dispositivo; audição física pendente.

## Rodada 22 — interlocutores (0.3.7 candidato)
Ferramenta Revisão por interlocutor: `VIDEO --prior ITEM --out NOVA_PASTA --rttm TURNOS.rttm --consent`. Gera DOCX, JSON e legendas separados, preservando análise. Rótulos anônimos, não identidade; mistura ou cobertura insuficiente fica INDEFINIDO. RTTM deve corresponder à mídia e à base temporal. Motor opcional em Python separado: pyannote.audio 4.x, Community-1 preparado localmente com autorização, `--local-model PASTA` em vez de RTTM. Não incluso no instalador CPU; modelo e acurácia não homologados. https://huggingface.co/pyannote/speaker-diarization-community-1

## Rodada 23 — estruturas visuais (0.3.8 candidato)
Classificação conservadora de recortes em tabelas com grade completa, gráficos de barras e diagramas com nós retangulares. JSON registra geometria e OCR; DOCX inclui tabela editável e avisos. Não infere escala, valores ou relações. Corpus real pendente.

## Rodada 24 — movimento (0.3.9 candidato)
Ferramenta Rastreamento visual de movimento: `VIDEO --cursor-template CURSOR.png --hotspot 0 0 --out NOVA_PASTA --consent`. Recorte na mesma escala e fundo compatível; posição e velocidade candidatas sem comprovação de clique. JSONL, manifesto SHA-256 e preview. Ambiente Python opcional MediaPipe 0.10.x, modelos locais `--hand-model HAND.task --pose-model POSE.task`, 21/33 pontos, Z relativo. Sem identidade persistente ou profundidade métrica. MediaPipe não incluso no instalador nativo. Referência: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker .

## Rodada 25 — superfície observada e textura (0.3.10 candidato)
Reconstrução de superfície e textura: `FOTO --out NOVA_PASTA --consent` exporta RGB observado, detalhe RMS, direcionalidade e validade. Acrescente `--depth-npy Z.npy --intrinsics fx fy cx cy --stride 2` para OBJ/MTL com UV e normais, com Z óptico alinhado em metros. Lacunas e descontinuidades rejeitadas; nenhuma geometria oculta inventada. NPZ, SHA-256, limite de 8,85 milhões de pixels e um milhão de vértices. RGB não é albedo e detalhe visual não é rugosidade física. Sensores reais pendentes.

## Rodadas 26–30 — candidato 0.4.0
Novo motor `vision_common.final_tools`: `multiview MANIFEST` (superfícies observadas independentes em coordenadas mundiais, nuvem combinada), `bridge PASTA_SUPERFICIE` (referência de jogo sem colisão, 4096 vértices/8192 faces), `learn BUNDLE --validation-group GRUPO` (treino supervisionado separado com relatório), `depth-check --backend cpu|cuda` (paridade sintética, CUDA externo). Todos exigem `--out NOVA --consent`. Não comprova calibração real, material PBR ou sólido fechado. Não promove pesos nem versão estável.
