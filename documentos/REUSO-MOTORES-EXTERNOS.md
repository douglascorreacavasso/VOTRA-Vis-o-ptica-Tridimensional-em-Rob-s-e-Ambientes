# Diretriz de reuso — OTA / OCROTA / VOTRA
Priorizar bibliotecas consolidadas, APIs nativas, versão fixada, dependência isolada, testes reais e adaptadores finos antes de desenvolver algoritmos novos. Verificação GitHub em 16/12/2026 (estrelas indicativas, não garantia de qualidade).
| Necessidade | Upstream | Estrelas | Estado |
|---|---|---:|---|
| Corpo/mãos/dedos/gestos | google-ai-edge/mediapipe | 38192 | R08 adaptador e CI |
| Nuvens, registro, RGB-D | isl-org/Open3D | 14345 | candidato |
| SfM/MVS 360 multivista | colmap/colmap | 13467 | candidato |
| Fotogrametria e texturas | alicevision/AliceVision | 3556 | candidato |
| Fluxo fotogrametria | alicevision/Meshroom | 13191 | candidato |
| SLAM RGB-D/stereo/LiDAR | introlab/rtabmap | 4169 | candidato |
| SLAM visual inercial | UZ-SLAMLab/ORB_SLAM3 | 9317 | alternativa GPL-3.0 |
| Índice de memória visual | facebookresearch/faiss | 42123 | candidato, requer descritores e armazenamento |
| Textura multivista | nmoehrle/mvs-texturing | 1118 | candidato |
| UV | jpcy/xatlas | 2661 | candidato |
| Transcrição | SYSTRAN/faster-whisper | 27558 | adaptador OCROTA R08 |
| Segmentação rastreável | facebookresearch/sam2 | 20370 | candidato |
| Visão e geometria | opencv/opencv | 92066 | já usado |
Código, pesos, dados e dependências transitivas têm licenças distintas. Não copiar integralmente nem incorporar GPL/AGPL sem revisar compatibilidade e obrigações. Open3D/COLMAP/RTAB-Map e texturização exigem revisão das licenças por componente, instalação real Windows e benchmarks. 360 graus requer observações de múltiplos ângulos; geração de áreas invisíveis não é reconstrução medida. FAISS não aprende sozinho; precisa de descritores, origem, revisão e política de dados. Prioridade próxima: ligação de Open3D, COLMAP e FAISS com contratos e testes reais; RTAB-Map para mapeamento físico, AliceVision/xatlas para texturas.