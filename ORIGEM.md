# Origem dos motores

Snapshots de codigo dos projetos do mesmo autor; import local, sem dependencia de checkout externo. OTA e OCROTA originais nao foram modificados.

- votra/visao3d.py <- OTA/ota/visao3d.py (blob d11ef5f48809f786858db5e317e92ba3dec92a1b)
- votra/cena3d.py <- OTA/ota/cena3d.py (blob 7935e3bbb88ab818dd68058b362689a528f826a2)
- votra/rastreio3d.py <- OTA/ota/rastreio3d.py (blob 05620c253c9d225d721801d2bbb7a1666f070f64)
- votra/grafo3d.py <- OTA/ota/grafo3d.py (blob fde4dae4b2ffff52660c384c76cf586f94a9d618)
- votra/semantica3d.py <- OTA/ota/semantica3d.py (blob 7a1810ca274f6f8ec954352fa7687031f06a6bd9)
- votra/pose3d.py <- OTA/ota/pose3d.py (blob 0747f65f541888673007bace8f3097fd277cdad4)
- votra/ocrota_quality.py <- OCROTA/stereo_quality.py (blob 14187d345a14ab96937e7cf0fa424a59acda3e71)
- votra/ocrota_depth.py <- OCROTA/visao3d.py (blob 44ef90d62550fb9da86f4bffe9ea2e7a981983e7)

OCROTA: import relativo ajustado em ocrota_quality.py. Modulos de semantica e pose OTA preservados para integracao futura; o fluxo ao vivo V0.1 usa rastreamento e grafo, e profundidade monocular OTA ou estereo OCROTA.

Rodadas PTSA: fusao3d.py e memoria3d.py reaproveitam OTA/ota/fusao3d.py e OTA/ota/memoria3d.py no commit a6b10695f9444786974fb4226a6f607400f9e97f (comentário PLY adaptado). relative_pose.py integra pose3d.py; local_map.py usa memória e fusão, com interrupção em falha de encadeamento. Snapshots locais não sincronizam automaticamente; revisar divergências antes de atualização.
