# ORIGAMI Pop-up V1: experiência sintética em três arranjos

Seis modelos oficiais, 11 peças simultâneas por arranjo, 543 quadros. O
exportador usa o motor publicado de ORIGAMI. OTA executa projeção métrica e
qualidade de RGB-D; VOTRA analisa qualidade óptica e usa relógio nominal de
quadros. É um sensor virtual com profundidade conhecida, não foto, rastreio
físico, reconstrução estéreo ou detecção neural. O motor ORIGAMI, não OTA/VOTRA,
fornece rótulos de atravessamento por amostra. Ausência de rótulo não certifica
folga entre amostras, contato coplanar ou espessura do papel.

Reprodução: disponibilize no PYTHONPATH os checkouts OTA e VOTRA nos commits
de metricas.json, NumPy e OpenCV. Use Python 3.12 e Node. Execute:

    python audit.py ./export.js /checkout/ORIGAMI/js/popup180.js > resultado-bruto.json

Por arranjo: 91 amostras de abertura (0,6° depois 2° a 180°), 90 de fechamento
com os mesmos ângulos em ordem inversa, sem duplicar o vértice a 180°.
As métricas de abertura e fechamento coincidiram por ângulo. Os dados
resumidos representam a abertura; collision_frames conta o ciclo todo.

Quadros com colisão: espaçado 0/181; próximo 172/181 (6 pares); sobreposto
175/181 (17 pares). Sem erros de resolução registrados. Os resultados são
experiências rotuladas para regressão e futuro aprendizado, sem ajuste de pesos
ou demonstração de generalização. Não fundir esses quadros móveis num mapa
estático de memória espacial; isso criaria rastros geométricos.
