# Profundidade monocular relativa: Depth Anything V2 Small Q4

Backend opcional para CPU. O mapa `float32` mantém a resolução original.
Valor maior sugere proximidade **na mesma imagem**, não metros. Sem
calibração, uma foto não fornece escala absoluta nem superfícies ocultas.
Não use o resultado como mapa estéreo/RGB-D nem como certificado de precisão.
O backend não muda o modo estéreo ou substitui profundidade métrica fornecida.

## Instalação local

```sh
python -m pip install -r requirements-depth-q4.txt
python -m votra.depth_q4 download modelos/depth-q4
python -m votra.depth_q4 infer modelos/depth-q4 minha_foto.jpg --out relative.npy
```

Instale também NumPy e OpenCV (dependências base do VOTRA). O comando de foto
funciona sem inicializar DETR ou PyTorch. Só `download` acessa a rede. Ele usa
URLs fixadas, verifica tamanho e SHA-256 dos dois arquivos antes de os aceitar.
A inferência revalida ambos antes de iniciar uma sessão CPU reutilizável.
Não são distribuídos pesos, cópias das fotos de teste nem predições derivadas.

Para webcam/vídeo no VOTRA (ainda exige o detector já utilizado pelo VOTRA):

```sh
python -m votra --source 0 --mode mono --depth-q4-dir modelos/depth-q4
```

Para integração:

```python
from votra.depth_q4 import RelativeDepthQ4

model = RelativeDepthQ4("modelos/depth-q4")
relative = model.predict(rgb_uint8)
```

Origens: [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
e a [conversão ONNX Community Q4](https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX/tree/c3b67641fd837b2368757101311e5d21e511441e)
da variante Small (Apache-2.0; não confundir com as outras variantes). Revisão
e hashes exatos estão em `votra/depth_q4.py`.

## Prova

A rotina `tests/test_depth_q4.py` usa o motor VOTRA e as redes ONNX reais
quando `VOTRA_Q4_MODELS` e `VOTRA_Q4_PHOTOS` apontam para pesos e referências
locais (ref_01, ref_04, ref_42 do ORIGAMI). O detector é substituído na prova
para isolar a avaliação da profundidade. A referência não tem escala real
conhecida; o teste verifica inferência, alinhamento, variação, finitude,
preservação do modo métrico e ausência de relações métricas no grafo monocular.

Execução local Linux: 46/46 testes aprovados. Três fotos no Engine, mapas
1024×1024, 1024×1024 e 449×570 (altura × largura), em 2,11 s, 1,41 s e
4,27 s de CPU no ambiente de teste, sem promessa de FPS. Download fixado e
execução por CLI de foto também verificados. Sem homologação de webcam,
Windows, hardware estéreo ou precisão em metros.
