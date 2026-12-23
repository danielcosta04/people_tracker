# Object Tracking com YOLO26 + ByteTrack

Rastreamento de objetos em tempo real usando [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) e o tracker **ByteTrack**. Funciona com **arquivo de vídeo**, **webcam** e **câmera DJI Osmo Action 4** (em modo webcam USB).

Cada objeto detectado recebe um ID único, uma bounding box colorida por classe, um rótulo (`classe:id`) e uma trilha com o caminho percorrido.

## Recursos

- Detecção e rastreamento com IDs persistentes entre frames (`model.track`)
- Tracker ByteTrack configurado no próprio código (o script gera o `my_bytetrack.yaml`)
- Entrada por arquivo de vídeo ou por câmera ao vivo (índice numérico)
- Rótulo no canto superior esquerdo da caixa, com o texto centralizado
- Trilha dos últimos 50 centroides de cada objeto
- Gravação do resultado em `object-tracking.mp4`
- Otimizado para rodar em **CPU** (modelo nano, resolução reduzida e opção de exportar para OpenVINO)

## Requisitos

- Windows, Linux ou macOS
- **Python 3.12 ou 3.13** (recomendado). Versões muito novas, como a 3.15, podem não ter pacotes prontos para `torch`, `lapx` e `openvino`
- Dependências em `requirements.txt`: `ultralytics`, `opencv-python`, `numpy` e `lapx`
- GPU NVIDIA é opcional. Sem ela, o projeto roda na CPU com as configurações abaixo

##Diagrama

<img width="4076" height="2180" alt="people_tracker-diagram" src="https://github.com/user-attachments/assets/525032ca-85f7-4267-b412-15d91fd97a15" />


## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate           # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

No PowerShell, se a ativação do `.venv` for bloqueada:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

> A primeira execução baixa o peso do modelo, e o primeiro `import torch` pode levar alguns minutos no Windows. Aguarde, sem interromper com `Ctrl+C`.

## Como usar

O script aceita a fonte de vídeo como argumento:

```bash
python object_tracking.py video.mp4   # arquivo de vídeo
python object_tracking.py 0           # câmera de índice 0
python object_tracking.py 1           # câmera de índice 1
```

Sem argumento, ele usa a fonte padrão definida no final do arquivo (`sys.argv[1] if len(sys.argv) > 1 else "0"`). Isso permite rodar pelo botão ▶ do VS Code.

Para fechar, clique na janela do vídeo e pressione `q`. A tecla `c` limpa a seleção (`selected_id`).

### Descobrindo o índice das câmeras

Rode o `listar_cameras.py`:

```python
import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ok, frame = cap.read()
        print(f"Câmera {i}: {'OK ' + str(frame.shape) if ok else 'abriu mas sem imagem'}")
    cap.release()
```

Os avisos `can't be used to capture by index` são dos índices sem câmera e podem ser ignorados.

### DJI Osmo Action 4 como webcam

1. Conecte a câmera ao PC por USB-C.
2. Na tela da câmera, escolha o modo USB **Webcam** (e não "Armazenamento").
3. Rode `listar_cameras.py` e use o índice que aparecer com `OK` e resolução 1280x720.

## Configuração para CPU (recomendada)

### Modelo e inferência

No final do `object_tracking.py`:

```python
tracker = ObjectTracking(model="yolo26n.pt", source=source)
```

E no `run()`:

```python
results = self.model.track(
    im0,
    persist=True,
    conf=0.25,
    imgsz=480,
    tracker="my_bytetrack.yaml",
    device="cpu",
    verbose=False,
)
```

| Parâmetro | Efeito |
|-----------|--------|
| `yolo26n.pt` | Modelo nano, o mais rápido. `yolo26s.pt` detecta melhor, mas é mais lento |
| `imgsz` | `320` (rápido), `480` (equilíbrio), `640` (melhor para objetos pequenos) |
| `conf` | Confiança mínima. Valores menores detectam mais, com mais falsos positivos |
| `device` | `"cpu"`, ou `0` para GPU NVIDIA (junto com `half=True`) |

### Exportar para OpenVINO (CPU/GPU Intel)

Em processadores Intel, o OpenVINO costuma ser muito mais rápido que o PyTorch. Exporte uma vez:

```bash
pip install openvino
yolo export model=yolo26n.pt format=openvino imgsz=480
```

Isso cria a pasta `yolo26n_openvino_model/`. Use-a como modelo:

```python
tracker = ObjectTracking(model="yolo26n_openvino_model/", source=source)
```

Mantenha o `imgsz` igual ao da exportação (480). Para testar a GPU integrada da Intel, use `device="intel:gpu"` no `track()`.

### Desempenho aproximado (CPU Intel Core i5 de 13ª geração)

| Configuração | Velocidade |
|--------------|------------|
| `yolo26n`, 480, PyTorch | 10–15 fps |
| `yolo26n`, 480, OpenVINO | 20–30 fps |
| `yolo26s`, 480, OpenVINO | 12–20 fps |

São estimativas, e os valores reais variam com o computador.

### Dicas para melhorar a velocidade

- Deixe o notebook na tomada, no modo **Melhor desempenho**
- Feche programas pesados e evite sincronizar o projeto com o OneDrive
- Em câmera ao vivo, use `self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)` para não acumular frames atrasados

## Tracker (ByteTrack)

Definido em `TRACKER_YAML`, no topo do arquivo:

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| `track_high_thresh` | `0.25` | Limiar das detecções de alta confiança |
| `track_low_thresh` | `0.1` | Limiar das detecções de baixa confiança |
| `new_track_thresh` | `0.35` | Confiança mínima para iniciar uma nova trilha |
| `track_buffer` | `90` | Frames que uma trilha perdida é mantida |
| `match_thresh` | `0.85` | Limiar de associação entre detecções e trilhas |
| `fuse_score` | `True` | Combina a confiança com o IoU na associação |

## Estrutura

```
.
├── object_tracking.py    # código principal
├── listar_cameras.py     # lista os índices das câmeras
├── requirements.txt
├── README.md
├── video.mp4             # vídeo de entrada (opcional)
├── my_bytetrack.yaml     # gerado automaticamente
└── object-tracking.mp4   # saída gerada
```

## Solução de problemas

| Problema | Solução |
|----------|---------|
| `Error reading video file / camera` | O vídeo não existe no caminho informado, ou o índice da câmera está errado. Rode o `listar_cameras.py`. Caminhos com acento ou no OneDrive podem falhar: use uma pasta simples como `C:\projetos\people_tracker` |
| `ModuleNotFoundError: No module named 'lap'` | `python -m pip install lapx` |
| `KeyboardInterrupt` durante `import torch` | A execução foi interrompida durante o carregamento. Espere alguns minutos na primeira vez |
| `SyntaxError` ao editar o código | Confira se a linha `fps = fps if fps > 0 else 30` ficou **depois** do parêntese que fecha o bloco `w, h, fps = (...)` |
| Python abre o próprio script como vídeo | Use `sys.argv[1]` (e não `sys.argv[0]`) para ler o argumento |
| `listar_cameras.py.txt` | O Windows escondeu a extensão. Renomeie para `listar_cameras.py` |
| Câmera Action 4 não aparece | Confirme o modo **Webcam** na câmera e reconecte o cabo |
| Imagem lenta ou travando | Veja a seção de configuração para CPU acima |
| Sem janela em servidor/Docker | `cv2.imshow` exige ambiente gráfico. Remova essa linha e use só o vídeo gravado |

## Créditos

Baseado em [Ultralytics YOLO](https://docs.ultralytics.com/) (licença AGPL-3.0). Código recriado a partir de um reel do Instagram e adaptado com suporte a câmeras e otimizações para CPU.
