import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.utils.plotting import colors

from collections import defaultdict

# Configurações do tracker embutidas aqui (gravadas em arquivo na inicialização)
TRACKER_YAML = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.35
track_buffer: 90
match_thresh: 0.85
fuse_score: True
"""


class ObjectTracking:
    """Object Tracking usando Ultralytics YOLO26: https://docs.ultralytics.com/models/yolo26/"""

    def __init__(self, model="yolo26l.pt", source="video.mp4"):

        # Grava a config do tracker para não precisar de um arquivo separado
        with open("my_bytetrack.yaml", "w") as f:
            f.write(TRACKER_YAML)

        self.model = YOLO(model)  # Inicialização do modelo
        self.names = self.model.names  # Guarda os nomes das classes do modelo

        # Módulo de captura de vídeo
        
        if isinstance(source, int):  # câmera ao vivo
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # CAP_DSHOW é para Windows
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        else:  # arquivo de vídeo
            self.cap = cv2.VideoCapture(source)
        assert self.cap.isOpened(), "Error reading video file / camera"

        # Módulo de gravação de vídeo                
        w, h, fps = (
            int(self.cap.get(x))
            for x in (
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FPS)
        )
        fps = fps if fps > 0 else 30  # câmeras às vezes retornam FPS 0

        self.writer = cv2.VideoWriter(
            "object-tracking.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h)
        )

        self.track_history = defaultdict(lambda: [])  # Histórico de trajetórias
        self.selected_id = None

        # Configurações de exibição
        self.rect_width = 2
        self.font = 1.0
        self.text_width = 2
        self.padding = 12
        self.margin = 10
        self.circle_thickness = 5
        self.polyline_thickness = 2

        # Configuração da janela
        self.window_name = "YOLO Tracking"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

    def draw_bbox(self, im0, box, track_id, cls):
        """Desenha a bounding box com o rótulo no canto superior esquerdo, texto centralizado na caixa do rótulo."""

        x1, y1, x2, y2 = map(int, box)

        color = colors(int(cls), True)

        # Desenha a bounding box principal
        cv2.rectangle(im0, (x1, y1), (x2, y2), color, self.rect_width)

        # Prepara o rótulo
        label = f"{self.names[int(cls)]}:{int(track_id)}"

        # Calcula o tamanho do texto
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, self.font, self.text_width
        )

        bg_x1 = x1  # borda esquerda da bbox
        bg_x2 = bg_x1 + (tw + 2 * self.padding)

        bg_y2 = y1  # topo da bbox
        bg_y1 = bg_y2 - (th + 2 * self.margin)

        # Desenha o retângulo de fundo preenchido (canto superior esquerdo)
        cv2.rectangle(
            im0,
            (bg_x1, bg_y1),
            (bg_x2, bg_y2),
            color,
            -1,
        )

        text_x = bg_x1 + ((bg_x2 - bg_x1) - tw) // 2
        text_y = bg_y1 + ((bg_y2 - bg_y1) + th) // 2 - 2  # pequeno ajuste vertical

        cv2.putText(
            im0,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font,
            (104, 31, 17) if cls == 2 else (255, 255, 255),  # texto escuro p/ carros, branco p/ o resto
            self.text_width,
            cv2.LINE_AA,
        )

    def run(self):
        """Executa o rastreamento de objetos em um arquivo de vídeo ou webcam."""

        while self.cap.isOpened():
            success, im0 = self.cap.read()

            if not success:
                print("End of video or failed to read image.")
                break

            # conf menor, imgsz maior e thresholds customizados do tracker
            # Informações mais precisas com o tipo de processador, cpu e placa e video, podem ser obtidas com os comandos: python -c "import torch; print(torch.cuda.is_available())",
            # Get-CimInstance Win32_VideoController | Select-Object Name, Get-CimInstance Win32_ComputerSystem | Select-Object @{n="RAM_GB";e={[math]::Round($_.TotalPhysicalMemory/1GB)}} 
            results = self.model.track(
                im0,
                persist=True,
                conf=0.25,
                imgsz=480,
                tracker="my_bytetrack.yaml",
                device="cpu",
                verbose=False,
            )  # Rastreamento de objetos

            if results and len(results) > 0:
                result = results[0]

                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu()
                    ids = result.boxes.id.cpu()
                    clss = result.boxes.cls.tolist()

                    for box, id, cls in zip(boxes, ids.tolist(), clss):
                        self.draw_bbox(im0, box, id, cls)

                        x1, y1, x2, y2 = box
                        track = self.track_history[id]

                        # adiciona o centroide da caixa
                        track.append(
                            (float((x1 + x2) / 2),
                             float((y1 + y2) / 2))
                        )
                        if len(track) > 50:  # mantém os últimos 50 pontos da trajetória
                            track.pop(0)

                        # desenha as linhas de rastreamento
                        points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))

                        cv2.circle(
                            im0,
                            (int(track[-1][0]), int(track[-1][1])),
                            5,
                            colors(cls, True),
                            -1
                        )

                        cv2.polylines(
                            im0,
                            [points],
                            isClosed=False,
                            color=colors(cls, True),
                            thickness=self.polyline_thickness
                        )

            self.writer.write(im0)
            cv2.imshow(self.window_name, im0)  # Exibe o frame e trata a entrada do teclado

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                self.selected_id = None
                print("Selection cleared")

        # Limpeza
        self.cap.release()
        self.writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    # câmeras: 0 = DJI Action 4, 1 = câmera do notebook
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    source = int(arg) if arg.isdigit() else arg
    
    tracker = ObjectTracking(model="yolo26n.pt", source=source)
    tracker.run()

    

    