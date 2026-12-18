import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ok, frame = cap.read()
        print(f"Câmera {i}: {'OK ' + str(frame.shape) if ok else 'abriu mas sem imagem'}")
    cap.release()