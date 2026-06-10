from pathlib import Path
from ultralytics import YOLO
import cv2

def main():
    model_path = Path("runs/detect/xbox_controller_model/weights/best.pt")
    if not model_path.exists():
        print(f"Error: No se encontro el modelo en {model_path}")
        return

    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la camara")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error leyendo la camara")
            break
        
        # Realizar la detección
        results = model(frame, conf=0.5, iou=0.45) # Confianza al 50% y NMS IoU al 45%
        annotated_frame = results[0].plot()
        
        cv2.imshow("Deteccion YOLOv8 - Examen Final", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()