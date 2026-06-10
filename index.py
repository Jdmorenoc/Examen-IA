from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=2,
        name="xbox_controller_model",
        exist_ok=True,
        degrees=15.0,
        fliplr=0.5,
        hsv_v=0.4
    )

    print("Entrenamiento completado.")
    print(f"Modelo guardado en: runs/detect/xbox_controller_model")

if __name__ == "__main__":
    train()


