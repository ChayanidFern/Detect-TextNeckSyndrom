import torch
# Monkeypatch torch.load to force weights_only=False to bypass PyTorch 2.6+ restriction
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})

from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n-pose.pt")

    model.train(
        data="config.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,
        save=True,
        fliplr=0.0,
    )