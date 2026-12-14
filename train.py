from ultralytics import YOLO

DATA = "MergedData/data.yaml"

if __name__ == "__main__":
    model = YOLO("yolov8s.pt")

    model.train(
        data=DATA,
        epochs=60,
        imgsz=640,
        batch=8,
        workers=0,
        patience=15,       # stop early if no improvement for 15 epochs
        name="train_merged",
    )

    # Final check on the untouched test split, per class
    metrics = model.val(data=DATA, split="test")
    print(f"\nTest mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")
    print("Per-class mAP50-95:")
    for i, m in enumerate(metrics.box.maps):
        print(f"  {i:>2} {model.names[i]:<16} {m:.3f}")