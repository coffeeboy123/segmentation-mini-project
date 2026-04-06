from ultralytics import YOLO

def main():
    model = YOLO("yolov8n-seg.pt")

    model.train(
        data="data/crack_dataset/data.yaml",
        epochs=30,
        imgsz=640,
        project="runs",
        name="crack_seg_train",
        task="segment",
        fliplr=0.5,   # 좌우 반전 추가
        hsv_v=0.4     # 밝기 변화 추가
    )

if __name__ == "__main__":
    main()