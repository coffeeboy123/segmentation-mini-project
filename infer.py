from pathlib import Path
import random
import cv2
from ultralytics import YOLO


def evaluate_on_test(model: YOLO, data_yaml: str) -> None:
    """
    Test split 전체에 대해 성능 평가를 수행한다.
    """
    print("[INFO] Running evaluation on the test set...")

    metrics = model.val(
        data=data_yaml,
        split="test",          # test set 사용
        imgsz=640,
        conf=0.25,
        project="runs",
        name="crack_seg_test_eval",
        task="segment"
    )

    print("\n[INFO] Test evaluation completed.")
    print("[INFO] Results are saved under runs/...")

    # 주요 metric 출력
    # 버전에 따라 속성명이 조금 다를 수 있어서 hasattr 체크
    if hasattr(metrics, "box") and metrics.box is not None:
        print("\n[BOX METRICS]")
        if hasattr(metrics.box, "map50"):
            print(f"mAP50     : {metrics.box.map50:.4f}")
        if hasattr(metrics.box, "map"):
            print(f"mAP50-95  : {metrics.box.map:.4f}")

    if hasattr(metrics, "seg") and metrics.seg is not None:
        print("\n[SEG METRICS]")
        if hasattr(metrics.seg, "map50"):
            print(f"mAP50     : {metrics.seg.map50:.4f}")
        if hasattr(metrics.seg, "map"):
            print(f"mAP50-95  : {metrics.seg.map:.4f}")


def save_visualized_predictions(
    model: YOLO,
    image_dir: Path,
    output_dir: Path,
    num_samples: int = 5
) -> None:
    """
    test 이미지 중 일부를 골라 시각화 결과를 저장한다.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = [p for p in image_dir.iterdir() if p.suffix.lower() in exts]

    if not image_paths:
        print(f"[ERROR] No images found in: {image_dir}")
        return

    num_samples = min(num_samples, len(image_paths))

    # 재현 가능하게 고정 5장 선택
    selected_images = sorted(image_paths)[:num_samples]

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[INFO] Saving visualized predictions for {num_samples} test images...")

    for idx, image_path in enumerate(selected_images, start=1):
        results = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            save=False,
            task="segment"
        )

        result = results[0]
        plotted = result.plot()

        save_path = output_dir / f"{idx:02d}_{image_path.stem}_pred.jpg"
        cv2.imwrite(str(save_path), plotted)

        print(f"[SAVED] {save_path}")

    print(f"\n[INFO] Visualization samples saved to: {output_dir}")


def main():
    # 1. 학습된 best 모델 경로
    model_path = "runs/segment/runs/crack_seg_train3/weights/best.pt"

    # 2. data.yaml 경로
    data_yaml = "data/crack_dataset/data.yaml"

    # 3. test 이미지 폴더
    test_image_dir = Path("data/crack_dataset/test/images")

    # 4. 시각화 결과 저장 폴더
    vis_output_dir = Path("results/inference_samples")

    # 5. 모델 로드
    model = YOLO(model_path)

    # 6. test set 전체 성능 평가
    evaluate_on_test(model, data_yaml)

    # 7. test 이미지 5장 시각화 저장
    save_visualized_predictions(
        model=model,
        image_dir=test_image_dir,
        output_dir=vis_output_dir,
        num_samples=5
    )


if __name__ == "__main__":
    main()