# 🚧 Crack Segmentation Mini Project

## 📌 프로젝트 소개

본 프로젝트는 도로 이미지에서 균열(crack) 영역을 픽셀 단위로 분할하는 **세그멘테이션 모델**을 구축하는 것을 목표로 한다.
Ultralytics YOLOv8 기반의 instance segmentation 모델을 활용하여 균열의 위치와 형태를 자동으로 검출하고 시각화하였다.

---

## 🎯 프로젝트 목표

* 도로 이미지에서 균열 영역을 정확하게 분할
* 경량 모델을 활용하여 빠른 추론 가능성 확인
* 정량적 평가(mAP)와 정성적 평가(시각화)를 함께 수행

---

## 🧠 사용 기술

* Python
* Ultralytics YOLOv8 (`yolov8n-seg`)
* OpenCV
* Roboflow Dataset
* Git & GitHub

---

## 📂 데이터셋

* Roboflow Universe의 crack segmentation dataset 사용
* Task: **Instance Segmentation**
* Class: 1 (crack)

### 데이터 구조

```
data/
  crack_dataset/
    train/
    valid/
    test/
    data.yaml
```

---

## ⚙️ 모델 및 학습 설정

### 모델

```
yolov8n-seg.pt
```

* YOLOv8 기반 경량 segmentation 모델
* Detection + Segmentation 동시에 수행

---

### 학습 설정

```python
model.train(
    data="data/crack_dataset/data.yaml",
    epochs=30,
    imgsz=640,
    fliplr=0.5,
    hsv_v=0.4
)
```

### Augmentation

* Horizontal Flip (좌우 반전)
* Brightness 변화 (HSV augmentation)

👉 데이터 다양성을 확보하여 모델의 일반화 성능 향상

---

## 📊 성능 평가 결과

### Test Set 기준

| Metric       | Value  |
| ------------ | ------ |
| Box mAP50    | 0.5386 |
| Box mAP50-95 | 0.3497 |
| Seg mAP50    | 0.4887 |
| Seg mAP50-95 | 0.2095 |

---

## 📈 결과 해석

* 균열의 위치를 비교적 정확하게 검출하는 성능 확인
* segmentation 기준 mAP50 약 0.49로 과제 수준에서 준수한 결과
* 다만 mAP50-95가 낮은 것으로 보아 정밀한 mask 생성에는 한계 존재

### 원인 분석

* 균열은 얇고 불규칙한 형태 → segmentation 난이도 높음
* 경계가 명확하지 않아 정확한 mask 예측 어려움

---

## 🖼️ 추론 결과

* test 이미지 중 일부를 선택하여 시각화 수행
* 균열 영역이 mask 형태로 잘 표현됨

📁 저장 위치:

```
results/inference_samples/
```

---

## 🔍 구현 기능

### ✔ 학습

* YOLOv8 segmentation 모델 학습

### ✔ 평가

* test set 전체에 대해 mAP 기반 정량 평가

### ✔ 추론

* 이미지 입력 시 균열 영역 segmentation 결과 출력

### ✔ 시각화

* 예측 결과를 이미지로 저장

---

## 🚀 실행 방법

### 1. 환경 설정

```bash
pip install ultralytics opencv-python
```

---

### 2. 학습

```bash
yolo task=segment mode=train \
model=yolov8n-seg.pt \
data=data/crack_dataset/data.yaml \
epochs=30 \
imgsz=640
```

---

### 3. 추론

```bash
python infer.py
```

---

## 📌 프로젝트 구조

```
segmentation-mini-project/
├── data/
├── results/
├── runs/
├── train.py
├── infer.py
├── requirements.txt
└── README.md
```

---

## 🔧 향후 개선 방향

* 더 큰 모델 사용 (`yolov8s-seg`)
* epoch 증가 및 학습 최적화
* 추가 augmentation 적용
* 더 다양한 데이터셋 활용

---

## 💡 결론

본 프로젝트를 통해 YOLO 기반 segmentation 모델을 활용하여 도로 균열을 효과적으로 검출할 수 있음을 확인하였다.
특히 경량 모델을 활용하여 빠른 추론이 가능하며, 실제 환경 적용 가능성을 확인할 수 있었다.

---

## 🙋‍♂️ Author

* Howon Lee
