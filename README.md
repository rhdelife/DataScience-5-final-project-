# GAN 인물사진 생성 프로젝트

이 프로젝트는 DCGAN (Deep Convolutional Generative Adversarial Network)을 사용하여 인물사진을 생성하는 모델을 학습합니다.

## 프로젝트 구조

```
ds_project/
├── config.py              # 설정 파일
├── train.py              # 학습 스크립트
├── generate.py           # 이미지 생성 스크립트
├── utils.py              # 유틸리티 함수
├── requirements.txt      # 필요한 패키지
├── models/
│   └── gan.py           # GAN 모델 (Generator, Discriminator)
├── data/
│   └── dataset.py       # 데이터셋 로더
├── checkpoints/         # 학습된 모델 체크포인트 (자동 생성)
├── samples/            # 생성된 샘플 이미지 (자동 생성)
└── data/
    └── images/         # 인물사진 이미지 디렉토리 (직접 생성 필요)
```

## 설치 방법

1. 가상 환경 생성 및 활성화:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. 필요한 패키지 설치:
```bash
pip install -r requirements.txt
```

**참고**: 매번 작업하기 전에 가상 환경을 활성화해야 합니다:
```bash
source venv/bin/activate
```

2. 데이터 준비:
   - `data/images/` 디렉토리를 생성하세요
   - 약 4000개의 인물사진을 해당 디렉토리에 넣으세요
   - 지원 형식: .jpg, .jpeg, .png, .bmp, .gif

## 설정

### 자동 최적화 (권장)

데이터셋과 맥북 메모리에 맞는 최적의 배치 사이즈를 자동으로 찾으세요:

```bash
python find_optimal_batch_size.py
```

이 스크립트는:
- 다양한 배치 사이즈를 테스트합니다 (64, 128, 256...)
- 메모리 오류 없이 가장 큰 배치 사이즈를 찾습니다
- `config.py`에 설정할 최적값을 추천합니다

### 수동 설정

`config.py` 파일에서 다음 설정을 조정할 수 있습니다:

- `DATA_DIR`: 이미지가 있는 디렉토리 경로
- `IMAGE_SIZE`: 이미지 크기 (64 또는 128 권장, 기본값: 64)
- `BATCH_SIZE`: 배치 크기 (맥북 메모리에 따라 조정, 최적화 스크립트 추천값 사용)
- `NUM_EPOCHS`: 학습 에포크 수
- `LEARNING_RATE_G/D`: Generator/Discriminator 학습률

## 사용 방법

### 1. 배치 사이즈 최적화 (선택사항)

```bash
python find_optimal_batch_size.py
```

출력된 최적 배치 사이즈를 `config.py`의 `BATCH_SIZE`에 설정하세요.

### 2. 학습 실행

```bash
python train.py
```

학습이 진행되면서:
- `checkpoints/` 디렉토리에 주기적으로 모델이 저장됩니다
- `samples/` 디렉토리에 생성된 샘플 이미지가 저장됩니다
- `logs/` 디렉토리에 학습 로그가 CSV와 JSON 형식으로 자동 저장됩니다
- `training_losses.png`에 손실 그래프가 저장됩니다

### 3. 이미지 생성

학습된 모델로 이미지를 생성하려면:

```bash
python generate.py --checkpoint checkpoints/checkpoint_epoch_200.pth --num_images 64
```

### 4. 로그 시각화

학습 중 자동으로 저장되는 로그를 시각화하려면:

```bash
python visualize_logs.py --log_file logs/training_YYYYMMDD_HHMMSS.csv
```

또는 JSON 파일 사용:

```bash
python visualize_logs.py --log_file logs/training_YYYYMMDD_HHMMSS.json
```

시각화 결과는 `visualizations/` 디렉토리에 저장됩니다.

## 맥북 최적화 팁

1. **배치 크기 조정**: 메모리 부족 시 `config.py`에서 `BATCH_SIZE`를 줄이세요 (예: 16 또는 8)

2. **이미지 크기**: 처음에는 `IMAGE_SIZE=64`로 시작하고, 나중에 128로 늘릴 수 있습니다

3. **MPS 가속**: PyTorch가 MPS (Metal Performance Shaders)를 자동으로 사용하여 GPU 가속을 활용합니다

4. **학습 시간**: 4000개 이미지로 학습하는 경우, 맥북에서 수 시간이 소요될 수 있습니다

## 모니터링

학습 중 다음을 확인하세요:
- `samples/` 디렉토리의 샘플 이미지 품질
- `training_losses.png`의 손실 그래프
- Generator와 Discriminator 손실이 균형을 이루는지 확인

## 문제 해결

- **메모리 부족**: `BATCH_SIZE`를 줄이거나 `IMAGE_SIZE`를 64로 설정
- **이미지가 로드되지 않음**: `config.py`의 `DATA_DIR` 경로 확인
- **학습이 너무 느림**: `IMAGE_SIZE`를 64로 줄이거나 `BATCH_SIZE`를 늘림

## 참고사항

- DCGAN은 안정적인 학습을 위해 Generator와 Discriminator를 균형있게 학습해야 합니다
- 학습 초기에는 생성된 이미지가 노이즈처럼 보일 수 있으며, 학습이 진행될수록 개선됩니다
- 최소 100-200 에포크 이상 학습하는 것을 권장합니다

