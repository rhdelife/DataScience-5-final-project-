# GAN 인물사진 생성 프로젝트 - 발표 자료

## 1. 프로젝트 개요

### 목표
- **DCGAN (Deep Convolutional Generative Adversarial Network)**을 사용하여 인물사진을 생성
- 약 4,000장의 실제 인물사진 데이터로 학습
- 새로운 가상 인물 이미지를 생성하는 생성 모델 구현

### 기술 스택
- **Framework**: PyTorch
- **언어**: Python 3
- **하드웨어**: 맥북 (MPS 가속 활용)
- **데이터**: 인물사진 4,000장 (64x64 또는 128x128 해상도)

---

## 2. GAN (Generative Adversarial Network) 기본 개념

### 2.1 GAN의 핵심 아이디어

GAN은 **두 개의 신경망이 서로 경쟁하며 학습**하는 생성 모델입니다.

```
Generator (생성자)          Discriminator (판별자)
     |                          |
  가짜 이미지 생성  ────>   진짜/가짜 판별
     |                          |
  학습 목표:                  학습 목표:
  Discriminator를 속이기     Generator의 가짜 이미지 구별
```

### 2.2 제로섬 게임 (Zero-Sum Game)

- Generator가 성공하면 = Discriminator의 손실
- Discriminator가 성공하면 = Generator의 손실
- **균형점(Nash Equilibrium)**에 도달할 때까지 학습

### 2.3 수식적 표현

**Generator 목표:**
```
min_G  max_D  V(D, G) = E[log D(x)] + E[log(1 - D(G(z)))]
```

**Discriminator 목표:**
```
max_D  E[log D(x)] + E[log(1 - D(G(z)))]
```

여기서:
- `x`: 실제 이미지 (real data)
- `z`: 잠재 벡터 (latent noise)
- `G(z)`: Generator가 생성한 가짜 이미지
- `D(x)`: Discriminator가 진짜라고 판별할 확률
- `D(G(z))`: Discriminator가 가짜 이미지를 진짜라고 판별할 확률

---

## 3. DCGAN 모델 구조

### 3.1 DCGAN의 특징

**DCGAN (Deep Convolutional GAN)**은 기존 GAN에 다음 개선사항을 적용했습니다:

1. **Pooling 레이어 제거**: Strided convolution 사용
2. **Batch Normalization**: 학습 안정화
3. **ReLU/LeakyReLU**: Generator는 ReLU, Discriminator는 LeakyReLU
4. **전연결층 제거**: Convolution만 사용

### 3.2 Generator (생성자) 구조

**입력**: 잠재 벡터 (Latent Vector) `z` (100차원 랜덤 노이즈)

**구조**:
```
Input: 100-dim noise vector
  ↓
ConvTranspose2d: 100 → 512 features (4x4)
  ↓ BatchNorm + ReLU
ConvTranspose2d: 512 → 256 features (8x8)
  ↓ BatchNorm + ReLU
ConvTranspose2d: 256 → 128 features (16x16)
  ↓ BatchNorm + ReLU
ConvTranspose2d: 128 → 64 features (32x32)
  ↓ BatchNorm + ReLU
ConvTranspose2d: 64 → 3 channels (64x64)
  ↓ Tanh
Output: 3x64x64 RGB 이미지
```

**핵심 레이어**:
- **ConvTranspose2d**: 업샘플링을 통한 이미지 생성
- **BatchNorm**: 각 레이어에서 정규화로 학습 안정화
- **ReLU**: 비선형 활성화 함수
- **Tanh**: 출력값을 [-1, 1] 범위로 제한

### 3.3 Discriminator (판별자) 구조

**입력**: 이미지 (3x64x64 RGB)

**구조**:
```
Input: 3x64x64 RGB 이미지
  ↓
Conv2d: 3 → 64 channels (32x32)
  ↓ LeakyReLU
Conv2d: 64 → 128 channels (16x16)
  ↓ BatchNorm + LeakyReLU
Conv2d: 128 → 256 channels (8x8)
  ↓ BatchNorm + LeakyReLU
Conv2d: 256 → 512 channels (4x4)
  ↓ BatchNorm + LeakyReLU
Conv2d: 512 → 1 channel (1x1)
  ↓ Sigmoid
Output: 진짜일 확률 (0 ~ 1)
```

**핵심 레이어**:
- **Conv2d**: 이미지 특징 추출
- **LeakyReLU**: 음수 영역에서도 기울기 전달 (α=0.2)
- **Sigmoid**: 이진 분류를 위한 확률 출력

---

## 4. 학습 과정 및 작동 원리

### 4.1 학습 알고리즘

**전체 학습 과정**:

```python
for 각 에포크:
    for 각 배치:
        # 1단계: Discriminator 학습
        1. 실제 이미지로 Discriminator 학습
           - 목표: 진짜 이미지를 1로 판별
        2. Generator로 가짜 이미지 생성
        3. 가짜 이미지로 Discriminator 학습
           - 목표: 가짜 이미지를 0으로 판별
        
        # 2단계: Generator 학습
        4. Generator로 가짜 이미지 생성
        5. Discriminator로 판별 (가중치 고정)
        6. Generator 학습
           - 목표: Discriminator를 속여서 1로 판별하게 만들기
```

### 4.2 손실 함수

**Binary Cross Entropy Loss (BCE Loss)** 사용:

```
Loss_D = -[log(D(real)) + log(1 - D(G(z)))]
Loss_G = -[log(D(G(z)))]
```

**학습 목표**:
- Discriminator: `Loss_D` 최소화 → 진짜와 가짜를 정확히 구별
- Generator: `Loss_G` 최소화 → Discriminator를 속이는 가짜 이미지 생성

### 4.3 학습 균형 (Training Balance)

**중요한 포인트**:
- Generator와 Discriminator의 학습이 **균형**을 이루어야 함
- Discriminator가 너무 강하면 → Generator가 학습하기 어려움
- Generator가 너무 강하면 → Discriminator가 학습하기 어려움

**해결 방법**:
- 학습률 조정 (예: 둘 다 0.0002)
- 번갈아가며 학습
- 배치 정규화로 안정화

---

## 5. 구현 세부사항

### 5.1 데이터 전처리

```python
변환 과정:
1. 이미지 리사이즈: 64x64 또는 128x128
2. Tensor 변환: PIL Image → PyTorch Tensor
3. 정규화: [0, 1] → [-1, 1] 범위로 변환
   - 공식: (pixel / 255.0) * 2.0 - 1.0
```

### 5.2 하이퍼파라미터

| 파라미터 | 값 | 설명 |
|---------|-----|------|
| Latent Dimension | 100 | Generator 입력 노이즈 차원 |
| Learning Rate (G) | 0.0002 | Generator 학습률 |
| Learning Rate (D) | 0.0002 | Discriminator 학습률 |
| Beta1 | 0.5 | Adam 옵티마이저 파라미터 |
| Beta2 | 0.999 | Adam 옵티마이저 파라미터 |
| Batch Size | 32-64 | 배치 크기 (메모리에 따라 조정) |
| Image Size | 64x64 | 생성 이미지 크기 |

### 5.3 가중치 초기화

```python
# 모든 Conv 레이어
weight: 평균 0, 표준편차 0.02의 정규분포로 초기화

# 모든 BatchNorm 레이어
weight: 평균 1, 표준편차 0.02의 정규분포로 초기화
bias: 0으로 초기화
```

이렇게 초기화하면 학습 초기에 안정적인 학습이 가능합니다.

---

## 6. 학습 모니터링

### 6.1 손실 값 추적

**Generator Loss**:
- 낮을수록 좋음 (Discriminator를 잘 속임)
- 너무 낮으면 → 오버피팅 가능성

**Discriminator Loss**:
- 0.5 근처에서 진동하면 → 학습이 잘 되고 있음
- 0에 가까우면 → Generator가 학습하기 어려움
- 1에 가까우면 → Discriminator가 학습이 안 됨

### 6.2 생성 이미지 품질 평가

**주관적 평가**:
- 학습 진행에 따라 점점 더 사실적인 이미지 생성
- 초기: 노이즈처럼 보임
- 중기: 얼굴 형태가 나타남
- 후기: 디테일이 향상됨

**저장 주기**:
- 매 N 에포크마다 샘플 이미지 저장
- 고정된 노이즈로 생성 → 일관성 있는 비교 가능

---

## 7. 프로젝트 구조 및 파일 설명

### 7.1 주요 파일 구조

```
ds_project/
├── models/
│   └── gan.py              # Generator & Discriminator 모델 정의
├── data/
│   └── dataset.py          # 데이터 로더 및 전처리
├── train.py                # 학습 메인 스크립트
├── generate.py             # 학습된 모델로 이미지 생성
├── logger.py               # 학습 로그 기록
├── visualize_logs.py       # 로그 시각화
├── find_optimal_batch_size.py  # 배치 사이즈 최적화
├── utils.py                # 유틸리티 함수
├── config.py               # 설정 파일
└── logs/                   # 학습 로그 저장
```

### 7.2 핵심 코드 설명

**Generator Forward Pass**:
```python
def forward(self, input):
    # input: [batch_size, 100, 1, 1]
    # output: [batch_size, 3, 64, 64]
    return self.main(input)
```

**Discriminator Forward Pass**:
```python
def forward(self, input):
    # input: [batch_size, 3, 64, 64]
    # output: [batch_size] (각 이미지의 진짜일 확률)
    return self.main(input).view(-1, 1).squeeze(1)
```

---

## 8. 학습 결과 및 평가

### 8.1 성공적인 학습의 특징

1. **손실 곡선**:
   - Generator와 Discriminator 손실이 함께 감소
   - 어느 한쪽이 지나치게 우세하지 않음

2. **생성 이미지**:
   - 얼굴의 기본 구조가 명확함
   - 다양한 얼굴 특성 학습
   - 노이즈가 줄어들고 선명도 향상

### 8.2 일반적인 문제와 해결책

**문제 1: Mode Collapse**
- 증상: Generator가 비슷한 이미지만 생성
- 해결: 학습률 조정, 다양한 데이터 증강

**문제 2: 학습 불안정**
- 증상: 손실이 발산하거나 진동
- 해결: Batch Normalization, 적절한 학습률

**문제 3: Discriminator가 너무 강함**
- 증상: Generator Loss가 계속 증가
- 해결: Discriminator 학습 횟수 감소, 학습률 조정

---

## 9. 활용 방안

### 9.1 실제 응용 분야

1. **데이터 증강**: 학습 데이터 부족 시 보완
2. **가상 아바타 생성**: 게임, VR/AR 분야
3. **프라이버시 보호**: 실제 얼굴 대신 생성 얼굴 사용
4. **예술 창작**: 새로운 얼굴 이미지 생성

### 9.2 향후 개선 방향

1. **고해상도 생성**: 128x128, 256x256로 확장
2. **조건부 GAN (cGAN)**: 특정 속성 제어 (성별, 나이 등)
3. **StyleGAN**: 더 고품질 이미지 생성
4. **다양성 향상**: 더 다양한 얼굴 특성 학습

---

## 10. 기술적 하이라이트

### 10.1 DCGAN의 주요 기술

1. **Transposed Convolution**: 업샘플링을 통한 이미지 생성
2. **Batch Normalization**: 학습 안정화 및 가속
3. **LeakyReLU**: Discriminator에서 정보 손실 방지
4. **Spectral Normalization** (선택): 추가 안정화

### 10.2 맥북에서의 최적화

- **MPS (Metal Performance Shaders)**: GPU 가속 활용
- **배치 사이즈 최적화**: 메모리에 맞게 자동 조정
- **비동기 데이터 로딩**: 학습 시간 단축

---

## 11. 참고 자료 및 수식 정리

### 11.1 핵심 수식

**Generator 손실**:
```
L_G = -log(D(G(z)))
```

**Discriminator 손실**:
```
L_D = -[log(D(x_real)) + log(1 - D(G(z)))]
```

**전체 목적 함수**:
```
min_G max_D V(D,G) = E_{x~p_data(x)}[log D(x)] + E_{z~p_z(z)}[log(1-D(G(z)))]
```

### 11.2 학습 알고리즘

```
1. 샘플링: m개의 실제 이미지 {x^1, ..., x^m}, m개의 노이즈 {z^1, ..., z^m}
2. Discriminator 업데이트: ∇_θ_d (1/m) Σ[log D(x^i) + log(1-D(G(z^i)))]
3. Generator 업데이트: ∇_θ_g (1/m) Σ[log(1-D(G(z^i)))]
4. k번 반복 (일반적으로 k=1)
```

---

## 12. 발표 요약

### 핵심 메시지

1. **GAN은 생성자와 판별자의 경쟁 학습**으로 실제와 유사한 데이터 생성
2. **DCGAN은 Convolution 기반 구조**로 이미지 생성 성능 향상
3. **균형잡힌 학습**이 안정적인 모델 학습의 핵심
4. **4,000장의 실제 데이터**로 새로운 얼굴 이미지 생성 가능

### 기술적 성과

- PyTorch로 DCGAN 모델 구현
- 실시간 로깅 및 시각화 시스템 구축
- 맥북 환경 최적화 (MPS 활용)
- 자동 배치 사이즈 최적화

---

**문서 작성일**: 2025년
**프로젝트**: GAN 인물사진 생성 모델
**버전**: 1.0

