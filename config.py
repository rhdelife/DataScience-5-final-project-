"""
GAN 모델 설정 파일
"""
import torch

# 디바이스 설정
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# 데이터 설정
DATA_DIR = None  # None이면 Kaggle 데이터셋 자동 다운로드 및 사용
USE_KAGGLE = True  # Kaggle 데이터셋 사용 여부
KAGGLE_DATASET = "sivarazadi/wikiart-art-movementsstyles"  # Kaggle 데이터셋 이름
IMAGE_SIZE = 64  # 이미지 크기 (64x64 또는 128x128 권장)
BATCH_SIZE = 32  # 배치 크기 (맥북 메모리에 따라 조정 가능, find_optimal_batch_size.py로 최적화 가능)

# 모델 설정
LATENT_DIM = 100  # 잠재 벡터 차원
GEN_FEATURES = 64  # Generator 특징 맵 수
DISC_FEATURES = 64  # Discriminator 특징 맵 수

# 학습 설정
NUM_EPOCHS = 200  # 에포크 수
LEARNING_RATE_G = 0.0002  # Generator 학습률
LEARNING_RATE_D = 0.0002  # Discriminator 학습률
BETA1 = 0.5  # Adam 옵티마이저 beta1
BETA2 = 0.999  # Adam 옵티마이저 beta2
LABEL_SMOOTHING = 0.1  # 레이블 스무딩 (0.0~1.0, 0.1이면 real_label=0.9, fake_label=0.1)

# 저장 설정
SAVE_DIR = "checkpoints"  # 체크포인트 저장 디렉토리
SAMPLE_DIR = "samples"  # 생성된 이미지 샘플 저장 디렉토리
LOG_DIR = "logs"  # 로그 파일 저장 디렉토리
SAVE_INTERVAL = 10  # 몇 에포크마다 저장할지

# 로깅 설정
PRINT_INTERVAL = 100  # 몇 배치마다 로그 출력할지

