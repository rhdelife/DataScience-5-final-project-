# DCGAN 이미지 생성

데이터사이언스개론 5조 최종 프로젝트예요. PyTorch로 DCGAN을 구현하고 64×64 이미지를 생성하도록 학습하는 코드예요.

## 구성

100차원 노이즈를 받는 Generator가 이미지를 만들고, Discriminator가 진짜와 가짜를 가려내며 함께 학습해요.

| 파일 | 하는 일 |
|---|---|
| `models/gan.py` | Generator와 Discriminator |
| `data/dataset.py` | 데이터 내려받기와 전처리 |
| `train.py` | 학습, 체크포인트와 샘플 저장 |
| `generate.py` | 학습한 모델로 이미지 생성 |
| `find_optimal_batch_size.py` | 메모리에 맞는 배치 크기 찾기 |
| `logger.py`, `visualize_logs.py` | 학습 기록 저장과 그래프 |
| `config.py` | 데이터, 모델, 학습 설정 |

## 데이터

기본 설정은 Kaggle의 [WikiArt](https://www.kaggle.com/datasets/sivarazadi/wikiart-art-movementsstyles) 그림 데이터를 자동으로 내려받아요. 용량이 크니 저장 공간을 먼저 확인하세요. 다른 이미지를 쓰려면 `config.py`에서 `USE_KAGGLE`을 끄고 `DATA_DIR`에 폴더를 적으면 돼요.

[발표 문서](Presentation_Document.md)는 인물사진 데이터를 기준으로 쓴 글이라 지금 코드의 기본 데이터와 달라요. 모델 구조와 학습 방식 설명은 참고할 수 있어요.

## 실행하기

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python find_optimal_batch_size.py   # 선택
python train.py
python generate.py --checkpoint checkpoints/checkpoint_epoch_200.pth --num_images 64
```

CUDA나 Apple 실리콘의 MPS가 있으면 자동으로 써요. 학습 결과는 `checkpoints/`, `samples/`, `logs/`에 저장돼요.
