"""
데이터셋 로더
WikiArt 이미지를 로드하고 전처리합니다.
"""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import kagglehub


def download_kaggle_dataset(dataset_name="sivarazadi/wikiart-art-movementsstyles"):
    """
    Kaggle 데이터셋 다운로드
    
    Args:
        dataset_name: Kaggle 데이터셋 이름
    
    Returns:
        데이터셋 경로
    """
    print(f"Kaggle 데이터셋 다운로드 중: {dataset_name}")
    path = kagglehub.dataset_download(dataset_name)
    print(f"데이터셋 다운로드 완료. 경로: {path}")
    return path


class WikiArtDataset(Dataset):
    """WikiArt 이미지 데이터셋"""
    
    def __init__(self, root_dir, image_size=64, transform=None, recursive=True):
        """
        Args:
            root_dir: 이미지가 있는 디렉토리 경로
            image_size: 리사이즈할 이미지 크기
            transform: 추가 변환 (None이면 기본 변환 사용)
            recursive: 하위 디렉토리까지 재귀적으로 탐색할지 여부
        """
        self.root_dir = root_dir
        self.image_size = image_size
        
        # 지원하는 이미지 확장자
        self.image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
        # 이미지 파일 목록 가져오기
        self.image_files = []
        if os.path.isdir(root_dir):
            if recursive:
                # 재귀적으로 모든 하위 디렉토리 탐색
                for root, dirs, files in os.walk(root_dir):
                    for file in files:
                        if file.lower().endswith(self.image_extensions):
                            self.image_files.append(os.path.join(root, file))
            else:
                # 현재 디렉토리만 탐색
                for file in os.listdir(root_dir):
                    if file.lower().endswith(self.image_extensions):
                        self.image_files.append(os.path.join(root_dir, file))
        
        # 기본 변환 설정
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # [-1, 1] 범위로 정규화
            ])
        else:
            self.transform = transform
        
        print(f"로드된 이미지 수: {len(self.image_files)}")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img_path = self.image_files[idx]
        
        try:
            # 이미지 로드 및 RGB 변환
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
            return image
        except Exception as e:
            print(f"이미지 로드 오류 ({img_path}): {e}")
            # 오류 발생 시 검은 이미지 반환
            return torch.zeros(3, self.image_size, self.image_size)


# 하위 호환성을 위한 별칭
FaceDataset = WikiArtDataset


def get_dataloader(root_dir=None, image_size=64, batch_size=32, shuffle=True, num_workers=0, use_kaggle=True, dataset_name="sivarazadi/wikiart-art-movementsstyles"):
    """
    DataLoader 생성
    
    Args:
        root_dir: 이미지 디렉토리 경로 (None이면 Kaggle 데이터셋 사용)
        image_size: 이미지 크기
        batch_size: 배치 크기
        shuffle: 셔플 여부
        num_workers: 데이터 로딩 워커 수 (맥북에서는 0 권장)
        use_kaggle: Kaggle 데이터셋 사용 여부
        dataset_name: Kaggle 데이터셋 이름
    
    Returns:
        DataLoader 객체
    """
    # Kaggle 데이터셋 다운로드 및 사용
    if use_kaggle and root_dir is None:
        root_dir = download_kaggle_dataset(dataset_name)
    
    dataset = WikiArtDataset(root_dir, image_size=image_size, recursive=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    return dataloader

