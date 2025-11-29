"""
배치 사이즈 최적화 스크립트
메모리와 데이터셋 크기에 맞는 최적의 배치 사이즈를 찾습니다.
"""
import torch
import os
from data.dataset import get_dataloader
import config


def find_optimal_batch_size(start_batch_size=64, max_batch_size=256):
    """
    최적의 배치 사이즈 찾기
    
    Args:
        start_batch_size: 시작 배치 사이즈
        max_batch_size: 최대 배치 사이즈
    """
    device = config.DEVICE
    print(f"사용 디바이스: {device}")
    print(f"데이터 경로: {config.DATA_DIR}\n")
    
    # 데이터셋 확인
    if not os.path.isdir(config.DATA_DIR):
        print(f"오류: {config.DATA_DIR} 디렉토리가 존재하지 않습니다!")
        return None
    
    # 이미지 파일 개수 확인
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    image_count = sum(1 for f in os.listdir(config.DATA_DIR) 
                     if f.lower().endswith(image_extensions))
    
    if image_count == 0:
        print(f"오류: {config.DATA_DIR}에 이미지가 없습니다!")
        return None
    
    print(f"이미지 개수: {image_count}")
    print(f"이미지 사이즈: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}\n")
    
    # 배치 사이즈 후보들
    batch_sizes = []
    current = start_batch_size
    while current <= max_batch_size and current <= image_count:
        batch_sizes.append(current)
        current *= 2  # 64, 128, 256...
    
    # 역순으로 테스트 (큰 것부터)
    batch_sizes.reverse()
    
    print("배치 사이즈 최적화 시작...\n")
    
    optimal_batch_size = None
    
    for batch_size in batch_sizes:
        try:
            print(f"테스트 중: batch_size={batch_size}...", end=" ")
            
            # 데이터로더 생성
            dataloader = get_dataloader(
                root_dir=config.DATA_DIR,
                image_size=config.IMAGE_SIZE,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0
            )
            
            # 더미 모델들로 메모리 테스트
            from models.gan import Generator, Discriminator
            
            generator = Generator(
                latent_dim=config.LATENT_DIM,
                feature_maps=config.GEN_FEATURES,
                num_channels=3
            ).to(device)
            
            discriminator = Discriminator(
                feature_maps=config.DISC_FEATURES,
                num_channels=3
            ).to(device)
            
            # 한 배치 테스트
            real_images = next(iter(dataloader)).to(device)
            noise = torch.randn(batch_size, config.LATENT_DIM, 1, 1, device=device)
            
            # Forward pass 테스트
            fake_images = generator(noise)
            _ = discriminator(real_images)
            _ = discriminator(fake_images)
            
            # 메모리 정리
            del generator, discriminator, real_images, fake_images, noise
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            print("✓ 성공!")
            optimal_batch_size = batch_size
            break  # 성공한 최대 배치 사이즈 사용
            
        except RuntimeError as e:
            if "out of memory" in str(e) or "memory" in str(e).lower():
                print(f"✗ 메모리 부족")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            else:
                print(f"✗ 오류: {e}")
                break
    
    if optimal_batch_size is None:
        # 가장 작은 배치 사이즈로 재시도
        print("\n큰 배치 사이즈가 실패했습니다. 작은 값으로 재시도...")
        for batch_size in [32, 16, 8, 4]:
            try:
                print(f"테스트 중: batch_size={batch_size}...", end=" ")
                dataloader = get_dataloader(
                    root_dir=config.DATA_DIR,
                    image_size=config.IMAGE_SIZE,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=0
                )
                _ = next(iter(dataloader))
                print("✓ 성공!")
                optimal_batch_size = batch_size
                break
            except Exception as e:
                print(f"✗ 실패: {e}")
                continue
    
    if optimal_batch_size:
        print(f"\n{'='*50}")
        print(f"최적 배치 사이즈: {optimal_batch_size}")
        print(f"{'='*50}\n")
        
        # 추천 사항 출력
        num_batches = image_count // optimal_batch_size
        print(f"추천 설정:")
        print(f"  - BATCH_SIZE = {optimal_batch_size}")
        print(f"  - IMAGE_SIZE = {config.IMAGE_SIZE}")
        print(f"  - 배치 개수: 약 {num_batches}개/에포크")
        print(f"\nconfig.py에서 BATCH_SIZE를 {optimal_batch_size}로 설정하세요!")
        
        return optimal_batch_size
    else:
        print("\n오류: 적절한 배치 사이즈를 찾을 수 없습니다.")
        return None


if __name__ == "__main__":
    find_optimal_batch_size(start_batch_size=64, max_batch_size=256)

