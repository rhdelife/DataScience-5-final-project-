"""
학습된 모델로 이미지 생성 스크립트
"""
import torch
import argparse
from models.gan import Generator
from utils import save_samples
import config


def generate_images(checkpoint_path, num_images=64, output_dir='generated'):
    """학습된 모델로 이미지 생성"""
    
    device = config.DEVICE
    print(f"사용 디바이스: {device}")
    
    # Generator 모델 생성
    generator = Generator(
        latent_dim=config.LATENT_DIM,
        feature_maps=config.GEN_FEATURES,
        num_channels=3
    ).to(device)
    
    # 체크포인트 로드
    print(f"체크포인트 로드 중: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    
    print(f"에포크 {checkpoint['epoch']} 모델 로드 완료")
    
    # 이미지 생성
    print(f"{num_images}개의 이미지 생성 중...")
    with torch.no_grad():
        noise = torch.randn(num_images, config.LATENT_DIM, 1, 1, device=device)
        fake_images = generator(noise)
        
        # 저장
        import os
        os.makedirs(output_dir, exist_ok=True)
        import torchvision.utils as vutils
        
        filepath = f'{output_dir}/generated_images.png'
        vutils.save_image(
            fake_images,
            filepath,
            normalize=True,
            nrow=8,
            value_range=(-1, 1)
        )
    
    print(f"이미지 저장 완료: {filepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='GAN 이미지 생성')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='체크포인트 파일 경로')
    parser.add_argument('--num_images', type=int, default=64,
                       help='생성할 이미지 수 (기본값: 64)')
    parser.add_argument('--output_dir', type=str, default='generated',
                       help='출력 디렉토리 (기본값: generated)')
    
    args = parser.parse_args()
    
    generate_images(args.checkpoint, args.num_images, args.output_dir)

