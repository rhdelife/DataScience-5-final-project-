"""
GAN 모델 학습 스크립트
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import config
from models.gan import Generator, Discriminator, weights_init
from data.dataset import get_dataloader
from utils import save_checkpoint, save_samples, plot_losses
from logger import TrainingLogger


def train():
    """GAN 모델 학습"""
    
    # 디렉토리 생성
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    os.makedirs(config.SAMPLE_DIR, exist_ok=True)
    
    # 로거 초기화
    logger = TrainingLogger(log_dir=config.LOG_DIR)
    
    # 디바이스 설정
    device = config.DEVICE
    print(f"사용 디바이스: {device}")
    
    # 데이터 로더 생성
    print(f"데이터 로딩 중...")
    if config.USE_KAGGLE:
        print(f"Kaggle 데이터셋 사용: {config.KAGGLE_DATASET}")
    else:
        print(f"로컬 데이터 경로: {config.DATA_DIR}")
    dataloader = get_dataloader(
        root_dir=config.DATA_DIR,
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # 맥북에서는 0 권장
        use_kaggle=config.USE_KAGGLE,
        dataset_name=config.KAGGLE_DATASET
    )
    
    if len(dataloader.dataset) == 0:
        print(f"오류: {config.DATA_DIR} 디렉토리에 이미지가 없습니다!")
        print("데이터 디렉토리 경로를 config.py의 DATA_DIR에 올바르게 설정해주세요.")
        return
    
    print(f"총 {len(dataloader.dataset)}개의 이미지 로드됨")
    
    # 모델 생성
    generator = Generator(
        latent_dim=config.LATENT_DIM,
        feature_maps=config.GEN_FEATURES,
        num_channels=3
    ).to(device)
    
    discriminator = Discriminator(
        feature_maps=config.DISC_FEATURES,
        num_channels=3
    ).to(device)
    
    # 가중치 초기화
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    
    # 손실 함수
    criterion = nn.BCELoss()
    
    # 옵티마이저
    optimizer_g = optim.Adam(
        generator.parameters(),
        lr=config.LEARNING_RATE_G,
        betas=(config.BETA1, config.BETA2)
    )
    
    optimizer_d = optim.Adam(
        discriminator.parameters(),
        lr=config.LEARNING_RATE_D,
        betas=(config.BETA1, config.BETA2)
    )
    
    # 고정된 노이즈 (샘플 생성용)
    fixed_noise = torch.randn(64, config.LATENT_DIM, 1, 1, device=device)
    
    # 손실 기록
    g_losses = []
    d_losses = []
    
    # 학습 시작
    print("\n학습 시작!")
    print(f"에포크 수: {config.NUM_EPOCHS}")
    print(f"배치 크기: {config.BATCH_SIZE}")
    print(f"이미지 크기: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}\n")
    
    iteration = 0
    
    for epoch in range(config.NUM_EPOCHS):
        # 진행률 표시
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")
        
        for i, real_images in enumerate(pbar):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            
            # 진짜/가짜 레이블 (레이블 스무딩 적용)
            # real_label: 1.0 -> (1.0 - LABEL_SMOOTHING)
            # fake_label: 0.0 -> LABEL_SMOOTHING
            real_label = torch.full((batch_size,), 1.0 - config.LABEL_SMOOTHING, device=device)
            fake_label = torch.full((batch_size,), config.LABEL_SMOOTHING, device=device)
            
            # ============================================
            # Discriminator 학습
            # ============================================
            discriminator.zero_grad()
            
            # 진짜 이미지에 대한 판별
            output_real = discriminator(real_images)
            loss_d_real = criterion(output_real, real_label)
            
            # 가짜 이미지 생성 및 판별
            noise = torch.randn(batch_size, config.LATENT_DIM, 1, 1, device=device)
            fake_images = generator(noise)
            output_fake = discriminator(fake_images.detach())
            loss_d_fake = criterion(output_fake, fake_label)
            
            # Discriminator 손실
            loss_d = (loss_d_real + loss_d_fake) / 2
            loss_d.backward()
            optimizer_d.step()
            
            # ============================================
            # Generator 학습
            # ============================================
            generator.zero_grad()
            
            # 가짜 이미지로 Generator 학습 (Discriminator를 속이도록)
            output_fake = discriminator(fake_images)
            loss_g = criterion(output_fake, real_label)
            loss_g.backward()
            optimizer_g.step()
            
            # 손실 기록
            g_losses.append(loss_g.item())
            d_losses.append(loss_d.item())
            
            # 로그 기록
            logger.log(
                epoch=epoch + 1,
                iteration=iteration + 1,
                batch_idx=i,
                loss_g=loss_g.item(),
                loss_d=loss_d.item(),
                d_loss_real=loss_d_real.item(),
                d_loss_fake=loss_d_fake.item(),
                g_loss_value=loss_g.item()
            )
            
            # 진행률 업데이트
            pbar.set_postfix({
                'G_loss': f'{loss_g.item():.4f}',
                'D_loss': f'{loss_d.item():.4f}'
            })
            
            iteration += 1
            
            # 주기적으로 샘플 저장
            if iteration % config.PRINT_INTERVAL == 0:
                with torch.no_grad():
                    fake_samples = generator(fixed_noise)
                    save_samples(generator, device, epoch, num_samples=64, 
                               save_dir=config.SAMPLE_DIR, latent_dim=config.LATENT_DIM)
        
        # 에포크 종료 시
        # 에포크별 평균 손실 계산
        epoch_g_losses = [g_losses[j] for j in range(len(g_losses) - len(dataloader), len(g_losses))]
        epoch_d_losses = [d_losses[j] for j in range(len(d_losses) - len(dataloader), len(d_losses))]
        avg_g_loss = sum(epoch_g_losses) / len(epoch_g_losses) if epoch_g_losses else 0
        avg_d_loss = sum(epoch_d_losses) / len(epoch_d_losses) if epoch_d_losses else 0
        
        print(f"\nEpoch {epoch+1} 완료 - G_loss: {loss_g.item():.4f}, D_loss: {loss_d.item():.4f}")
        print(f"  평균 G_loss: {avg_g_loss:.4f}, 평균 D_loss: {avg_d_loss:.4f}")
        
        # 에포크 요약 로그 저장
        logger.log_epoch_summary(epoch + 1, avg_g_loss, avg_d_loss, len(dataloader))
        
        # 주기적으로 체크포인트 저장
        if (epoch + 1) % config.SAVE_INTERVAL == 0:
            save_checkpoint(
                generator, discriminator,
                optimizer_g, optimizer_d,
                epoch + 1,
                loss_g.item(),
                loss_d.item(),
                config.SAVE_DIR
            )
            save_samples(generator, device, epoch + 1, num_samples=64,
                        save_dir=config.SAMPLE_DIR, latent_dim=config.LATENT_DIM)
    
    # 최종 저장
    print("\n학습 완료!")
    save_checkpoint(
        generator, discriminator,
        optimizer_g, optimizer_d,
        config.NUM_EPOCHS,
        loss_g.item(),
        loss_d.item(),
        config.SAVE_DIR
    )
    save_samples(generator, device, config.NUM_EPOCHS, num_samples=64,
                save_dir=config.SAMPLE_DIR, latent_dim=config.LATENT_DIM)
    plot_losses(g_losses, d_losses, save_path='training_losses.png')
    
    # 최종 로그 저장
    logger.save_json()
    
    print(f"\n체크포인트 저장 위치: {config.SAVE_DIR}")
    print(f"샘플 이미지 저장 위치: {config.SAMPLE_DIR}")
    print(f"로그 파일 위치: {logger.get_csv_path()}")
    print(f"\n로그 시각화 실행:")
    print(f"  python visualize_logs.py --log_file {logger.get_csv_path()}")


if __name__ == "__main__":
    train()

