"""
유틸리티 함수들
"""
import os
import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from PIL import Image


def save_checkpoint(generator, discriminator, g_optimizer, d_optimizer, epoch, loss_g, loss_d, save_dir):
    """체크포인트 저장"""
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'g_optimizer_state_dict': g_optimizer.state_dict(),
        'd_optimizer_state_dict': d_optimizer.state_dict(),
        'loss_g': loss_g,
        'loss_d': loss_d,
    }
    
    filepath = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth')
    torch.save(checkpoint, filepath)
    print(f"체크포인트 저장: {filepath}")


def load_checkpoint(generator, discriminator, g_optimizer, d_optimizer, checkpoint_path, device):
    """체크포인트 로드"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
    d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    print(f"체크포인트 로드: {checkpoint_path} (에포크 {epoch})")
    
    return epoch


def save_samples(generator, device, epoch, num_samples=64, save_dir='samples', latent_dim=100):
    """생성된 이미지 샘플 저장"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 노이즈 생성
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_samples, latent_dim, 1, 1, device=device)
        fake_images = generator(noise)
        
        # 이미지 저장
        filepath = os.path.join(save_dir, f'samples_epoch_{epoch}.png')
        vutils.save_image(
            fake_images,
            filepath,
            normalize=True,
            nrow=8,
            value_range=(-1, 1)
        )
    generator.train()
    print(f"샘플 이미지 저장: {filepath}")


def plot_losses(g_losses, d_losses, save_path='losses.png'):
    """손실 그래프 그리기"""
    plt.figure(figsize=(10, 5))
    plt.plot(g_losses, label='Generator Loss')
    plt.plot(d_losses, label='Discriminator Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('GAN Training Losses')
    plt.savefig(save_path)
    plt.close()
    print(f"손실 그래프 저장: {save_path}")

