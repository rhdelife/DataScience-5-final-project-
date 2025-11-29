"""
학습 로그 시각화 스크립트
"""
import os
import csv
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime


def load_csv_logs(csv_path):
    """CSV 파일에서 로그 로드"""
    logs = {
        'epoch': [],
        'iteration': [],
        'generator_loss': [],
        'discriminator_loss': [],
        'd_loss_real': [],
        'd_loss_fake': [],
    }
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            logs['epoch'].append(int(row['epoch']))
            logs['iteration'].append(int(row['iteration']))
            logs['generator_loss'].append(float(row['generator_loss']))
            logs['discriminator_loss'].append(float(row['discriminator_loss']))
            
            if row.get('d_loss_real') and row['d_loss_real']:
                logs['d_loss_real'].append(float(row['d_loss_real']))
            else:
                logs['d_loss_real'].append(None)
                
            if row.get('d_loss_fake') and row['d_loss_fake']:
                logs['d_loss_fake'].append(float(row['d_loss_fake']))
            else:
                logs['d_loss_fake'].append(None)
    
    return logs


def load_json_logs(json_path):
    """JSON 파일에서 로그 로드"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logs = data['logs']
    
    return {
        'epoch': [log['epoch'] for log in logs],
        'iteration': [log['iteration'] for log in logs],
        'generator_loss': [log['generator_loss'] for log in logs],
        'discriminator_loss': [log['discriminator_loss'] for log in logs],
        'd_loss_real': [log.get('d_loss_real') for log in logs],
        'd_loss_fake': [log.get('d_loss_fake') for log in logs],
    }


def plot_training_curves(logs, save_path='training_curves.png'):
    """학습 곡선 시각화"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    iterations = logs['iteration']
    g_losses = logs['generator_loss']
    d_losses = logs['discriminator_loss']
    
    # 1. 전체 손실 곡선 (Iteration 기준)
    axes[0, 0].plot(iterations, g_losses, label='Generator Loss', alpha=0.7, linewidth=1)
    axes[0, 0].plot(iterations, d_losses, label='Discriminator Loss', alpha=0.7, linewidth=1)
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Losses (by Iteration)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 에포크별 평균 손실
    epochs = np.array(logs['epoch'])
    unique_epochs = np.unique(epochs)
    
    avg_g_losses = []
    avg_d_losses = []
    
    for epoch in unique_epochs:
        mask = epochs == epoch
        avg_g_losses.append(np.mean(np.array(g_losses)[mask]))
        avg_d_losses.append(np.mean(np.array(d_losses)[mask]))
    
    axes[0, 1].plot(unique_epochs, avg_g_losses, label='Avg Generator Loss', marker='o', markersize=3)
    axes[0, 1].plot(unique_epochs, avg_d_losses, label='Avg Discriminator Loss', marker='s', markersize=3)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Average Loss')
    axes[0, 1].set_title('Average Losses per Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 이동 평균 손실 (더 부드러운 곡선)
    window_size = min(100, len(iterations) // 10)
    if window_size > 1:
        g_smooth = np.convolve(g_losses, np.ones(window_size)/window_size, mode='valid')
        d_smooth = np.convolve(d_losses, np.ones(window_size)/window_size, mode='valid')
        smooth_iterations = iterations[window_size-1:]
        
        axes[1, 0].plot(smooth_iterations, g_smooth, label=f'Generator Loss (MA{window_size})', linewidth=2)
        axes[1, 0].plot(smooth_iterations, d_smooth, label=f'Discriminator Loss (MA{window_size})', linewidth=2)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Loss (Moving Average)')
        axes[1, 0].set_title(f'Smoothed Losses (Moving Average, window={window_size})')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 손실 분포 히스토그램
    axes[1, 1].hist(g_losses, bins=50, alpha=0.6, label='Generator Loss', color='blue')
    axes[1, 1].hist(d_losses, bins=50, alpha=0.6, label='Discriminator Loss', color='orange')
    axes[1, 1].set_xlabel('Loss Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Loss Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"시각화 저장: {save_path}")


def plot_detailed_losses(logs, save_path='detailed_losses.png'):
    """상세 손실 분석 (D_loss_real, D_loss_fake 포함)"""
    if not any(logs['d_loss_real']) and not any(logs['d_loss_fake']):
        print("상세 손실 데이터가 없습니다. 기본 시각화만 생성합니다.")
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    iterations = logs['iteration']
    
    # D_loss_real과 D_loss_fake가 있는 경우만
    d_real = [x for x in logs['d_loss_real'] if x is not None]
    d_fake = [x for x in logs['d_loss_fake'] if x is not None]
    
    if d_real and d_fake:
        real_iter = [iterations[i] for i, x in enumerate(logs['d_loss_real']) if x is not None]
        fake_iter = [iterations[i] for i, x in enumerate(logs['d_loss_fake']) if x is not None]
        
        axes[0].plot(real_iter, d_real, label='D Loss (Real)', alpha=0.7, color='green')
        axes[0].plot(fake_iter, d_fake, label='D Loss (Fake)', alpha=0.7, color='red')
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Discriminator Loss Breakdown')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    # G vs D 손실 비교
    axes[1].plot(logs['iteration'], logs['generator_loss'], label='Generator Loss', alpha=0.7)
    axes[1].plot(logs['iteration'], logs['discriminator_loss'], label='Discriminator Loss', alpha=0.7)
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Generator vs Discriminator Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"상세 시각화 저장: {save_path}")


def print_statistics(logs):
    """통계 정보 출력"""
    g_losses = np.array(logs['generator_loss'])
    d_losses = np.array(logs['discriminator_loss'])
    
    print("\n" + "="*50)
    print("학습 통계")
    print("="*50)
    print(f"총 반복 횟수: {len(logs['iteration'])}")
    print(f"총 에포크: {max(logs['epoch'])}")
    print(f"\nGenerator Loss:")
    print(f"  평균: {np.mean(g_losses):.4f}")
    print(f"  최소: {np.min(g_losses):.4f}")
    print(f"  최대: {np.max(g_losses):.4f}")
    print(f"  표준편차: {np.std(g_losses):.4f}")
    print(f"\nDiscriminator Loss:")
    print(f"  평균: {np.mean(d_losses):.4f}")
    print(f"  최소: {np.min(d_losses):.4f}")
    print(f"  최대: {np.max(d_losses):.4f}")
    print(f"  표준편차: {np.std(d_losses):.4f}")
    print("="*50 + "\n")


def main():
    parser = argparse.ArgumentParser(description='학습 로그 시각화')
    parser.add_argument('--log_file', type=str, required=True,
                       help='CSV 또는 JSON 로그 파일 경로')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='시각화 결과 저장 디렉토리 (기본값: visualizations)')
    parser.add_argument('--format', type=str, choices=['csv', 'json', 'auto'],
                       default='auto', help='로그 파일 형식 (auto: 자동 감지)')
    
    args = parser.parse_args()
    
    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 파일 형식 자동 감지
    if args.format == 'auto':
        if args.log_file.endswith('.csv'):
            args.format = 'csv'
        elif args.log_file.endswith('.json'):
            args.format = 'json'
        else:
            print("오류: 파일 형식을 자동으로 감지할 수 없습니다. --format 옵션을 지정해주세요.")
            return
    
    # 로그 로드
    print(f"로그 파일 로드 중: {args.log_file}")
    try:
        if args.format == 'csv':
            logs = load_csv_logs(args.log_file)
        else:
            logs = load_json_logs(args.log_file)
    except Exception as e:
        print(f"오류: 로그 파일을 로드할 수 없습니다: {e}")
        return
    
    print(f"로드된 로그: {len(logs['iteration'])}개 항목")
    
    # 통계 출력
    print_statistics(logs)
    
    # 시각화 생성
    base_name = os.path.splitext(os.path.basename(args.log_file))[0]
    
    curve_path = os.path.join(args.output_dir, f'{base_name}_curves.png')
    detailed_path = os.path.join(args.output_dir, f'{base_name}_detailed.png')
    
    plot_training_curves(logs, save_path=curve_path)
    plot_detailed_losses(logs, save_path=detailed_path)
    
    print(f"\n모든 시각화가 {args.output_dir} 디렉토리에 저장되었습니다.")


if __name__ == "__main__":
    main()

