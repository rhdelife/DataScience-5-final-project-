"""
학습 로그 기록 및 저장 모듈
"""
import os
import csv
import json
from datetime import datetime
from collections import defaultdict


class TrainingLogger:
    """학습 로그를 기록하고 저장하는 클래스"""
    
    def __init__(self, log_dir='logs'):
        """
        Args:
            log_dir: 로그를 저장할 디렉토리
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # 타임스탬프로 고유한 세션 이름 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_name = f"training_{timestamp}"
        
        # CSV 파일 경로
        self.csv_path = os.path.join(log_dir, f"{self.session_name}.csv")
        self.json_path = os.path.join(log_dir, f"{self.session_name}.json")
        
        # 로그 데이터 저장소
        self.logs = []
        
        # CSV 헤더 작성
        self._init_csv()
        
        print(f"로그 저장 위치: {self.csv_path}")
        print(f"JSON 저장 위치: {self.json_path}")
    
    def _init_csv(self):
        """CSV 파일 헤더 초기화"""
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'epoch', 'iteration', 'batch_idx',
                'generator_loss', 'discriminator_loss',
                'd_loss_real', 'd_loss_fake', 'g_loss_value'
            ])
    
    def log(self, epoch, iteration, batch_idx, loss_g, loss_d, 
            d_loss_real=None, d_loss_fake=None, g_loss_value=None):
        """
        로그 기록
        
        Args:
            epoch: 현재 에포크
            iteration: 전체 반복 횟수
            batch_idx: 배치 인덱스
            loss_g: Generator 손실
            loss_d: Discriminator 손실
            d_loss_real: Discriminator 진짜 이미지 손실 (선택)
            d_loss_fake: Discriminator 가짜 이미지 손실 (선택)
            g_loss_value: Generator 손실 값 (선택)
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        log_entry = {
            'timestamp': timestamp,
            'epoch': epoch,
            'iteration': iteration,
            'batch_idx': batch_idx,
            'generator_loss': float(loss_g),
            'discriminator_loss': float(loss_d),
            'd_loss_real': float(d_loss_real) if d_loss_real is not None else None,
            'd_loss_fake': float(d_loss_fake) if d_loss_fake is not None else None,
            'g_loss_value': float(g_loss_value) if g_loss_value is not None else None,
        }
        
        self.logs.append(log_entry)
        
        # CSV에 즉시 기록 (파일이 항상 최신 상태 유지)
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                log_entry['timestamp'],
                log_entry['epoch'],
                log_entry['iteration'],
                log_entry['batch_idx'],
                log_entry['generator_loss'],
                log_entry['discriminator_loss'],
                log_entry['d_loss_real'] if log_entry['d_loss_real'] is not None else '',
                log_entry['d_loss_fake'] if log_entry['d_loss_fake'] is not None else '',
                log_entry['g_loss_value'] if log_entry['g_loss_value'] is not None else '',
            ])
    
    def log_epoch_summary(self, epoch, avg_g_loss, avg_d_loss, total_batches):
        """에포크 종료 시 요약 정보 기록"""
        summary = {
            'epoch': epoch,
            'avg_generator_loss': float(avg_g_loss),
            'avg_discriminator_loss': float(avg_d_loss),
            'total_batches': total_batches,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        summary_path = os.path.join(self.log_dir, f"{self.session_name}_epoch_summary.json")
        
        # 기존 요약이 있으면 읽고, 없으면 새로 생성
        if os.path.exists(summary_path):
            with open(summary_path, 'r', encoding='utf-8') as f:
                summaries = json.load(f)
        else:
            summaries = []
        
        summaries.append(summary)
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summaries, f, indent=2, ensure_ascii=False)
    
    def save_json(self):
        """모든 로그를 JSON 파일로 저장"""
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'session_name': self.session_name,
                'total_logs': len(self.logs),
                'logs': self.logs
            }, f, indent=2, ensure_ascii=False)
    
    def get_csv_path(self):
        """CSV 파일 경로 반환"""
        return self.csv_path
    
    def get_session_name(self):
        """세션 이름 반환"""
        return self.session_name

