import argparse
import torch
from torch.utils.data import DataLoader
from dataset import UnsupervisedDehazeDataset
from models.unet import ConditionalUNet
from models.physics import PhysicsParameterEstimator
from utils.losses import UPDLosses
from tqdm import tqdm
import os
import matplotlib.pyplot as plt  # 논문용 그래프 생성을 위해 추가
import csv                       # 로그 데이터 저장을 위해 추가
import torchvision.utils as vutils # 결과 이미지 저장을 위해 추가

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 논문에 들어갈 결과물들을 저장할 폴더 자동 생성
    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./results", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)
    
    # 데이터셋 선언
    dataset = UnsupervisedDehazeDataset(root_dir=args.data_dir, image_size=args.image_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    
    # 네트워크 생성
    E_dehaze = ConditionalUNet().to(device)
    physics_net = PhysicsParameterEstimator().to(device)
    
    # 최적화 및 손실 함수 바인딩
    optimizer = torch.optim.Adam(list(E_dehaze.parameters()) + list(physics_net.parameters()), lr=args.lr)
    criterion = UPDLosses(device)
    
    loss_history = [] # 에폭별 Loss를 기록할 리스트
    
    print("UPD-Dehaze 프레임워크 학습을 시작합니다. (논문 데이터 추출 모드 가동)")
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        
        for batch in progress_bar:
            hazy = batch["A"].to(device)
            clean = batch["B"].to(device)
            
            # Diffusion 임의 타임스텝 생성
            t = torch.randint(0, 1000, (hazy.size(0),), device=device).long()
            noise = torch.randn_like(clean).to(device)
            
            # Forward Diffusion 구현 코드 기믹
            noisy_clean = clean * 0.5 + noise * 0.5 
            
            optimizer.zero_grad()
            
            # 역방향 디노이징 노이즈 추정 (Hazy 컨디션 반영)
            pred_noise = E_dehaze(noisy_clean, t, hazy)
            loss_diff = criterion.get_diffusion_loss(noise, pred_noise)
            
            # 물리 법칙 파라미터 예측 및 손실 연산
            t_map, A_val = physics_net(hazy)
            
            # 디헤이징 가상 결과물 도출
            pred_clean = noisy_clean - pred_noise
            loss_phys = criterion.get_physics_loss(hazy, pred_clean, t_map, A_val)
            
            # 인지 일관성 손실 함수 연산
            loss_perceptual = criterion.get_perceptual_loss(pred_clean, hazy)
            
            # 최종 목적 함수 결합
            total_loss = loss_diff + 0.5 * loss_phys + 0.1 * loss_perceptual
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            progress_bar.set_postfix(loss=total_loss.item())
            
        # 1에폭 종료 시: 평균 Loss 기록
        avg_epoch_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_epoch_loss)
        
        # 10에폭마다 체크포인트 저장 및 결과 이미지(Figure) 뽑기
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            # 1. 모델 가중치 저장
            torch.save(E_dehaze.state_dict(), f"./checkpoints/dehaze_epoch_{epoch+1}.pth")
            torch.save(physics_net.state_dict(), f"./checkpoints/physics_epoch_{epoch+1}.pth")
            
            # 2. 논문 첨부용 비포/애프터 이미지 그리드 저장 (Hazy | Clean | Pred)
            with torch.no_grad():
                # 배치 중 4장만 샘플링하여 이어 붙임
                sample_imgs = torch.cat([hazy[:4], clean[:4], pred_clean[:4]], dim=0)
                vutils.save_image(sample_imgs, f"./results/epoch_{epoch+1}_samples.png", nrow=4, normalize=True)

    # --- 학습 완전 종료 후: 논문용 데이터 파일 일괄 생성 ---
    print("\n학습이 완료되었습니다. 논문용 플롯과 로그를 저장합니다...")
    
    # 1. 가장 마지막 모델 무조건 저장 (failsafe)
    torch.save(E_dehaze.state_dict(), "./checkpoints/dehaze_latest.pth")
    torch.save(physics_net.state_dict(), "./checkpoints/physics_latest.pth")
    
    # 2. Loss 커브 그래프 생성 (논문 4장에 그대로 삽입)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, args.epochs + 1), loss_history, marker='o', markersize=3, label='Training Loss', color='b')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve of Conditional U-Net')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("./logs/loss_curve.png", dpi=300) # 고해상도 저장
    plt.close()
    
    # 3. 수치형 데이터 CSV로 백업 (나중에 엑셀로 다시 그리고 싶을 때 대비)
    with open("./logs/training_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Average Loss"])
        for i, loss in enumerate(loss_history):
            writer.writerow([i + 1, loss])
            
    print("모든 파일 저장 완료! ./logs 와 ./results 폴더를 확인하세요.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    train(args)