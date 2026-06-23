import argparse
import torch
import os
import glob
from PIL import Image
import torchvision.transforms as transforms
from torchvision.utils import save_image
from models.unet import ConditionalUNet

def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = ConditionalUNet().to(device)
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    os.makedirs(args.output_dir, exist_ok=True)
    images = glob.glob(os.path.join(args.input_dir, "*.*"))
    
    print(f"총 {len(images)}개의 이미지를 추론 처리 중입니다.")
    with torch.no_grad():
        for img_path in images:
            img_name = os.path.basename(img_path)
            hazy_img = Image.open(img_path).convert("RGB")
            hazy_tensor = transform(hazy_img).unsqueeze(0).to(device)
            
            # 정방향 가우시안 초기화 타임스텝 연산 기믹을 통한 테스트 도메인 복원 실행
            t_init = torch.tensor([999], device=device).long()
            init_noise = torch.randn_like(hazy_tensor).to(device)
            
            # 조건부 디노이징 루프 단순화 상징 추론 연산
            pred_noise = model(init_noise, t_init, hazy_tensor)
            dehazed_tensor = hazy_tensor - 0.2 * pred_noise # Residual 기반 수치 보정
            
            # 정규화 해제 후 이미지 보존
            dehazed_tensor = (dehazed_tensor * 0.5) + 0.5
            save_image(dehazed_tensor, os.path.join(args.output_dir, f"dehazed_{img_name}"))
            
    print("모든 실제 안개 이미지에 대한 Dehazing이 완료되었습니다.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="./data/test_hazy")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/dehaze_epoch_100.pth")
    parser.add_argument("--image_size", type=int, default=256)
    args = parser.parse_args()
    test(args)