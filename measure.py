import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 현재 위치가 UPD-Dehaze 안이므로 경로를 상대 경로로 수정합니다.
gen_path = './results/test_output'  # 모델 결과물
gt_path = './data/trainB'           # 정답 이미지 (Clean)

# 폴더 존재 여부 확인
if not os.path.exists(gen_path):
    print(f"에러: {gen_path} 폴더를 찾을 수 없습니다.")
    exit()

gen_files = sorted([f for f in os.listdir(gen_path) if f.endswith(('.png', '.jpg', '.jpeg'))])
gt_files = sorted([f for f in os.listdir(gt_path) if f.endswith(('.png', '.jpg', '.jpeg'))])

psnr_values = []
ssim_values = []

print(f"{len(gen_files)}개의 이미지를 비교하기 시작합니다...")

for gen_file, gt_file in zip(gen_files, gt_files):
    img_gen = cv2.imread(os.path.join(gen_path, gen_file))
    img_gt = cv2.imread(os.path.join(gt_path, gt_file))
    
    if img_gen is None or img_gt is None:
        continue

    # 크기 강제 일치
    img_gen = cv2.resize(img_gen, (img_gt.shape[1], img_gt.shape[0]))

    p_val = psnr(img_gt, img_gen)
    s_val = ssim(img_gt, img_gen, channel_axis=2)

    psnr_values.append(p_val)
    ssim_values.append(s_val)

if psnr_values:
    print(f"\n=== 최종 결과 ===")
    print(f"Average PSNR: {np.mean(psnr_values):.2f} dB")
    print(f"Average SSIM: {np.mean(ssim_values):.4f}")
else:
    print("비교할 수 있는 이미지가 없습니다. 파일 확장자를 확인하세요.")