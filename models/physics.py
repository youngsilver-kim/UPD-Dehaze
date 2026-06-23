import torch
import torch.nn as nn

class PhysicsParameterEstimator(nn.Module):
    """
    대기 산란 모델에 기초하여 입력 영상으로부터 Transmission Map(t)과 
    Atmospheric Light(A)를 예측하기 위한 가벼운 엔지니어링 네트워크
    """
    def __init__(self):
        super(PhysicsParameterEstimator, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Transmission map 생성기 (0에서 1 사이의 값)
        self.get_t = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )
        
        # Global Atmospheric Light 생성기 (채널별 전역 밝기 수치화 벡터)
        self.get_A = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.features(x)
        t = self.get_t(feat)
        A = self.get_A(feat)
        return t, A