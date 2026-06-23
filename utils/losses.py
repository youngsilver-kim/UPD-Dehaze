import torch
import torch.nn as nn
import torchvision.models as models

class UPDLosses:
    def __init__(self, device):
        self.device = device
        # VGG-19 기반 인지 손실 함수 구현체 초기화
        vgg = models.vgg19(pretrained=True).features.to(device).eval()
        self.vgg_layers = nn.Sequential(*list(vgg.children())[:16])
        for param in self.vgg_layers.parameters():
            param.requires_grad = False
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()

    def get_perceptual_loss(self, x, y):
        return self.mse_loss(self.vgg_layers(x), self.vgg_layers(y))

    def get_physics_loss(self, hazy, clean, t, A):
        """
        물리 기반 일관성 공식 계산: I_predicted = J * t + A * (1 - t)
        """
        predicted_hazy = clean * t + A * (1.0 - t)
        return self.l1_loss(hazy, predicted_hazy)

    def get_diffusion_loss(self, noise, predicted_noise):
        return self.mse_loss(noise, predicted_noise)