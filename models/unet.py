import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class ConditionalUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(ConditionalUNet, self).__init__()

        # 타임스텝(t) 임베딩을 위한 레이어 추가
        self.time_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # Encoder (입력 6채널: 이미지 3 + 조건 3)
        self.enc1 = ConvBlock(in_channels + 3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = ConvBlock(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    # train.py가 요구하는 대로 인자 3개(self 제외)를 받도록 수정: x, t, condition
    def forward(self, x, t, condition):
        # 1. 입력과 조건을 합침
        combined = torch.cat([x, condition], dim=1)

        # 2. Encoder
        e1 = self.enc1(combined)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # 3. Bottleneck
        b = self.bottleneck(self.pool4(e4))

        # 4. Decoder with Skip Connections
        d4 = torch.cat([self.up4(b), e4], dim=1)
        d4 = self.dec4(d4)
        d3 = torch.cat([self.up3(d4), e3], dim=1)
        d3 = self.dec3(d3)
        d2 = torch.cat([self.up2(d3), e2], dim=1)
        d2 = self.dec2(d2)
        d1 = torch.cat([self.up1(d2), e1], dim=1)
        d1 = self.dec1(d1)

        return self.final(d1)