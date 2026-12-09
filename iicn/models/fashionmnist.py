import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=10):
        super().__init__()

        # Conv layers
        self.conv1 = nn.Conv2d(in_ch, 6, kernel_size=5, stride=1, padding=0)   # 28→24
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)  # 12→8

        # FC layers
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        """
        x: [B, 1, 28, 28]
        """
        x = F.relu(self.conv1(x))          # [B,6,24,24]
        x = F.max_pool2d(x, 2)             # [B,6,12,12]

        x = F.relu(self.conv2(x))          # [B,16,8,8]
        x = F.max_pool2d(x, 2)             # [B,16,4,4]

        x = x.view(x.size(0), -1)          # [B,256]

        x = F.relu(self.fc1(x))
        feat = F.relu(self.fc2(x))
      
        
        logits = self.fc3(feat)
        
        return logits

       


class Generator(nn.Module):
   
    #Mimic the CIFAR generator style:
    #shallow conv stack, keep spatial size unchanged.
    
    #Input : (2, 28, 28)
    #Output: (1, 28, 28)
    def __init__(self, ngf: int = 64, in_channels: int = 2, out_channels: int = 1):
        super().__init__()

        self.in_channels = in_channels

        self.model = nn.Sequential(
            # Input: (2, 28, 28)
            nn.Conv2d(in_channels, ngf * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            nn.Conv2d(ngf * 2, ngf, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.Conv2d(ngf, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
            # Output: (1, 28, 28)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, 28, 28]
        if x.dim() != 4 or x.size(1) != self.in_channels:
            raise ValueError(f"Expected input shape [B, {self.in_channels}, H, W], got {tuple(x.shape)}")
        return self.model(x)
