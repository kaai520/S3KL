import torch
import torch.nn as nn

class EdgeHead(nn.Module):
    def __init__(self, in_channels=352, out_channels=[256, 128, 64]):
        super(EdgeHead, self).__init__()
        layers = []
        for i in range(len(out_channels)):
            layers.append(nn.Conv2d(in_channels, out_channels[i], kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels[i]))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels[i]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class EdgeHeadv2(nn.Module):
    def __init__(self, in_channels=352, out_channels=[256, 128, 64]):
        super(EdgeHeadv2, self).__init__()
        
        # 定义 conv1x1
        self.conv1x1 = nn.Conv2d(in_channels, out_channels[-1], kernel_size=1, bias=False)
        # 定义 layers：Conv2d + BN + ReLU
        layers = []
        for i in range(len(out_channels)):
            layers.append(nn.Conv2d(in_channels, out_channels[i], kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels[i]))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels[i]
        self.layers = nn.Sequential(*layers)
        
        # 定义 edge_out：3x3卷积 + BN + ReLU
        self.edge_out = nn.Sequential(
            nn.Conv2d(out_channels[-1], out_channels[-1], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels[-1]),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        conv1x1_out = self.conv1x1(x) #354->64
        layers_out = self.layers(x) # 低频
        out = conv1x1_out-layers_out # 高频 = 原图-低频
        out = self.edge_out(out) # 输出
        return out

# 测试代码
if __name__ == "__main__":
    batch_size = 8
    input_tensor = torch.randn(batch_size, 352, 256, 256)
    model = EdgeHeadv2()
    output = model(input_tensor)
    print(f"输出的形状: {output.shape}")  # 期望输出: [B, 64, 256, 256]
