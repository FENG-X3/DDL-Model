import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.5):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        shortcut = self.proj(x)
        y = self.act(self.fc1(x))
        y = self.bn(y)
        y = self.drop(y)
        y = self.fc2(y)
        return shortcut + y


class DDLNet(nn.Module):
    def __init__(self, input_dim, dropout=0.5):
        super().__init__()
        self.att = nn.Linear(input_dim, input_dim)
        self.fc = nn.Linear(input_dim, 512)
        self.act = nn.ReLU()
        self.block1 = ResidualBlock(512, 512, dropout=dropout)
        self.block2 = ResidualBlock(512, 256, dropout=dropout)
        self.main_head = nn.Linear(256, 1)
        self.aux_head = nn.Linear(256, 2)

    def forward(self, x):
        gate = torch.sigmoid(self.att(x))
        x = x * gate
        x = self.act(self.fc(x))
        x = self.block1(x)
        x = self.block2(x)
        main = self.main_head(x).squeeze(-1)
        aux = self.aux_head(x)
        return main, aux
