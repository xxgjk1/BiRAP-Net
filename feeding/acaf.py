"""Shared-feature adaptation of ACAF-Net (Animals, 2025)."""
from torch import nn
import torch

class ACAF(nn.Module):
    def __init__(self):
        super().__init__()
        rank = 256
        self.ua = nn.Linear(256, rank, bias=False)
        self.uv = nn.Linear(768, rank, bias=False)
        def update(dim):
            return nn.Sequential(nn.Linear(rank, rank), nn.ReLU(), nn.Dropout(.5), nn.Linear(rank, dim))
        self.audio_update = update(256)
        self.video_update = update(768)
        self.alpha = nn.Parameter(torch.full((2,), .1))
        self.ha = nn.Linear(256, 4)
        self.hv = nn.Linear(768, 4)
        self.gate = nn.Sequential(nn.Linear(8, 512), nn.BatchNorm1d(512), nn.Dropout(.5),
                                  nn.ReLU(), nn.Linear(512, 4), nn.Sigmoid())
        self.audio_repr = nn.Sequential(nn.Linear(4,512), nn.Sigmoid())
        self.video_repr = nn.Sequential(nn.Linear(4,512), nn.Sigmoid())
        self.classifier = nn.Linear(512,4)

    def forward(self, audio, video, audio_seconds, video_seconds):
        a, v = audio.mean(1), video.mean(1)
        shared = self.ua(a) * self.uv(v)
        ha = self.ha(a + self.alpha[0] * self.audio_update(shared))
        hv = self.hv(v + self.alpha[1] * self.video_update(shared))
        # Section 2.3.4 describes global averaging for C-to-D weight alignment.
        gate = self.gate(torch.cat((ha, hv), dim=1)).mean(1, keepdim=True)
        return self.classifier(gate*self.audio_repr(ha) + (1-gate)*self.video_repr(hv))
