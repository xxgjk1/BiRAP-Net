"""Dense, bidirectional temporal reads on whole-clip encoder activations."""
import torch
from torch import nn


class ImplicitFusion(nn.Module):
    def __init__(self, dim=128, heads=4):
        super().__init__()
        self.audio = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, dim), nn.GELU())
        self.video = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim), nn.GELU())
        self.audio_reads_video = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.video_reads_audio = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.register_buffer("frequencies", 2 * torch.pi * torch.arange(1, dim // 2 + 1))
        self.head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim),
                                  nn.GELU(), nn.Linear(dim, 4))

    def position(self, seconds):
        phase = seconds.unsqueeze(-1) / 2.0 * self.frequencies
        return 0.1 * torch.cat((phase.sin(), phase.cos()), dim=-1)

    def forward(self, audio, video, audio_seconds, video_seconds, return_weights=False):
        a, v = self.audio(audio), self.video(video)
        ap, vp = a + self.position(audio_seconds), v + self.position(video_seconds)
        am, av = self.audio_reads_video(ap, vp, v, need_weights=return_weights,
                                        average_attn_weights=False)
        vm, va = self.video_reads_audio(vp, ap, a, need_weights=return_weights,
                                        average_attn_weights=False)
        logits = self.head(torch.cat(((a + am).mean(1), (v + vm).mean(1)), dim=-1))
        if return_weights:
            return logits, {"audio_reads_video": av, "video_reads_audio": va}
        return logits


@torch.no_grad()
def encode(net, wav, frames, video_seconds):
    """Full mel time axis, frequency-only averaging, and a visual CLS per frame."""
    if net.training:
        raise ValueError("Frozen encoder must be in eval mode")
    x = net.frontend(wav)
    backbone = net.audio_backbone
    for block in (backbone.conv_block1, backbone.conv_block2, backbone.conv_block3):
        x = block(x, pool_size=(2, 2), pool_type="avg")
    audio = x.mean(-1).transpose(1, 2)
    # Centered STFT, two left-padded frames, then three stride-two average pools.
    audio_seconds = (torch.arange(audio.size(1), device=wav.device) * 8 + 1.5) * (1024 / 64000)
    u = net.unified_model
    encoded = []
    for chunk in frames.flatten(0, 1).split(16):
        patches = u.to_patch_embedding_v(chunk.float().div(255).unsqueeze(2))
        tokens = torch.cat((u.cls_token.expand(len(chunk), -1, -1), patches), dim=1)
        hidden = u.transformer(u.dropout(tokens + u.pos_embedding_v[:, :tokens.size(1)]))
        encoded.append(u.mlp_head_v[0](u.to_latent(hidden[:, 0])))
    video = torch.cat(encoded).reshape(*frames.shape[:2], -1)
    return audio, video, audio_seconds.expand(len(wav), -1), video_seconds
