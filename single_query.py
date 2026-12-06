"""Single-query heads. Both base classes are included in the extracted archive."""
import torch

from evidence.feeding_implicit_temporal_full_v1.model import ImplicitFusion
from evidence.mosei_implicit_transfer_v1.source.model import Fusion, mean


class GuidedPool(ImplicitFusion):
    """One query per clip and direction, with all source positions retained."""
    def forward(self, audio, video, audio_seconds, video_seconds, return_weights=False):
        a, v = self.audio(audio), self.video(video)
        aq, vq = a.mean(1, keepdim=True), v.mean(1, keepdim=True)
        opts = dict(need_weights=return_weights, average_attn_weights=False)
        am, av = self.audio_reads_video(aq, v + self.position(video_seconds), v, **opts)
        vm, va = self.video_reads_audio(vq, a + self.position(audio_seconds), a, **opts)
        logits = self.head(torch.cat(((aq + am)[:, 0], (vq + vm)[:, 0]), dim=-1))
        return (logits, {"audio_reads_video": av, "video_reads_audio": va}) if return_weights else logits


class GuidedFusion(Fusion):
    def exchange(self, x, y, xmask, ymask, side):
        # One content query. Masked source positions receive no weight.
        batch, positions, width = y.shape
        dh = width // 4
        q = self.q[side](mean(x, xmask)).reshape(batch, 4, 1, dh)
        k = self.k[side](y + self.position(ymask, y.dtype)).reshape(batch, positions, 4, dh).transpose(1, 2)
        v = self.v[side](y).reshape(batch, positions, 4, dh).transpose(1, 2)
        score = (q @ k.transpose(-1, -2)) * dh**-0.5
        valid = ymask[:, None, None, :]
        score = score.masked_fill(~valid, torch.finfo(score.dtype).min)
        weights = score.softmax(-1) * valid
        message = self.o[side]((weights @ v).reshape(batch, 1, width))
        return x + message
