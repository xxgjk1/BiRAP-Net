from .model import ImplicitFusion
import torch

class SelfRead(ImplicitFusion):
    """Preserve both attention blocks; each now reads its own stream."""
    def forward(self, audio, video, audio_seconds, video_seconds, return_weights=False):
        a, v = self.audio(audio), self.video(video)
        ap, vp = a + self.position(audio_seconds), v + self.position(video_seconds)
        am, aa = self.audio_reads_video(ap, ap, a, need_weights=return_weights, average_attn_weights=False)
        vm, vv = self.video_reads_audio(vp, vp, v, need_weights=return_weights, average_attn_weights=False)
        logits = self.head(torch.cat(((a + am).mean(1), (v + vm).mean(1)), dim=-1))
        return (logits, {"audio": aa, "video": vv}) if return_weights else logits

def pool_four(features, seconds):
    bins = (seconds / .5).floor().long().clamp(0, 3)
    weights = torch.nn.functional.one_hot(bins, 4).transpose(1, 2).float()
    assert (weights.sum(-1) > 0).all()
    weights /= weights.sum(-1, keepdim=True)
    return weights @ features, (weights @ seconds.unsqueeze(-1)).squeeze(-1)


def inputs(data, method):
    a, v, at, vt, labels = data
    if method == "fixed4":
        a, at = pool_four(a, at)
        v, vt = pool_four(v, vt)
    return a, v, at, vt, labels


