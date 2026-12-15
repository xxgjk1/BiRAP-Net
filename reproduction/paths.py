"""Route the one-step correction on AV-FFIA. Compatible with birap.model.Reader state dicts."""
import torch
from birap.model import Reader


class FeedingReader(Reader):
    """Choose corrected paths at construction for retraining or per call for interventions."""

    def __init__(self, branch, paths="qkvr"):
        super().__init__("feeding", branch, "delta")
        self.paths = paths

    def forward(self, batch, *, paths=None):
        active = self.paths if paths is None else paths
        if not isinstance(active, str) or not set(active) <= set("qkvr"):
            raise ValueError("Use a subset of 'qkvr'")
        model = self.parent.base
        adjusted = self.inputs(batch)
        streams = ("a", "v")
        project = (model.audio, model.video)
        raw = [f(batch[key]) for key, f in zip(streams, project)]
        corrected = [f(adjusted[key]) for key, f in zip(streams, project)]
        q, k, v, residual = [corrected if p in active else raw for p in "qkvr"]
        times = [model.position(batch[key + "t"]) for key in streams]
        pooled = []
        for i, attention in enumerate((model.audio_reads_video, model.video_reads_audio)):
            j = i if self.branch == "self" else 1 - i
            message = attention(q[i] + times[i], k[j] + times[j], v[j], need_weights=False)[0]
            pooled.append((residual[i] + message).mean(1))
        return model.head(torch.cat(pooled, dim=-1))
