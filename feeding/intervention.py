import torch
from torch.nn import functional as F

BATCH = 128

def transfer(op, weights, source):
    # MultiheadAttention has concatenated Q,K,V matrices; replace only its probabilities.
    dim = op.embed_dim
    values = F.linear(source, op.in_proj_weight[2*dim:], op.in_proj_bias[2*dim:])
    values = values.reshape(len(source), -1, op.num_heads, op.head_dim).transpose(1, 2)
    message = (weights @ values).transpose(1, 2).reshape(len(source), -1, dim)
    return op.out_proj(message)


def width80(weights):
    cumul = F.pad(weights.cumsum(-1), (1, 0))
    shortest = torch.full(weights.shape[:-1], weights.size(-1), dtype=torch.long)
    for width in range(1, weights.size(-1)):
        covered = (cumul[..., width:] - cumul[..., :-width]).amax(-1) >= .8
        shortest[covered & (shortest > width)] = width
    return shortest.float().mean().item()


@torch.no_grad()
def swap_read(head, data, donors):
    a, v, at, vt, _ = data
    current, exchanged = [], []
    reads = {"audio_reads_video": [], "video_reads_audio": []}
    for i in range(0, len(a), BATCH):
        s = slice(i, i+BATCH)
        ix = donors[s]
        original, maps = head(a[s], v[s], at[s], vt[s], True)
        _, foreign = head(a[ix], v[ix], at[ix], vt[ix], True)
        aa, vv = head.audio(a[s]), head.video(v[s])

        def apply(probs):
            av = transfer(head.audio_reads_video, probs["audio_reads_video"], vv)
            va = transfer(head.video_reads_audio, probs["video_reads_audio"], aa)
            return head.head(torch.cat(((aa+av).mean(1), (vv+va).mean(1)), -1))

        torch.testing.assert_close(apply(maps), original, rtol=1e-4, atol=2e-5)
        current.append(original)
        exchanged.append(apply(foreign))
        for k, w in maps.items():
            reads[k].append(w)
    stats = {}
    for k, batches in reads.items():
        w = torch.cat(batches)
        assert torch.allclose(w.sum(-1), torch.ones_like(w[..., 0]), atol=1e-5)
        stats[k+"_effective"] = (-(w * w.clamp_min(1e-30).log()).sum(-1)).exp().mean().item()
        stats[k+"_width80"] = width80(w)
    return torch.cat(current), torch.cat(exchanged), stats


