from .model import Fusion
import torch

class SelfFusion(Fusion):
    def exchange(self, x, y, xmask, ymask, side):
        return super().exchange(x, x, xmask, xmask, side)


def four_bins(data):
    result = {"y": data["y"]}
    for feature, mask_key in (("t", "tm"), ("a", "am")):
        mask = data[mask_key]
        length = mask.sum(1, keepdim=True)
        assert (length > 0).all()
        rank = mask.cumsum(1) - 1
        bins = ((2 * rank + 1) * 2 // length).clamp(0, 3)
        pooled, masks = [], []
        for index in range(4):
            active = mask & (bins == index)
            total = active.sum(1, keepdim=True)
            masks.append(total[:, 0] > 0)
            pooled.append(torch.einsum("bt,btd->bd", active.float(), data[feature]) / total.clamp_min(1))
        result[feature] = torch.stack(pooled, 1)
        result[mask_key] = torch.stack(masks, 1)
    return result

