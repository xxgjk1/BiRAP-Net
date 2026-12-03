"""CPU implementation checks using synthetic, variable-length word sequences."""
import torch
from feeding.model import ImplicitFusion
from feeding.controls import SelfRead, inputs
from feeding.intervention import swap_read
from sentiment.model import Fusion
from sentiment.controls import SelfFusion, four_bins

def main():
    torch.manual_seed(25)
    torch.set_num_threads(1)
    n = 4
    data = (torch.randn(n,16,256), torch.randn(n,20,768),
            (torch.arange(16)+.5).expand(n,-1)/8, (torch.arange(20)+.5).expand(n,-1)/10,
            torch.arange(n))
    for mode in ("dense","self","fixed4"):
        head = SelfRead() if mode=="self" else ImplicitFusion()
        assert sum(p.numel() for p in head.parameters()) == 299396
        *tokens,y=inputs(data,mode)
        pred=head(*tokens)
        assert pred.shape==(n,4)
        torch.nn.functional.cross_entropy(pred,y).backward()
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
        if mode=="dense":
            head.eval()
            original, swapped, _ = swap_read(head,data,[1,0,3,2])
            assert original.shape==swapped.shape==(n,4)
    mask=torch.arange(12)[None,:]<torch.tensor([12,9,7,5])[:,None]
    batch=dict(t=torch.randn(n,12,300), a=torch.randn(n,12,74), tm=mask, am=mask, y=torch.randn(n))
    for mode in ("dense","self","fixed4"):
        head=SelfFusion("self_read") if mode=="self" else Fusion("temporal_plain")
        assert sum(p.numel() for p in head.parameters())==66543
        d=four_bins(batch) if mode=="fixed4" else batch
        perturbed=dict(d,t=d["t"].masked_fill(~d["tm"][...,None],123.))
        torch.testing.assert_close(head(d),head(perturbed))
        head.loss(d,d["y"]).backward()
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
    print("Both tasks and all three controls passed.")
if __name__ == "__main__":
    main()
