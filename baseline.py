import torch as t

def interpolate(val,vm):
    """Mean of available neighbors in a 3x3 window. Empty neighborhoods give zero."""
    def avg(x):
        return t.nn.functional.avg_pool2d(x.view(-1,16,16,4).permute(0,3,1,2),3,1,1).permute(0,2,3,1).reshape(-1,1024)
    return avg(val.masked_fill(vm,0))/avg((~vm).float()).clamp_min(1e-6)

def propagate(val,vm):
    # A pixel is filled once, at the first step with a known neighbor.
    known=(~vm).float()
    x=val.masked_fill(vm,0)
    def avg(y):
        return t.nn.functional.avg_pool2d(y.reshape(-1,16,16,4).permute(0,3,1,2),3,1,1).permute(0,2,3,1).reshape(-1,1024)
    for _ in range(8):
        fraction=avg(known)
        x=t.where(known.bool(),x,avg(x)/fraction.clamp_min(1e-6))
        known=(fraction>0).float()
        if known.all(): break
    assert known.all()
    return x
