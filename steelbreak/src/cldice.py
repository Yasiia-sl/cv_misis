"""Soft skeleton auxiliary control following Shit et al. (2021)."""
import torch.nn.functional as F
import torch

def erode(a):
    x=-F.max_pool2d(-a,(3,1),1,(1,0))
    y=-F.max_pool2d(-a,(1,3),1,(0,1))
    return torch.minimum(x,y)
def soft_skel(x,n=3):
    def layer(a):return F.relu(a-F.max_pool2d(erode(a),3,1,1))
    result=layer(x)
    for i in range(n):
        x=erode(x)
        delta=layer(x)
        result=result+F.relu(delta-result*delta)
    return result
def auxiliary(p,y):
    s=soft_skel(p)
    g=soft_skel(y)
    prec=((s*y).sum((2,3))+1)/(s.sum((2,3))+1)
    rec=((g*p).sum((2,3))+1)/(g.sum((2,3))+1)
    return (1-2*prec*rec/(prec+rec)).mean()
