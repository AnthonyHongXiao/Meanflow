from pathlib import Path
import torch
import pytest
from sampler import time_grid, two_step
from qc_meanflow_sampler import sample

class Mock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls=[]
    def forward(self,x,r,t,y):
        self.calls.append((r,t))
        return (t[:,None]*x).cos()+r[:,None]+.1*y[:,None]

@pytest.mark.parametrize("arm",["release","bellman_6k"])
@pytest.mark.parametrize("method",["W2","FR","QC"])
def test_calls(arm,method):
    p=Path(__file__).resolve().parent/arm/'frozen.json'
    ts=time_grid(p,method)
    net=Mock().eval()
    y=torch.arange(5)
    z=torch.linspace(-2,2,35).reshape(5,7)
    actual=two_step(net,z,y,ts)
    assert len(net.calls)==2
    assert (net.calls[0][0]==ts[1]).all()
    assert (net.calls[1][1]==ts[1]).all()
    assert torch.equal(actual,sample(net,z,ts,y))
