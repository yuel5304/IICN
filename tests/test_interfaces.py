import torch
from types import SimpleNamespace
from iicn.models import build_models
from iicn.datasets import DataSpec, MaskedDataset
from iicn.trainer import impute
from torch.utils.data import Dataset
class FakeData(Dataset):
    def __len__(self): return 8
    def __getitem__(self,i): return torch.ones(1,28,28), i%2

def test_masked_dataset():
    dataset=MaskedDataset(FakeData(),0.5,0.5,seed=1)
    x,m,y,full_x=dataset[0]
    assert x.shape==m.shape==full_x.shape==(1,28,28)
    assert torch.all(x[m==0]==0)
    assert sum(bool(dataset.masks[i].all()) for i in range(8))>=4

def test_model_interface():
    a=SimpleNamespace(generator='conv', discriminator='lenet')
    g,d=build_models(DataSpec(1,28,10),a)
    x=torch.randn(2,1,28,28);m=torch.ones_like(x)
    with torch.no_grad():
        out=impute(g,x,m,torch.zeros(1,1,1,1),torch.ones(1,1,1,1))
        assert out.shape==x.shape and torch.allclose(out,x)
        assert d(out).shape==(2,11)
