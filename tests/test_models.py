import torch
import pytorch_lightning as pl

from hw3_dqn.models.dqn import QNetwork
from hw3_dqn.models.dueling_dqn import DuelingQNetwork
from hw3_dqn.models.lightning_dqn import LightningDQN


def test_qnetwork_output_shape():
    net = QNetwork(obs_dim=8, n_actions=4, hidden=128)
    x = torch.randn(32, 8)
    out = net(x)
    assert out.shape == (32, 4)


def test_qnetwork_different_batch():
    net = QNetwork(obs_dim=8, n_actions=4, hidden=128)
    out = net(torch.randn(1, 8))
    assert out.shape == (1, 4)


def test_dueling_output_shape():
    net = DuelingQNetwork(obs_dim=8, n_actions=4, hidden=128)
    out = net(torch.randn(32, 8))
    assert out.shape == (32, 4)


def test_lightning_module_instantiates():
    module = LightningDQN(obs_dim=8, n_actions=4, hidden=128)
    assert isinstance(module, pl.LightningModule)
    assert hasattr(module, "configure_optimizers")
