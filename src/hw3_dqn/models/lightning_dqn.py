import torch
import torch.nn as nn
import pytorch_lightning as pl

from hw3_dqn.models.dqn import QNetwork


class LightningDQN(pl.LightningModule):
    """PyTorch Lightning module for DQN optimization from replay batches."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        eps_decay: int = 500,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.n_actions = n_actions
        self.online = QNetwork(obs_dim, n_actions, hidden)
        self.target = QNetwork(obs_dim, n_actions, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.loss_fn = nn.MSELoss()

    def training_step(self, batch, batch_idx):
        states, actions, rewards, next_states, dones = batch
        with torch.no_grad():
            best_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            q_next = self.target(next_states).gather(1, best_actions).squeeze(1)
            targets = rewards + self.hparams.gamma * q_next * (1.0 - dones)

        q_pred = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(q_pred, targets)
        self.log("train/loss", loss, prog_bar=True)
        self._soft_update_target()
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.online.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(self.hparams.eps_decay), 1),
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def _soft_update_target(self) -> None:
        tau = self.hparams.tau
        for online_param, target_param in zip(
            self.online.parameters(),
            self.target.parameters(),
        ):
            target_param.data.mul_(1.0 - tau)
            target_param.data.add_(tau * online_param.data)
