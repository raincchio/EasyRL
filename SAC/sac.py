from networks import TanhGaussianPolicy, FlattenMlp, TanhNormal
import copy

import numpy as np
import torch
import torch.optim as optim
from torch import nn as nn


def soft_update_from_to(source, target, tau):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau
        )


def copy_model_params_from_to(self, source, target):
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


class Trainer(object):
    def __init__(
            self,
            obs_dim=None,
            action_dim=None,
            discount=0.99,
            reward_scale=1.0,

            policy_lr=1e-3,
            qf_lr=1e-3,
            optimizer_class=optim.Adam,

            soft_target_tau=1e-2,
            target_update_period=1,

            use_automatic_entropy_tuning=True,
            device=None,
    ):
        super().__init__()

        """
        The class state which should not mutate
        """
        self.use_automatic_entropy_tuning = use_automatic_entropy_tuning

        self.target_entropy = - np.prod(action_dim)

        self.soft_target_tau = soft_target_tau
        self.target_update_period = target_update_period

        self.qf_criterion = nn.MSELoss()
        self.vf_criterion = nn.MSELoss()

        self.discount = discount
        self.reward_scale = reward_scale
        self.device = device

        """
        The class mutable state
        """

        self.policy = TanhGaussianPolicy(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=[256, 256]).to(device)
        self.qf1 = FlattenMlp(input_size=obs_dim + action_dim, output_size=1, hidden_sizes=[256, 256]).to(device)
        self.qf2 = FlattenMlp(input_size=obs_dim + action_dim, output_size=1, hidden_sizes=[256, 256]).to(device)
        self.target_qf1 = copy.deepcopy(self.qf1)
        self.target_qf2 = copy.deepcopy(self.qf2)

        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = optimizer_class([self.log_alpha], lr=policy_lr)

        self.policy_optimizer = optimizer_class(self.policy.parameters(), lr=policy_lr)
        self.qf1_optimizer = optimizer_class(self.qf1.parameters(), lr=qf_lr)
        self.qf2_optimizer = optimizer_class(self.qf2.parameters(), lr=qf_lr)

        self._n_train_steps_total = 0

    def train(self, np_batch, cur, end):
        # batch = np_to_pytorch_batch(np_batch)

        rewards = torch.tensor(np_batch['rewards'], dtype=torch.float, device=self.device)
        terminals = torch.tensor(np_batch['terminals'], dtype=torch.int, device=self.device)
        obs = torch.tensor(np_batch['observations'], dtype=torch.float, device=self.device)
        actions = torch.tensor(np_batch['actions'], dtype=torch.float, device=self.device)
        next_obs = torch.tensor(np_batch['next_observations'], dtype=torch.float, device=self.device)

        """
        alpha update
        """
        mean, std = self.policy(obs)
        tanh_normal = TanhNormal(mean, std, device=self.device)

        raction1, pre_tanh_value1 = tanh_normal.rsample()

        _log_prob = tanh_normal.log_prob(
            raction1, pre_tanh_value1
        )
        log_pi = _log_prob.sum(dim=-1, keepdim=True)

        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        alpha = self.log_alpha.exp()

        """
        Q update
        """
        q1_pred = self.qf1(obs, actions)
        q2_pred = self.qf2(obs, actions)

        next_mean, next_std = self.policy(next_obs)
        tanh_normal = TanhNormal(next_mean, next_std)
        next_a, pre_tanh_value = tanh_normal.sample()
        _log_prob = tanh_normal.log_prob(
            next_a, pre_tanh_value
        )
        next_log_prob = _log_prob.sum(dim=-1, keepdim=True)

        target_q_values = torch.min(
            self.target_qf1(next_obs, next_a),
            self.target_qf2(next_obs, next_a),
        ) - alpha * next_log_prob

        q_target = self.reward_scale * rewards + \
                   (1. - terminals) * self.discount * target_q_values
        qf1_loss = self.qf_criterion(q1_pred, q_target.detach())
        qf2_loss = self.qf_criterion(q2_pred, q_target.detach())

        """
        policy update
        """

        q_new_actions = torch.min(self.qf1(obs, raction1), self.qf2(obs, raction1))
        policy_loss = (alpha * log_pi - q_new_actions).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        """
        Soft Updates
        """
        if self._n_train_steps_total % self.target_update_period == 0:
            soft_update_from_to(
                self.qf1, self.target_qf1, self.soft_target_tau
            )
            soft_update_from_to(
                self.qf2, self.target_qf2, self.soft_target_tau
            )

        self._n_train_steps_total += 1

        if cur == end - 1:
            return q1_pred.mean().item(), (qf1_loss.item() + qf2_loss.item()) / 2
        else:
            return None, None
