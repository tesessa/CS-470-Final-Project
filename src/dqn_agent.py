"""
DQN agent with the same interface as FisherAgent, so it drops into train()/evaluate().

Differences from tabular Q-learning:
  - A small neural network replaces the Q-table, and it takes the raw stock (no bins).
  - Transitions go into a replay buffer; the network trains on random mini-batches from it.
  - A separate "target network" (a frozen copy, synced every few hundred updates)
    computes the TD targets, which keeps training stable.
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

class DQNAgent:
    def __init__(self, idx, reward_mode="individual", actions_size=5,
                 epsilon=1.0, decay_rate=0.998, epsilon_min=0.05,
                 gamma=0.95, lr=1e-3, hidden=32,
                 buffer_size=20_000, batch_size=64, train_every=4,
                 target_sync=500, reward_scale=1 / 20, seed=None, **unused):
        self.idx = idx
        self.reward_mode = reward_mode
        self.actions_size = actions_size
        self.epsilon, self.decay_rate, self.epsilon_min = epsilon, decay_rate, epsilon_min
        self.gamma = gamma
        self.batch_size, self.train_every, self.target_sync = batch_size, train_every, target_sync
        self.reward_scale = reward_scale    # keeps Q-values small; doesn't change which action is best

        if seed is not None:
            torch.manual_seed(seed * 100 + idx)

        # Q-network: stock (1 number) -> Q-value for each action
        self.q_net = nn.Sequential(
            nn.Linear(1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, actions_size),
        )
        self.target_net = self._copy(self.q_net)   # frozen copy used for TD targets
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = deque(maxlen=buffer_size)
        self.steps = 0
        self.updates = 0

    def get_state(self, obs):
        return float(obs[0])                 # raw stock fraction, no binning

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.actions_size)
        with torch.no_grad():
            q = self.q_net(torch.tensor([[state]], dtype=torch.float32))
        return int(q.argmax())

    def update(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward * self.reward_scale, next_state, float(done)))
        self.steps += 1
        if len(self.buffer) >= 1_000 and self.steps % self.train_every == 0:
            self._train_step()

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay_rate)


    def _train_step(self):
        batch = random.sample(self.buffer, self.batch_size)
        s, a, r, ns, d = map(np.array, zip(*batch)) # state, action, reward, next state, done
        s = torch.tensor(s, dtype=torch.float32).unsqueeze(1)
        ns = torch.tensor(ns, dtype=torch.float32).unsqueeze(1)
        a = torch.tensor(a, dtype=torch.int64)
        r = torch.tensor(r, dtype=torch.float32)
        d = torch.tensor(d, dtype=torch.float32)

        q_sa = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)       # Q(s, a) for the actions taken
        with torch.no_grad():
            target = r + self.gamma * self.target_net(ns).max(1).values * (1 - d)   # no future if done

        loss = nn.functional.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    @staticmethod
    def _copy(net):
        import copy
        target = copy.deepcopy(net)
        for p in target.parameters():
            p.requires_grad_(False)
        return target

    @property
    def q_table(self):
        """Greedy Q-values at the center of each 10-ton bin, so the policy heatmap still works."""
        with torch.no_grad():
            stocks = torch.tensor([[(i + 0.5) / 10] for i in range(10)], dtype=torch.float32)
            return self.q_net(stocks).numpy()