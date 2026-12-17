"""
PPO agent (skeleton with TODOs) - same interface as FisherAgent / DQNAgent,
so it drops into train() with agent_cls=PPOAgent.

Big picture:
  - actor  network: stock -> 5 logits -> probabilities over catch amounts (this IS the policy)
  - critic network: stock -> 1 number = "how much future reward do I expect from here?" (V(s))
  - During play we SAMPLE actions from the actor and store everything in a buffer.
  - After ~rollout_steps steps (at the end of an episode) we learn():
        returns    = what actually happened (discounted sum of rewards)
        advantage  = returns - critic's guess      (>0: better than expected, <0: worse)
        actor:  make good-advantage actions more likely, but CLIP how far the probabilities can move
        critic: regress V(s) toward the returns
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# same size as DQN
def mlp(out_dim, hidden=32):
    return nn.Sequential(nn.Linear(1, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out_dim))


class PPOAgent:
    def __init__(self, idx, reward_mode="individual", actions_size=5, gamma=0.95,
                 lr=3e-4, clip=0.2, epochs=4, minibatch=64, rollout_steps=1024,
                 value_coef=0.5, entropy_coef=0.01, reward_scale=1 / 20, seed=None, **unused):
        self.idx, self.reward_mode, self.actions_size = idx, reward_mode, actions_size
        self.gamma, self.clip, self.epochs, self.minibatch = gamma, clip, epochs, minibatch
        self.rollout_steps = rollout_steps
        self.value_coef, self.entropy_coef, self.reward_scale = value_coef, entropy_coef, reward_scale
        if seed is not None:
            torch.manual_seed(seed * 100 + idx)

        self.actor = mlp(actions_size)     # policy: logits over the 5 actions
        self.critic = mlp(1)               # value function V(s)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

        # PPO has no epsilon-greedy. We reuse the name so evaluate() still works:
        # 1 = sample from the policy (training), 0 = always take the most likely action (evaluation).
        self.epsilon = 1.0
        self.reset_buffer()

    # ------------------------------------------------------------------ buffer
    def reset_buffer(self):
        self.states, self.actions, self.logps, self.values, self.rewards, self.dones = [], [], [], [], [], []

    # ------------------------------------------------------------------ same API as FisherAgent
    def get_state(self, obs):
        return float(obs[0])               # raw stock fraction in [0, 1]

    def select_action(self, state):
        s = torch.tensor([[state]], dtype=torch.float32)   # shape (1, 1)
        with torch.no_grad():
            logits = self.actor(s)
            if self.epsilon == 0:          # evaluation: deterministic, most likely action
                return int(logits.argmax())

            # TODO 1 (3-4 lines):
            #   - make a Categorical distribution from the logits
            #   - sample an action from it
            #   - save its log-probability in self._last_logp   (a python float: use .item())
            #   - save the critic's value of this state in self._last_value   (also .item())
            #   - return the action as an int
            cat_dist = Categorical(logits=logits)
            action = cat_dist.sample()
            self._last_logp = cat_dist.log_prob(action).item()
            self._last_value = self.critic(s).item()
            return int(action)

    def update(self, state, action, reward, next_state, done):
        # Store this step. (_last_logp / _last_value were saved by select_action a moment ago.)
        self.states.append(state)
        self.actions.append(action)
        self.logps.append(self._last_logp)
        self.values.append(self._last_value)
        self.rewards.append(reward * self.reward_scale)
        self.dones.append(done)
        # Learn only at the end of an episode, once enough steps have been collected.
        if done and len(self.states) >= self.rollout_steps:
            self.learn()
            self.reset_buffer()

    def update_epsilon(self):
        pass                                # nothing to decay: exploration comes from sampling

    # ------------------------------------------------------------------ learning
    def compute_returns(self):
        """Discounted return G_t for every step in the buffer.
        The buffer holds several episodes back to back; self.dones[t] marks the last step of each."""
        returns = np.zeros(len(self.rewards), dtype=np.float32)

        # TODO 2 (~6 lines): loop BACKWARDS over t = len-1 ... 0, keeping a running total G:
        #   - if self.dones[t] is True, this step ends an episode, so reset G to 0 first
        #     (rewards from the NEXT episode must not leak into this one)
        #   - G = reward[t] + gamma * G
        #   - returns[t] = G
        G = 0.0
        for t in reversed(range(len(self.rewards))):
            if self.dones[t]:
                G = 0.0
            G = self.rewards[t] + self.gamma * G
            returns[t] = G
        # raise NotImplementedError("TODO 2")

        return returns

    def learn(self):
        returns = torch.tensor(self.compute_returns())
        states = torch.tensor(self.states, dtype=torch.float32).unsqueeze(1)   # (n, 1)
        actions = torch.tensor(self.actions)                                    # (n,)
        old_logps = torch.tensor(self.logps, dtype=torch.float32)               # (n,)  from when we acted
        values = torch.tensor(self.values, dtype=torch.float32)                 # (n,)  critic's guesses

        # Advantage = how much better than expected each action turned out.
        # Normalizing (mean 0, std 1) keeps the step size consistent between updates.
        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(states)
        for _ in range(self.epochs):                         # reuse the same data a few times
            for idx in torch.randperm(n).split(self.minibatch):  # shuffled mini-batches
                dist = Categorical(logits=self.actor(states[idx]))

                # TODO 3 (~8 lines): compute `loss` for this mini-batch
                #   new_logps   = log-prob of actions[idx] under the CURRENT policy (dist)
                #   ratio       = exp(new_logps - old_logps[idx])      # pi_new(a|s) / pi_old(a|s)
                #   unclipped   = ratio * advantages[idx]
                #   clipped     = ratio clamped to [1 - clip, 1 + clip], times advantages[idx]
                #   policy_loss = -(elementwise min of unclipped and clipped).mean()
                #   value_loss  = mean squared error between critic(states[idx]) and returns[idx]
                #                 (critic output has shape (b, 1): squeeze it to (b,))
                #   entropy     = dist.entropy().mean()                 # higher = more exploration
                #   loss        = policy_loss + value_coef * value_loss - entropy_coef * entropy
                new_logps = dist.log_prob(actions[idx])
                ratio = torch.exp(new_logps - old_logps[idx])
                unclipped = ratio * advantages[idx]
                clipped = torch.clamp(ratio, min=1-self.clip, max=1+self.clip) * advantages[idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = torch.nn.functional.mse_loss(self.critic(states[idx]).squeeze(1), returns[idx])
                entropy = dist.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                # raise NotImplementedError("TODO 3")

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

    # ------------------------------------------------------------------ for the policy heatmap
    @property
    def q_table(self):
        """Actor logits at the center of each 10-ton bin (argmax = greedy action), so Cell 11 works."""
        with torch.no_grad():
            s = torch.tensor([[(i + 0.5) / 10] for i in range(10)], dtype=torch.float32)
            return self.actor(s).numpy()