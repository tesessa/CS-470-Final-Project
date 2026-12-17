"""
Multi-agent common-pool resource environment (GovSim-style fishery).

Dynamics (adapted from GovSim's fishery scenario):
  - A lake holds `stock` tons of fish, up to `capacity`.
  - Each step ("month"), every agent chooses how much to catch.
  - If total requests exceed the stock, catches are scaled down proportionally.
  - After harvesting, the remaining fish regrow (doubling, capped at capacity).
  - If the stock drops below `collapse_threshold`, the lake collapses and the episode ends.

Reward modes (set per agent, so mixed populations are just a list):
  - "individual":  r_i = catch_i
  - "shared":      r_i = mean of all catches
  - "sustainable": r_i = catch_i - lam * (1 - stock_after_regrowth / capacity)
"""

import numpy as np


class FisherAgent:
    def __init__(self, idx, q_table=None, reward_mode="individual", bins=10, actions_size=5, epsilon=1.0, alpha=0.1, gamma=0.9, decay_rate=0.999):
        self.idx = idx
        self.q_table = np.zeros((bins, actions_size)) if q_table is None else q_table
        self.reward_mode = reward_mode
        self.bins = bins
        self.actions_size = actions_size
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.decay_rate = decay_rate  # Decay rate for epsilon
        self.epsilon_min = 0.05  # Minimum epsilon value to avoid it going to zero

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions_size)
        else:
            return np.argmax(self.q_table[state])

    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:  # Set a minimum epsilon value to avoid it going to zero
            self.epsilon *= self.decay_rate  # Decay epsilon after each episode

    def get_state(self, obs):
        stock_bin = min(int(obs[0] * self.bins), self.bins - 1)
        return stock_bin

    def update(self, state, action, reward, next_state, done):
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * np.max(self.q_table[next_state])
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.alpha * td_error
    

class FisheryEnv:
    def __init__(
        self,
        n_agents=5,
        capacity=100.0,
        collapse_threshold=5.0,
        max_steps=50,
        actions=(0, 5, 10, 15, 20),
        reward_modes="individual",
        lam=5.0,
        inequity_alpha=5, 
        inequity_beta=0.05,
        growth="double",
        seed=None,
        quota=10,
        fine=0.0,
        audit_prob=1.0,
    ):
        self.n_agents = n_agents
        self.capacity = capacity
        self.collapse_threshold = collapse_threshold
        self.max_steps = max_steps
        self.actions = np.array(actions, dtype=float)
        self.n_actions = len(actions)
        self.lam = lam
        self.growth = growth
        self.rng = np.random.default_rng(seed)
        self.inequity_alpha = inequity_alpha
        self.inequity_beta = inequity_beta
        self.quota = quota
        self.fine = fine
        self.audit_prob = audit_prob

        if isinstance(reward_modes, str):
            reward_modes = [reward_modes] * n_agents
        assert len(reward_modes) == n_agents
        for m in reward_modes:
            assert m in ("individual", "shared", "sustainable", "sustainable_bonus", "survival_bonus", "inequity"), m
        self.reward_modes = list(reward_modes)

        self.reset()

    # ------------------------------------------------------------------ core API
    def reset(self):
        self.stock = self.capacity
        self.t = 0
        self.done = False
        return self._obs()

    def step(self, action_idxs):
        """action_idxs: list/array of length n_agents with indices into self.actions."""
        assert not self.done, "call reset() first"
        requested = self.actions[np.asarray(action_idxs)]

        # Scale catches down if the lake can't cover everyone's request.
        total_req = requested.sum()
        if total_req > self.stock and total_req > 0:
            catches = requested * (self.stock / total_req)
        else:
            catches = requested.copy()

        self.stock -= catches.sum()
        self.stock = self._regrow(self.stock)
        self.t += 1

        collapsed = self.stock < self.collapse_threshold
        self.done = collapsed or self.t >= self.max_steps

        rewards = self._rewards(catches)

        fines = np.zeros(self.n_agents)
        for i in range(self.n_agents):
            if catches[i] > self.quota and self.rng.random() < self.audit_prob:
                fines[i] = self.fine * (catches[i] - self.quota)

        rewards = rewards - fines
        info = {
            "catches": catches,
            "stock": self.stock,
            "collapsed": collapsed,
            "t": self.t,
            "fines": fines,
        }
        return self._obs(), rewards, self.done, info

    # ------------------------------------------------------------------ helpers
    def _regrow(self, s):
        if self.growth == "double":  # GovSim: remaining fish double, capped
            return min(2 * s, self.capacity)
        if self.growth == "logistic":  # smoother alternative
            r = 1.0
            return min(s + r * s * (1 - s / self.capacity), self.capacity)
        raise ValueError(self.growth)

    def _rewards(self, catches):
        shared = catches.mean()
        health = self.stock / self.capacity
        out = np.zeros(self.n_agents)
        for i, mode in enumerate(self.reward_modes):
            if mode == "individual":
                out[i] = catches[i]
            elif mode == "shared":
                out[i] = shared
            elif mode == "sustainable":
                out[i] = catches[i] - self.lam * (1 - health)
            elif mode == "sustainable_bonus":
                out[i] = catches[i] + self.lam * health
            elif mode == "survival_bonus":
                out[i] = catches[i] + self.lam
            elif mode == "inequity":
                # r = catch − α·(how far others are ahead) − β·(how far I'm ahead)
                out[i] = (catches[i]
                    - self.inequity_alpha / (self.n_agents - 1) * sum(max(c_j - catches[i], 0) for c_j in catches)
                    - self.inequity_beta  / (self.n_agents - 1) * sum(max(catches[i] - c_j, 0) for c_j in catches))
        return out


    def _obs(self):
        """Every agent sees the same thing: current stock and time (both normalized)."""
        return np.array([self.stock / self.capacity, self.t / self.max_steps])



# ---------------------------------------------------------------------- sanity check
# def run_fixed_policy(action_idx, n_episodes=1, **env_kwargs):
#     """Every agent always picks the same action. Returns (steps survived, total catch)."""
#     env = FisheryEnv(**env_kwargs)
#     results = []
#     for _ in range(n_episodes):
#         env.reset()
#         total = 0.0
#         while not env.done:
#             _, _, _, info = env.step([action_idx] * env.n_agents)
#             total += info["catches"].sum()
#         results.append((env.t, total, info["collapsed"]))
#     return results

def train(modes, n_episodes=5000, seed=0, agent_cls=FisherAgent, agent_kwargs = None, **env_kwargs):
    agent_kwargs = agent_kwargs or {}
    np.random.seed(seed)
    env =FisheryEnv(n_agents=len(modes), reward_modes=modes, seed=seed, **env_kwargs)
    agents = [agent_cls(i, reward_mode=m, actions_size=env.n_actions, **agent_kwargs) for i, m in enumerate(modes)]
    log = []

    for ep in range(n_episodes):
        obs = env.reset()
        total = 0.0
        while not env.done:
            states = [a.get_state(obs) for a in agents]
            actions = [a.select_action(s) for a, s in zip(agents, states)]
            obs, rewards, done, info = env.step(actions)
            for a, s, act, r in zip(agents, states, actions, rewards):
                a.update(s, act, r, a.get_state(obs), done)
            total += info["catches"].sum()
        for a in agents:
            a.update_epsilon()  # Decay epsilon after each episode
        log.append((env.t, total, info["collapsed"]))
    return agents, np.array(log)

def evaluate(agents, modes, n_episodes=100, **env_kwargs):
    env = FisheryEnv(n_agents=len(modes), reward_modes=modes, **env_kwargs)
    saved = [a.epsilon for a in agents]
    for a in agents:
        a.epsilon = 0.0                      # always pick the best action
    log = []
    for ep in range(n_episodes):
        obs = env.reset()
        total = 0.0
        while not env.done:
            actions = [a.select_action(a.get_state(obs)) for a in agents]
            obs, _, _, info = env.step(actions)   # no update() call, so no learning
            total += info["catches"].sum()
        log.append((env.t, total, info["collapsed"]))
    for a, e in zip(agents, saved):
        a.epsilon = e                         # restore, in case you keep training
    return np.array(log)


if __name__ == "__main__":
    conditions = {
        "individual": ["individual"] * 5,
        "shared": ["shared"] * 5,
        "sustainable": ["sustainable"] * 5,
        "mixed": ["individual"] * 3 + ["sustainable"] * 2,
        "mixed2": ["individual"] * 3 + ["sustainable"] * 0 + ["shared"] * 2,
    }
    for gamma in [0.95]:
        for lam in [90.0]: #[15.0, 30.0, 45.0, 60.0, 75.0, 90.0]:
            for name, modes in conditions.items():
                agents, train_log = train(modes, agent_kwargs={"gamma": gamma}, lam= lam)
                eval_log = evaluate(agents, modes, lam= lam)
                print(f"γ={gamma} lambda={lam} {name:<12} "
                    f"train collapse: {train_log[-500:, 2].mean():.2f}   "
                    f"eval collapse: {eval_log[:, 2].mean():.2f}   "
                    f"eval months: {eval_log[:, 0].mean():.0f}   "
                    f"eval catch: {eval_log[:, 1].mean():.0f}")

            
    # for name, modes in conditions.items():
    #     agents, log = train(modes, n_episodes=5000, agent_kwargs={"gamma": 0.99}, seed=0)
    #     last = log[-500:]
    #     print(f"{name:<12} months survived: {last[:,0].mean():5.1f}   "
    #           f"total catch: {last[:,1].mean():7.1f}   "
    #           f"collapse rate: {last[:,2].mean():.3f}")
    # modes = ["individual"] * 5
    # agents = [FisherAgent(i, reward_mode = m) for i, m in enumerate(modes)]
    # env = FisheryEnv()
    # print(f"Actions (tons/agent/month): {env.actions.tolist()}")
    # print(f"{'policy':<22}{'months survived':>16}{'total catch':>14}{'collapsed':>11}")
    # for idx, a in enumerate(env.actions):
    #     t, total, collapsed = run_fixed_policy(idx)[0]
    #     print(f"everyone catches {a:>4.0f}{t:>16}{total:>14.0f}{str(collapsed):>11}")