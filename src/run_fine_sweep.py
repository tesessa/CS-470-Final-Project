"""
Inequity-aversion sweep for Q-learning, DQN and PPO.

Usage (one algorithm per process, so you can run them in parallel in 3 terminals):
    python run_inequity_sweep.py qlearning
    python run_inequity_sweep.py dqn
    python run_inequity_sweep.py ppo

Each writes results_inequity_<algo>.jsonl in the same format as results.jsonl,
plus "algo", "alpha" and "beta" fields.

Q-learning runs the full alpha x beta grid (it's fast). DQN and PPO are slow, so they
run three named settings: Hughes (envy + a little guilt), envy only, guilt only.
"""
import json, sys, time, itertools
import numpy as np
import torch
torch.set_num_threads(1)

# Change 'fishery' to whatever your environment file is called.
from fishery import FisheryEnv, FisherAgent, train
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent

ALGO = sys.argv[1] if len(sys.argv) > 1 else "qlearning"
GAMMA = 0.95
SEEDS = range(5)

ALGO_SETTINGS = {
    #             agent class   episodes  extra agent kwargs
    "qlearning": (FisherAgent,  5000,     {}),
    "dqn":       (DQNAgent,     2000,     {"seed": None}),   # seed filled in per run
    "ppo":       (PPOAgent,     3000,     {"seed": None}),
}

# alphas, betas = [0.0, 1.0, 5.0], [0.0, 0.05, 0.5]
# AB = [(a, b) for a, b in itertools.product(alphas, betas) if (a, b) != (0.0, 0.0)]  # (0,0) = individual
# if ALGO == "qlearning":
#     alphas, betas = [0.0, 1.0, 5.0], [0.0, 0.05, 0.5]
#     AB = [(a, b) for a, b in itertools.product(alphas, betas) if (a, b) != (0.0, 0.0)]  # (0,0) = individual
# else:
#     AB = [(5.0, 0.05),   # Hughes et al.
#           (5.0, 0.0),    # envy only
#           (0.0, 0.5)]    # guilt only

FINES = [0.5, 1.0, 2.0, 5.0]
PROBS = [0.25, 0.5, 1.0]
POPULATIONS = {
    "indiv_fine": ["individual"] * 5,
    "mixed_3i2sb_fine": ["individual"] * 3 + ["sustainable_bonus"] * 2,
}



# Copied from run_sweep.py (importing that file would rerun the whole Q-learning sweep).
def evaluate_detailed(agents, modes, **env_kwargs):
    env = FisheryEnv(n_agents=len(modes), reward_modes=modes, **env_kwargs)
    saved = [a.epsilon for a in agents]
    for a in agents: a.epsilon = 0.0
    obs = env.reset()
    per_agent = np.zeros(len(agents)); stock_traj = [env.stock]
    while not env.done:
        actions = [a.select_action(a.get_state(obs)) for a in agents]
        obs, _, _, info = env.step(actions)
        per_agent += info["catches"]; stock_traj.append(env.stock)
    for a, e in zip(agents, saved): a.epsilon = e
    return {"months": env.t, "collapsed": bool(info["collapsed"]),
            "total_catch": float(per_agent.sum()),
            "per_agent_catch": per_agent.tolist(), "stock_trajectory": stock_traj}


def smooth_curve(x, window=100):
    x = np.asarray(x, float)
    return [float(x[i:i + window].mean()) for i in range(0, len(x), window)]


agent_cls, n_episodes, base_kwargs = ALGO_SETTINGS[ALGO]
out_file = f"results_fine_{ALGO}.jsonl"
total = len(FINES) * len(PROBS) * len(POPULATIONS) * len(SEEDS)
print(f"{ALGO}: {total} runs -> {out_file}")

start, done = time.time(), 0
with open(out_file, "w") as f:
    for (F, p), (pop, modes), seed in itertools.product(itertools.product(FINES, PROBS), POPULATIONS.items(), SEEDS):
        env_kwargs = {"fine": F, "audit_prob": p, "lam": 60.0}
        agent_kwargs = {"gamma": GAMMA, **base_kwargs}
        if "seed" in agent_kwargs:
            agent_kwargs["seed"] = seed

        t0 = time.time()
        agents, log = train(modes, n_episodes=n_episodes, seed=seed, agent_cls=agent_cls,
                            agent_kwargs=agent_kwargs, **env_kwargs)
        record = {
            "algo": ALGO,
            "condition": f"{pop}_F{F:g}_p{p:g}",     # e.g. ineq_a5_b0.05
            "population": pop, "fine": F, "probability": p,
            "modes": modes, "n_agents": len(modes),
            "gamma": GAMMA, "lam": 60.0, "seed": seed,
            "train_collapse_last500": float(log[-500:, 2].mean()),
            "curve_months": smooth_curve(log[:, 0]),
            "curve_collapse": smooth_curve(log[:, 2]),
            "eval": evaluate_detailed(agents, modes, **env_kwargs),
            "q_tables": [np.asarray(a.q_table).tolist() for a in agents],
        }
        f.write(json.dumps(record) + "\n")
        f.flush()
        done += 1
        print(f"[{done}/{total}] {record['condition']:<24} seed {seed}  {time.time() - t0:5.0f}s  "
              f"survived={not record['eval']['collapsed']}")
print(f"done in {time.time() - start:.0f}s")