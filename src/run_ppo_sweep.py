# import numpy as np
# import torch
# torch.set_num_threads(1)          # small networks run faster on one thread

# from fishery import train, evaluate     # change to your filename
# from ppo_agent import PPOAgent

# for mode in ["shared", "individual"]:
#     modes = [mode] * 5
#     agents, log = train(modes, n_episodes=3000, seed=0, agent_cls=PPOAgent,
#                         agent_kwargs={"gamma": 0.95, "seed": 0})
#     ev = evaluate(agents, modes, n_episodes=1)
#     print(f"{mode:<12} train collapse (last 300): {log[-300:, 2].mean():.2f}   "
#           f"eval months: {ev[0, 0]:.0f}   eval catch: {ev[0, 1]:.0f}")

"""Trains DQN agents on a subset of conditions and writes results_dqn.jsonl
(same format as results.jsonl, plus "algo": "dqn")."""
import json, time
import numpy as np
import torch
torch.set_num_threads(1)          # tiny networks run faster on one thread

# Change 'fishery_env' to whatever your file is called.
from fishery import FisheryEnv, train
from ppo_agent import PPOAgent

# Copied from run_sweep.py (importing that file would rerun the whole Q-learning sweep).
def evaluate_detailed(agents, modes, **env_kwargs):
    """One greedy episode (deterministic env + eps=0, so one is enough)."""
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
    return [float(x[i:i+window].mean()) for i in range(0, len(x), window)]


GAMMA, LAM, N_EPISODES = 0.95, 60.0, 3000
conditions = {
    "individual":        ["individual"] * 5,
    "shared":            ["shared"] * 5,
    "sustainable":       ["sustainable"] * 5,
    "sustainable_bonus": ["sustainable_bonus"] * 5,
    "mixed_3i2s":        ["individual"] * 3 + ["sustainable"] * 2,
    "mixed_3i2sb":       ["individual"] * 3 + ["sustainable_bonus"] * 2,
}
seeds = range(5)

start = time.time()
with open("results_ppo.jsonl", "a") as f:
    for name, modes in conditions.items():
        uses_lam = any(m.startswith("sustainable") or m == "survival_bonus" for m in modes)
        env_kwargs = {"lam": LAM} if uses_lam else {}
        for seed in seeds:
            t0 = time.time()
            agents, log = train(modes, n_episodes=N_EPISODES, seed=seed, agent_cls=PPOAgent, 
                                agent_kwargs={"gamma": GAMMA, "seed": seed}, **env_kwargs)
            record = {
                "algo": "ppo", "condition": name, "modes": modes, "n_agents": len(modes),
                "gamma": GAMMA, "lam": LAM if uses_lam else None, "seed": seed,
                "train_collapse_last500": float(log[-500:, 2].mean()),
                "curve_months": smooth_curve(log[:, 0]),
                "curve_collapse": smooth_curve(log[:, 2]),
                "eval": evaluate_detailed(agents, modes, **env_kwargs),
                "q_tables": [np.asarray(a.q_table).tolist() for a in agents],
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"{name:<18} seed {seed}  {time.time() - t0:5.0f}s  "
                  f"survived={not record['eval']['collapsed']}")
print(f"done in {time.time() - start:.0f}s")