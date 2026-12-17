"""Runs every experiment setting and writes one JSON line per run to results.jsonl."""
import json, itertools, time
import numpy as np
# Change 'fishery_env' to whatever your file is called.
from fishery import FisheryEnv, train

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

# --- run B: extra seeds for the noisy mixed conditions ---
conditions = {
    "mixed_3i2sh":   ["individual"] * 3 + ["shared"] * 2,
    "mixed_3i1s1sh": ["individual"] * 3 + ["sustainable"] + ["shared"],
}
gammas = [0.95]
lams   = [0, 60]
seeds  = range(5, 15)


# conditions = {
#     # "individual":  ["individual"] * 5,
#     # "shared":      ["shared"] * 5,
#     # "sustainable": ["sustainable"] * 5,
#     # "mixed_3i2s":  ["individual"] * 3 + ["sustainable"] * 2,
#     # "mixed_3i2sh": ["individual"] * 3 + ["shared"] * 2,
#     # "mixed_3i1s1sh": ["individual"] * 3 + ["sustainable"] * 1 + ["shared"] *1,
#     # "sustainable_bonus": ["sustainable_bonus"] * 5, 
#     # "mixed_3i2sb": ["individual"] * 3 + ["sustainable_bonus"] * 2,
#     # "mixed_3i1sb1sh": ["individual"] * 3 + ["sustainable_bonus"] * 1 + ["shared"] * 1,
#     # "mixed_3i1s1sb": ["individual"] * 3 + ["sustainable_bonus"] * 1 + ["sustainable"] * 1
#     "survival_bonus": ["survival_bonus"] * 5,
#     "mixed_3i2sv": ["individual"] * 3 + ["survival_bonus"] * 2
# }
# gammas = [0.9, 0.95, 0.99]
# lams   = [0, 15, 30, 45, 60, 75, 90, 105]
# seeds  = range(5)

start = time.time()
with open("results_extra_seeds.jsonl", "a") as f:
    for name, modes in conditions.items():
        uses_lam = any(m.startswith("sustainable") or m == "survival_bonus" for m in modes)
        for gamma, lam, seed in itertools.product(gammas, lams if uses_lam else [None], seeds):
            env_kwargs = {"lam": float(lam)} if lam is not None else {}
            agents, log = train(modes, seed=seed, agent_kwargs={"gamma": gamma}, **env_kwargs)
            record = {
                "condition": name, "modes": modes, "n_agents": len(modes),
                "gamma": gamma, "lam": lam, "seed": seed,
                "train_collapse_last500": float(log[-500:, 2].mean()),
                "curve_months": smooth_curve(log[:, 0]),
                "curve_collapse": smooth_curve(log[:, 2]),
                "eval": evaluate_detailed(agents, modes, **env_kwargs),
                "q_tables": [a.q_table.tolist() for a in agents],
            }
            f.write(json.dumps(record) + "\n")
print(f"done in {time.time()-start:.0f}s")