import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- Environment exploration ----------
env = gym.make("FrozenLake-v1", is_slippery=True)
print("Observation space:", env.observation_space)   # Discrete(16)
print("Action space:", env.action_space)             # Discrete(4): 0=L,1=D,2=R,3=U
print("Reward: +1 on reaching goal, 0 otherwise")

# ---------- Q-learning ----------
def train(episodes=5000, alpha=0.1, gamma=0.99, eps_start=1.0, eps_min=0.01,
          decay="exp", decay_rate=0.999, slippery=True, seed=0):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    rng = np.random.default_rng(seed)
    nS, nA = env.observation_space.n, env.action_space.n
    Q = np.zeros((nS, nA))
    eps, rewards = eps_start, []
    for ep in range(episodes):
        s, _ = env.reset(seed=seed if ep == 0 else None)
        done, total = False, 0
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(nA))
            else:
                a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            target = r + gamma * np.max(Q[s2]) * (not term)
            Q[s, a] += alpha * (target - Q[s, a])
            s, total = s2, total + r
        rewards.append(total)
        if decay == "exp":
            eps = max(eps_min, eps * decay_rate)
        elif decay == "linear":
            eps = max(eps_min, eps_start - (eps_start - eps_min) * (ep + 1) / (0.8 * episodes))
        # "none": epsilon constant
    return Q, np.array(rewards)

def evaluate(Q, n=1000, slippery=True, seed=123):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    wins = 0
    for i in range(n):
        s, _ = env.reset(seed=seed if i == 0 else None)
        done = False
        while not done:
            s, r, term, trunc, _ = env.step(int(np.argmax(Q[s])))
            done = term or trunc
        wins += r
    return wins / n

SEEDS = [0, 1, 2]
def run_group(title, fname, configs, base):
    plt.figure(figsize=(7, 4.5))
    rows = []
    for label, kw in configs.items():
        params = {**base, **kw}
        curves, succ = [], []
        for sd in SEEDS:
            Q, r = train(seed=sd, **params)
            curves.append(np.cumsum(r)); succ.append(evaluate(Q, slippery=params.get("slippery", True)))
        L = min(len(c) for c in curves)
        plt.plot(np.mean([c[:L] for c in curves], axis=0), label=label)
        rows.append((label, np.mean(succ)))
    plt.xlabel("Episode"); plt.ylabel("Cumulative reward (mean of 3 seeds)")
    plt.title(title); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(fname, dpi=150); plt.close()
    print(f"\n{title}")
    for l, s in rows: print(f"  {l:28s} greedy success rate = {s:.3f}")
    return rows

base = dict(episodes=5000, alpha=0.1, gamma=0.99, decay="exp", decay_rate=0.999)
out = "/mnt/user-data/outputs/"
run_group("Effect of number of episodes", out+"exp_episodes.png",
    {"1000": dict(episodes=1000), "5000": dict(episodes=5000), "10000": dict(episodes=10000)}, base)
run_group("Effect of discount factor", out+"exp_gamma.png",
    {"gamma=0.5": dict(gamma=0.5), "gamma=0.9": dict(gamma=0.9), "gamma=0.99": dict(gamma=0.99)}, base)
run_group("Effect of epsilon decay strategy", out+"exp_decay.png",
    {"exponential": dict(decay="exp"), "linear": dict(decay="linear"),
     "none (eps=0.1)": dict(decay="none", eps_start=0.1)}, base)
run_group("Effect of epsilon decay rate", out+"exp_rate.png",
    {"0.99 (fast)": dict(decay_rate=0.99), "0.999": dict(decay_rate=0.999),
     "0.9995 (slow)": dict(decay_rate=0.9995)}, base)
run_group("Effect of learning rate", out+"exp_alpha.png",
    {"alpha=0.05": dict(alpha=0.05), "alpha=0.1": dict(alpha=0.1), "alpha=0.5": dict(alpha=0.5)}, base)
run_group("Slippery vs non-slippery", out+"exp_slippery.png",
    {"slippery": dict(slippery=True), "non-slippery": dict(slippery=False)}, base)
