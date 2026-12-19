
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

folder = Path("frozen_lake_final_results")
folder.mkdir(exist_ok=True)

def best_action(q, rng):
    return int(rng.choice(np.flatnonzero(np.isclose(q, np.max(q)))))

# Q-learning algorithm
def train(episodes, alpha, gamma, strategy, decay, seed):
    env = gym.make("FrozenLake-v1")
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    rng = np.random.default_rng(seed + 10000)
    rewards = np.zeros(episodes)

    for i in range(episodes):
        state, _ = env.reset(seed=seed if i == 0 else None)

        if strategy == "exponential":
            epsilon = max(0.05, decay ** i)
        else:
            epsilon = 1 + min(1.0, i / int(0.8 * episodes)) * (0.05 - 1)

        done = False
        while not done:
            if rng.random() < epsilon:
                action = int(rng.integers(4))
            else:
                action = best_action(Q[state], rng)

            s, reward, terminated, truncated, _ = env.step(action)
            target = reward if terminated else reward + gamma * np.max(Q[s])
            Q[state, action] += alpha * (target - Q[state, action])

            rewards[i] += reward
            state = s
            done = terminated or truncated

    env.close()
    return Q, rewards

# Evaluate the trained agent without exploration
def evaluate(Q, seed):
    env = gym.make("FrozenLake-v1")
    rng = np.random.default_rng(seed + 30000)
    successes = 0

    for i in range(500):
        state, _ = env.reset(seed=seed + 40000 if i == 0 else None)
        done = False
        while not done:
            action = best_action(Q[state], rng)
            state, reward, terminated, truncated, _ = env.step(action)
            successes += reward
            done = terminated or truncated

    env.close()
    return successes / 500

# Repeat each configuration five times
def experiment(name, episodes=5000, alpha=0.8, gamma=0.95,
               strategy="linear", decay=0.995):
    rewards, scores = [], []

    for i in range(5):
        seed = 2026 + i * 101
        Q, r = train(episodes, alpha, gamma, strategy, decay, seed)
        rewards.append(r)
        scores.append(evaluate(Q, seed + 1000000))

    rewards = np.array(rewards)
    training = np.mean(rewards[:, -500:])
    evaluation = np.mean(scores)
    std = np.std(scores, ddof=1)

    print(f"{name}: Training = {training:.4f}, Evaluation = {evaluation:.4f} +/- {std:.4f}")

    row = [name, episodes, gamma, alpha, strategy,
           decay if strategy == "exponential" else "N/A",
           training, evaluation, std]

    return rewards, row

# Plot cumulative rewards and rolling success rates
def plot_results(results, number, title):
    for kind in ["cumulative", "success"]:
        plt.figure(figsize=(10, 6))
        ordered = sorted(results, key=lambda r: r[1][1], reverse=True)

        for rewards, row in ordered:
            if kind == "cumulative":
                values = np.cumsum(rewards, axis=1)
                x = np.arange(1, rewards.shape[1] + 1)
            else:
                values = np.array([np.convolve(r, np.ones(100)/100, "valid")
                                   for r in rewards])
                x = np.arange(100, rewards.shape[1] + 1)

            mean = np.mean(values, axis=0)
            plt.plot(x, mean, label=row[0])

            if kind == "cumulative":
                error = np.std(values, axis=0, ddof=1) / np.sqrt(5)
                plt.fill_between(x, mean-error, mean+error, alpha=0.15)
            else:
                plt.ylim(-0.02, 1.02)

        ylabel = "Cumulative Reward" if kind == "cumulative" else "Rolling Success Rate"
        plt.title(f"Experiment {number}: " + (title if kind == "cumulative" else ylabel))
        plt.xlabel("Training Episodes")
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(folder / f"experiment_{number}_{kind}.png", dpi=180)
        plt.close()

# Experiment 1: Number of training episodes
print("\nEXPERIMENT 1: TRAINING EPISODES")
exp1 = [experiment(f"{n} episodes", episodes=n, strategy="exponential", decay=0.999)
        for n in [1000, 3000, 5000]]
plot_results(exp1, 1, "Effect of Training Episodes")

# Experiment 2: Discount factor
print("\nEXPERIMENT 2: DISCOUNT FACTOR")
exp2 = [experiment(f"Gamma = {g}", gamma=g) for g in [0.8, 0.95, 0.99]]
plot_results(exp2, 2, "Effect of Discount Factor")

# Experiment 3: Epsilon decay strategies and rates
print("\nEXPERIMENT 3: EPSILON DECAY")
exp3 = [experiment(f"Exponential {d:.3f}", strategy="exponential", decay=d)
        for d in [0.990, 0.995, 0.997]]
exp3.append(experiment("Linear decay"))
plot_results(exp3, 3, "Effect of Epsilon Decay")

# Experiment 4: Learning rate
print("\nEXPERIMENT 4: LEARNING RATE")
exp4 = [experiment(f"Alpha = {a}", alpha=a) for a in [0.1, 0.4, 0.8]]
plot_results(exp4, 4, "Effect of Learning Rate")

# Final experimental results
results = exp1 + exp2 + exp3 + exp4
print("\nFINAL EXPERIMENTAL RESULTS")
print(f"{'Configuration':25s}{'Training':12s}{'Evaluation':12s}{'Std Dev'}")
for _, row in results:
    print(f"{row[0]:25s}{row[6]:<12.4f}{row[7]:<12.4f}{row[8]:.4f}")

with open(folder / "experiment_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Experiment", "Training Episodes", "Gamma", "Learning Rate",
                     "Epsilon Strategy", "Decay Rate", "Training Success Rate",
                     "Evaluation Success Rate", "Evaluation Standard Deviation"])
    for _, row in results:
        writer.writerow(row)

print("\nAll experiments completed.")
print("Results saved in:", folder.resolve())
