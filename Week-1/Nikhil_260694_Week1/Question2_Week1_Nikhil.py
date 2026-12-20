import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym


def experiment(episodes=10000, alpha=0.1, gamma=0.99, decay_strategy="exponential",
               decay_rate=0.999, epsilon_min=0.01, slippery=True):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = 1.0
    rewards_per_episode = []

    for i in range(episodes):
        state, info = env.reset()
        terminated = False
        truncated = False
        ep_reward = 0

        while not (terminated or truncated):
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            new_state, reward, terminated, truncated, info = env.step(action)

            if terminated:
                target = reward
            else:
                target = reward + gamma * np.max(q_table[new_state])
            q_table[state, action] += alpha * (target - q_table[state, action])

            state = new_state
            ep_reward += reward

        if decay_strategy == "exponential":
            epsilon = max(epsilon_min, epsilon * decay_rate)
        elif decay_strategy == "linear":
            epsilon = max(epsilon_min, epsilon - decay_rate)

        rewards_per_episode.append(ep_reward)

    env.close()
    return np.cumsum(rewards_per_episode)


def finish(ax, title):
    ax.set_title(title)
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Cumulative reward")
    ax.legend()


fig, axis = plt.subplots(2, 3, figsize=(16, 9))


for n in [1000, 3000, 10000, 30000]:
    rate = 0.01 ** (1 / (0.46 * n))
    result = experiment(episodes=n, decay_rate=rate)
    axis[0, 0].plot(result, label=f"Episodes = {n}")
    print("episodes", n, "-> total reward", result[-1])
finish(axis[0, 0], "Varying number of episodes")

for a in [0.01, 0.05, 0.1, 0.3, 0.8]:
    result = experiment(alpha=a)
    axis[0, 1].plot(result, label=f"Learning rate = {a}")
    print("alpha", a, "-> total reward", result[-1])
finish(axis[0, 1], "Varying learning rate")

for g in [0.5, 0.8, 0.9, 0.99, 1.0]:
    result = experiment(gamma=g)
    axis[0, 2].plot(result, label=f"Discount factor = {g}")
    print("gamma", g, "-> total reward", result[-1])
finish(axis[0, 2], "Varying discount factor")

for d in [0.99, 0.999, 0.9999]:
    result = experiment(decay_strategy="exponential", decay_rate=d)
    axis[1, 0].plot(result, label=f"Exponential, rate = {d}")
    print("exponential decay", d, "-> total reward", result[-1])
result = experiment(decay_strategy="linear", decay_rate=0.0002)
axis[1, 0].plot(result, label="Linear, rate = 0.0002")
print("linear decay 0.0002 -> total reward", result[-1])
finish(axis[1, 0], "Varying epsilon decay")

result = experiment(slippery=True)
axis[1, 1].plot(result, label="Slippery")
print("slippery -> total reward", result[-1])
result = experiment(slippery=False)
axis[1, 1].plot(result, label="Non slippery")
print("non slippery -> total reward", result[-1])
finish(axis[1, 1], "Slippery vs non slippery")

axis[1, 2].axis("off")

fig.suptitle("Frozen Lake with Q-learning (starting values: 10000 episodes, alpha=0.1, gamma=0.99, exponential decay 0.999)")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("frozen_lake_results.png")
plt.show()
