import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

env = gym.make('FrozenLake-v1', reward_schedule=(1, 0, 0), is_slippery = False)
q_table = np.zeros((env.observation_space.n, env.action_space.n))

gamma = 0.95
alpha = 0.001
episodes = 20000

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

rewards_per_episode = []

for episode in range(episodes):
    state, info = env.reset()
    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        if np.random.random() < epsilon:
            action = np.random.randint(4)
        else:
            q_values = q_table[state]
            max_value = max(q_values)
            best = np.where(q_values == max_value)[0]
            action = np.random.choice(best)

        next_state, reward, terminated, truncated, info = env.step(action)

        old_value = q_table[state, action]
        new_max = np.max(q_table[next_state])

        target = reward + gamma * new_max * (1 - terminated)
        q_table[state, action] = old_value + alpha * (target - old_value)

        state = next_state
        total_reward = total_reward + reward

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    rewards_per_episode.append(total_reward)

env.close()

plt.figure(figsize=(10, 5))

plt.plot(rewards_per_episode, alpha=0.5,
         label="Reward per episode")

#cumulative_rewards = np.cumsum(rewards_per_episode)

#plt.plot(cumulative_rewards, label="Cumulative Reward")

moving_average = []

for i in range(99, episodes):
    average = np.mean(rewards_per_episode[i-99:i+1])
    moving_average.append(average)

plt.plot(
    range(99, episodes),
    moving_average,
    label="100-episode moving average"
)

plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.title("Frozen Lake")
plt.legend()
plt.grid()
plt.show()
