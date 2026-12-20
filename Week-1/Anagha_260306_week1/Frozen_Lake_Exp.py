import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class QLAgent:
    def __init__(self, env, lr=0.1, g=0.99, e=1.0, e_decay=0.995, e_min=0.01):
        self.env = env
        self.lr = lr  
        self.g = g  
        self.e = e  #e-epsilon
        self.e_decay = e_decay  
        self.e_min = e_min  
        self.q_table = np.zeros((env.observation_space.n, env.action_space.n))  

    def choose_action(self, state):
        if np.random.rand() < self.e:
            return self.env.action_space.sample() 
        else:
            return np.argmax(self.q_table[state])  

    def update_q_table(self, state, action, reward, next_state):
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + self.g * self.q_table[next_state][best_next_action]
        td_delta = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.lr * td_delta  

    def decay_e(self):
        if self.e > self.e_min:
            self.e *= self.e_decay  

    def train(self, eps):
        r_per_ep = []   #ep-episode
        for episode in range(eps):
            state, info = self.env.reset()
            total_r = 0
            done = False
            while not done:
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                self.update_q_table(state, action, reward, next_state)
                state = next_state
                total_r += reward
            r_per_ep.append(total_r)
            self.decay_epsilon() 
        return r_per_ep

def get_e(ep, total_eps, strategy, start=1.0, min=0.05):
    if strategy == "exponential":
        decay = 0.995
        return max(min, start * (decay**ep))
    elif strategy == "linear":
        decay_progress = ep / (total_eps * 0.8)
        return max(min, start * (1 - decay_progress))
    elif strategy == "slow":
        decay = 0.999
        return max(min, start * (decay ** ep))
    else:
        return min
def train_agent(config):
    env = gym.make("FrozenLake-v1", is_slippery=config["slippery"])
    env.action_space.seed(250)
    state_size = env.observation_space.n
    action_size = env.action_space.n
    agent = QLAgent(env, lr=config["alpha"], g=config["gamma"])
    rewards = []
    for ep in range(config["eps"]):
        state, info = env.reset(seed=250 + ep)
        agent.e = get_e(ep, config["eps"], config["decay"])
        total_reward = 0
        while True:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.update_q_table(state, action, reward, next_state)
            state = next_state
            total_reward += reward
            if done:
                break
        rewards.append(total_reward)
    q_table = agent.q_table.copy()
    env.close()
    return q_table, rewards

def evaluate_agent(q_table, slippery=True, episodes=500):
    env = gym.make("FrozenLake-v1", is_slippery=slippery)
    successes = 0
    for ep in range(episodes):
        state, info = env.reset(seed=10000 + ep)
        while True:
            action = np.argmax(q_table[state])
            next_state, reward, terminated, truncated, info = env.step(action)
            state = next_state
            if terminated or truncated:
                if reward == 1:
                    successes += 1
                break
    env.close()
    return (successes / episodes) * 100

experiments = [
    {"name": "1000 Episodes", "eps": 1000, "alpha": 0.8, "gamma": 0.95, "decay": "exponential", "slippery": True},
    {"name": "5000 Episodes", "eps": 5000, "alpha": 0.8, "gamma": 0.95, "decay": "exponential", "slippery": True},
    {"name": "Gamma 0.80", "eps": 5000, "alpha": 0.8, "gamma": 0.80, "decay": "exponential", "slippery": True},
    {"name": "Gamma 0.99", "eps": 5000, "alpha": 0.8, "gamma": 0.99, "decay": "exponential", "slippery": True},
    {"name": "Linear Decay", "eps": 5000, "alpha": 0.8, "gamma": 0.95, "decay": "linear", "slippery": True},
    {"name": "Slow Decay", "eps": 5000, "alpha": 0.8, "gamma": 0.95, "decay": "slow", "slippery": True},
    {"name": "Non-Slippery", "eps": 5000, "alpha": 0.8, "gamma": 0.95, "decay": "exponential", "slippery": False}
]

results = []
all_rewards = {}

for config in experiments:
    print(f"Running: {config['name']}")
    q_table, rewards = train_agent(config)
    success_rate = evaluate_agent(q_table, config["slippery"])
    results.append({
        "Experiment": config["name"],
        "Episodes": config["eps"],
        "Learning Rate": config["alpha"],
        "Gamma": config["gamma"],
        "Epsilon Strategy": config["decay"],
        "Slippery": config["slippery"],
        "Success Rate (%)": success_rate
    })
    all_rewards[config["name"]] = rewards
    print(f"Success Rate: {success_rate:.2f}%")

results_df = pd.DataFrame(results)
print("\nExperiment Results:")
print(results_df.to_string(index=False))

for name, rewards in all_rewards.items():
    plt.figure(figsize=(9, 5))
    window = 100
    moving_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
    plt.plot(moving_avg)
    plt.xlabel("Episode")
    plt.ylabel("Average Reward (100-episode window)")
    plt.title(f"Q-Learning Performance: {name}")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.close()