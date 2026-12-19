import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

def frznlake(episodes=5000,learningrate=0.8,gamma=0.95,epsilon_start=1.0,epsilon_min=0.01,decay_type="exponential",decayrate=0.001,is_slippery=True,map_name="4x4",start=42):
    env=gym.make("FrozenLake-v1",map_name=map_name,is_slippery=is_slippery)
    n_states=env.observation_space.n
    n_actions=env.action_space.n
    Q=np.zeros((n_states,n_actions))
    rangenrator=np.random.default_rng(seed=start)
    epsilon=epsilon_start
    rewards=np.zeros(episodes)
    for i in range(0,episodes):
        state,_=env.reset(seed=start+i)
        done=False
        total_reward=0
        while not done:
            if rangenrator.random()<epsilon:
                action=env.action_space.sample()
            else:
                action=int(np.argmax(Q[state]))

            next_state,reward,terminated,truncated,_=env.step(action)
            done=terminated or truncated
            best_next_q=np.max(Q[next_state])
            Q[state,action]=Q[state,action]+learningrate*(reward+gamma*(best_next_q)-Q[state,action])
            state=next_state
            total_reward =total_reward + reward
        rewards[i]=total_reward
        if decay_type=="exponential":
            epsilon=max(epsilon_min,epsilon*np.exp(-decayrate))
        elif decay_type=="linear":
            epsilon=max(epsilon_min,epsilon-(epsilon_start-epsilon_min)/episodes)

    env.close()
    cumulative_rewards=np.cumsum(rewards)
    return cumulative_rewards,rewards,Q

experiments = {
    "Baseline (gamma=0.95, exp decay)": dict(episodes=5000, gamma=0.95, decay_type="exponential", decayrate=0.001),
    "Low gamma (gamma=0.50)": dict(episodes=5000, gamma=0.50, decay_type="exponential", decayrate=0.001),
    "Linear epsilon decay": dict(episodes=5000, gamma=0.95, decay_type="linear"),
    "Deterministic (is_slippery=False)": dict(episodes=5000, gamma=0.95, is_slippery=False),
}

plt.figure(figsize=(10, 6))
for label, params in experiments.items():
    cum_rewards, raw_rewards, _ = frznlake(**params)
    plt.plot(cum_rewards, label=label)
    plt.xlabel("Episodes")
    plt.ylabel("Cumulative Rewards")
    plt.show()
    print(f"{label} -> Total Wins: {int(cum_rewards[-1])} , Last 500 Win Rate: {raw_rewards[-500:].mean():.2%}")