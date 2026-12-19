import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt




#HYEPRPARAMETERS

epsilon = 1.0 #initial value of epsilon2
epsilon_min = 0.01 #minimum value of epsilon
epsilon_decay = 0.99 #keep this close to 1 or epsilon decays really fast
alpha=0.1 #change this to control how fast our system learns
gamma = 0.9 #ts is the discount factor, calculates how much to value future rewards
episodes = 5000


def choose_actions(q_table, state, epsilon, env):
    b = np.random.default_rng()
    if b.random()<epsilon:
        return env.action_space.sample() #explore
    else:
        return np.argmax(q_table[state]) #pick ideal action




episode_list = np.arange(1,episodes+1)



def learn(epsilon,
epsilon_min,
epsilon_decay,
alpha,
gamma,
episodes, env):

    q_table = np.zeros(shape = (env.observation_space.n, env.action_space.n))

    reward_episode = 0
    commulative_rewards = []
    training_errors = []

    for i in range(episodes):
        state, info = env.reset(seed = 67)
        terminated, truncated = False, False


        epsilon = max(epsilon_min, epsilon * epsilon_decay)


        while not (truncated or terminated): #episode loop

            a = choose_actions(q_table, state, epsilon, env) #action to perform at state s
            prev_state = state #prev state is s, next state is s'

            state, reward, terminated, truncated, info = env.step(a) #now, we jump to the next state

            training_error = reward + gamma* np.max(q_table[state]) - q_table[prev_state,a]
            q_table[prev_state,a] += alpha*(training_error)

            training_errors.append(training_error)
            reward_episode += reward

        commulative_rewards.append(reward_episode)
    return commulative_rewards


env = gym.make(
    "FrozenLake-v1",
    is_slippery = True,
    render_mode = "ansi",
    reward_schedule = (10, -5, 0) #goal, hole, reach tile reward values
)
#change properties about the environment here

env.reset(seed=67)
print(env.render())

plt.ylabel("Commulative Reward")
plt.xlabel("Episode")

plt.plot(episode_list, 
         learn(epsilon, epsilon_min, epsilon_decay, alpha, gamma, episodes, env), 
         color = 'red', 
         label = f'Epsilon Decay = {epsilon_decay}, Discount Factor = {gamma}, Episodes = {episodes}, Alpha (Learning Rate) = {alpha}'
        )

#copy paste the above line with changed parameters and colors to view the different variations.


plt.legend()
plt.show()