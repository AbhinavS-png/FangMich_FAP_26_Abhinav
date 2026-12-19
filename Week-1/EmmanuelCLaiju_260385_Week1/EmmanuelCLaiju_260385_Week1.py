import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym
def experiment(episodes=10000, lr=0.1, discount=0.95, decay_rate=0.001, 
                   min_epsilon=0.01, decay_strategy="exponential", is_Slippery=True):
    env = gym.make("FrozenLake-v1", is_slippery=is_Slippery)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = 1.0
    rewards_per_episode = []

    for i in range(episodes):
        state, info = env.reset()
        terminated, truncated = False, False
        ep_reward = 0

        while (terminated==False) and (truncated == False):
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            state1, reward, terminated, truncated, info = env.step(action)
            if (terminated== True):
                target= reward 
            else:
                target=reward+discount * np.max(q_table[state1])       
            q_table[state, action] += lr * (target - q_table[state, action])
            state = state1
            ep_reward += reward
        if decay_strategy == "exponential":
            epsilon = max(min_epsilon, epsilon * np.exp(-decay_rate))
        elif decay_strategy == "linear":
            epsilon = max(min_epsilon, epsilon - decay_rate)

        rewards_per_episode.append(ep_reward)

    env.close()
    return np.cumsum(rewards_per_episode)
condition=str(input("Do you want a stochastic environment?(y/n)"))
i=0
j=0
if condition=="y":
    fig,axis=plt.subplots(2,2,figsize=(13,9))
    for learning in [0.01,0.1,0.5]:
      finalreward=experiment(episodes= 10000,lr=learning)
      axis[0,0].plot(finalreward,label=f"Learning Rate={learning}")
    axis[0,0].set_title("Rewards against varying Learning Rates ")  
    axis[0,0].set_xlabel("Episodes")
    axis[0,0].set_ylabel("Rewards")
    axis[0,0].legend()
    for gamma in [1,0.95,0.7,0.5]:
        finalreward=experiment(discount=gamma)
        axis[0,1].plot(finalreward,label=f"Discount Factor={gamma}")
    axis[0,1].set_title("Rewards against varying Discount Factor ")
    axis[0,1].set_xlabel("Episodes")
    axis[0,1].set_ylabel("Rewards")
    axis[0,1].legend()  
    for strat in ["exponential","linear"]:
        
        for drate in [0.001,0.002,0.003,0.01]:
            finalreward=experiment(decay_strategy=strat,decay_rate=drate)
            axis[1,i].plot(finalreward,label=f"Decay rate={drate}")
        axis[1,i].set_title("Rewards against varying DecayRates for "+strat+" strategy ")    
        axis[1,i].set_xlabel("Episodes")
        axis[1,i].set_ylabel("Rewards")
        axis[1,i].legend()
        i=i+1
    fig.suptitle("Frozen Lake observations for a stochastic Environment")
    plt.tight_layout(h_pad=2.5, rect=[0, 0, 1, 0.95])    
    plt.show()    
elif condition=="n":
        fig,axis=plt.subplots(2,2,figsize=(13,9))
        for learning in [0.01,0.1,0.5]:
          finalreward=experiment(episodes= 2000,lr=learning,is_Slippery=False)
          axis[0,0].plot(finalreward,label=f"Learning Rate={learning}")
        axis[0,0].set_title("Rewards against varying Learning Rates ")  
        axis[0,0].set_xlabel("Episodes")
        axis[0,0].set_ylabel("Rewards")
        axis[0,0].set_xlim(1500,2000)
        axis[0,0].legend()
        for gamma in [1,0.95,0.7,0.5]:
            finalreward=experiment(discount=gamma,episodes= 5000,is_Slippery=False)
            axis[0,1].plot(finalreward,label=f"Discount Factor={gamma}")
        axis[0,1].set_title("Rewards against varying Discount Factor ")
        axis[0,1].set_xlabel("Episodes")
        axis[0,1].set_ylabel("Rewards")
        axis[0,1].set_xlim(4500,5000)
        axis[0,1].set_ylim(3200,3550)
        axis[0,1].legend()  
        for strat in ["exponential","linear"]:
            
            for drate in [0.001,0.002,0.003,0.01]:
                finalreward=experiment(episodes= 2500,decay_strategy=strat,decay_rate=drate,is_Slippery=False)
                axis[1,j].plot(finalreward,label=f"Decay rate={drate}")
            axis[1,j].set_title("Rewards against varying DecayRates for "+strat+" strategy ")    
            axis[1,j].set_xlabel("Episodes")
            axis[1,j].set_ylabel("Rewards")
            axis[1,j].legend()
            j=j+1
        fig.suptitle("Frozen Lake observations for a non stochastic Environment")   
        plt.tight_layout(h_pad=2.5, rect=[0, 0, 1, 0.95])  
        plt.show()        
else:
    print("Invalid input")




