import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gymnasium.wrappers import TimeLimit
from warehouse_env import WarehouseEnv

GAMMA = 0.95
base = WarehouseEnv()
env = TimeLimit(base, max_episode_steps=100)
nS, nA = 25, 4
print("obs", base.observation_space, "act", base.action_space)

# ---- Value iteration (Bellman optimality, uses known P) ----
V = np.zeros(nS); deltas = []
while True:
    Vn = np.zeros(nS)
    for s in range(nS):
        Vn[s] = max(sum(p*(r + GAMMA*V[s2]*(not t)) for p,s2,r,t in base.P[s][a]) for a in range(nA))
    d = np.max(np.abs(Vn-V)); deltas.append(d); V = Vn
    if d < 1e-8: break
Qvi = np.array([[sum(p*(r + GAMMA*V[s2]*(not t)) for p,s2,r,t in base.P[s][a]) for a in range(nA)] for s in range(nS)])
pol_vi = Qvi.argmax(1)
print("VI iterations:", len(deltas), "V(start)=", V[0])

# ---- Q-learning ----
def qlearn(episodes=20000, alpha=0.1, eps_decay=0.9995, seed=0):
    rng = np.random.default_rng(seed); Q = np.zeros((nS,nA)); eps=1.0; rets=[]
    for ep in range(episodes):
        s,_ = env.reset(seed=seed if ep==0 else None); done=False; G=0; t=0
        while not done:
            a = int(rng.integers(nA)) if rng.random()<eps else int(rng.choice(np.flatnonzero(Q[s]==Q[s].max())))
            s2,r,term,trunc,_ = env.step(a); done = term or trunc
            Q[s,a] += alpha*(r + GAMMA*Q[s2].max()*(not term) - Q[s,a])
            G += r*(GAMMA**t); t+=1; s=s2
        rets.append(G); eps=max(0.01, eps*eps_decay)
    return Q, np.array(rets)

Qs, runs = [], []
for sd in range(3):
    Q, R = qlearn(seed=sd); Qs.append(Q); runs.append(R)
Q = Qs[0]; pol_q = Q.argmax(1)
free = [s for s in range(nS) if base._rc(s) not in base.walls|base.hazards|{base.goal}]
agree = np.mean([pol_vi[s]==pol_q[s] for s in free])
Vq = Q.max(1)
print("policy agreement on free cells: %.2f" % agree)
print("max |V_vi - V_q| over free cells: %.3f" % max(abs(V[s]-Vq[s]) for s in free))
print("V_vi(start)=%.3f  V_q(start)=%.3f" % (V[0], Vq[0]))

def evaluate(pol, n=2000):
    e = TimeLimit(WarehouseEnv(), 100); rets=[]; succ=0
    for i in range(n):
        s,_ = e.reset(seed=7 if i==0 else None); done=False; G=0; t=0
        while not done:
            s,r,term,trunc,_ = e.step(int(pol[s])); G+=r*(GAMMA**t); t+=1; done=term or trunc
        rets.append(G); succ += (r==20.0)
    return np.mean(rets), succ/n
print("eval VI:", evaluate(pol_vi)); print("eval Q :", evaluate(pol_q))
print("eval Q (3 seeds):", [evaluate(q.argmax(1)) for q in Qs])
print("deltas first:", deltas[:5], "n=", len(deltas))
# ---- layout text ----
print(WarehouseEnv().render())

# ---- Plots ----
arrows = {0:"\u2191",1:"\u2193",2:"\u2190",3:"\u2192"}
def heat(ax, Vv, pol, title):
    M = np.full((5,5), np.nan)
    for s in free: M[base._rc(s)] = Vv[s]
    im = ax.imshow(M, cmap="YlGn"); ax.set_title(title, fontsize=10)
    for s in range(nS):
        r,c = base._rc(s)
        if (r,c) in base.walls: ax.text(c,r,"WALL",ha="center",va="center",fontsize=7,color="k"); ax.add_patch(plt.Rectangle((c-.5,r-.5),1,1,color="#888"))
        elif (r,c) in base.hazards: ax.add_patch(plt.Rectangle((c-.5,r-.5),1,1,color="#e57373")); ax.text(c,r,"HAZARD",ha="center",va="center",fontsize=6)
        elif (r,c)==base.goal: ax.add_patch(plt.Rectangle((c-.5,r-.5),1,1,color="#64b5f6")); ax.text(c,r,"GOAL",ha="center",va="center",fontsize=7)
        else: ax.text(c,r,f"{arrows[int(pol[s])]}\n{Vv[s]:.1f}",ha="center",va="center",fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig,axs = plt.subplots(1,2,figsize=(8,3.8))
heat(axs[0], V, pol_vi, "Value iteration: V*(s) and policy")
heat(axs[1], Vq, pol_q, "Q-learning: max Q(s,a) and policy")
plt.tight_layout(); plt.savefig("p3_values.png", dpi=170); plt.close()

fig,axs = plt.subplots(1,2,figsize=(8,3.2))
axs[0].semilogy(deltas); axs[0].set_xlabel("Iteration"); axs[0].set_ylabel("max |V_new - V_old|"); axs[0].set_title("Value iteration convergence",fontsize=10); axs[0].grid(alpha=.3)
w=200
for i,R in enumerate(runs):
    axs[1].plot(np.convolve(R, np.ones(w)/w, mode="valid"), label=f"seed {i}", alpha=.8)
axs[1].axhline(V[0], color="k", ls="--", label="V*(start) from VI")
axs[1].set_xlabel("Episode"); axs[1].set_ylabel("Discounted return (moving avg 200)"); axs[1].set_title("Q-learning learning curve",fontsize=10); axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("p3_curves.png", dpi=170); plt.close()
