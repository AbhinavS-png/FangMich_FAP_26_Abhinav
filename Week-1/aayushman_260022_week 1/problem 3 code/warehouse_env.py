import numpy as np
import gymnasium as gym
from gymnasium import spaces

class WarehouseEnv(gym.Env):
    """5x5 warehouse. Robot starts top-left, must reach the goal (bottom-right)
    avoiding hazards, with walls blocking movement and slippery floors."""
    metadata = {"render_modes": ["ansi"]}
    
    # actions: 0=Up 1=Down 2=Left 3=Right
    MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
    PERP = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}

    def __init__(self, slip=0.2, step_cost=-1.0, goal_reward=20.0, hazard_penalty=-10.0, render_mode=None):
        self.n = 5
        self.walls = {(1, 1), (2, 3)}
        self.hazards = {(1, 3), (3, 1)}
        self.start, self.goal = (0, 0), (4, 4)
        self.slip, self.step_cost = slip, step_cost
        self.goal_reward, self.hazard_penalty = goal_reward, hazard_penalty
        self.observation_space = spaces.Discrete(self.n * self.n)
        self.action_space = spaces.Discrete(4)
        self.render_mode = render_mode
        self.P = self._build_P()
        self.s = None

    def _idx(self, rc): return rc[0] * self.n + rc[1]
    def _rc(self, s): return divmod(s, self.n)

    def _move(self, rc, a):
        dr, dc = self.MOVES[a]
        nr, nc = rc[0] + dr, rc[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n) or (nr, nc) in self.walls:
            return rc                       # bump: stay in place
        return (nr, nc)

    def _build_P(self):
        """P[s][a] = list of (prob, next_state, reward, terminated)"""
        P = {}
        for s in range(self.n * self.n):
            rc = self._rc(s)
            P[s] = {a: [] for a in range(4)}
            for a in range(4):
                if rc in self.walls or rc in self.hazards or rc == self.goal:
                    P[s][a] = [(1.0, s, 0.0, True)]   # terminal / unreachable
                    continue
                outcomes = {a: 1 - self.slip}
                for p in self.PERP[a]:
                    outcomes[p] = outcomes.get(p, 0) + self.slip / 2
                for act, prob in outcomes.items():
                    nrc = self._move(rc, act)
                    if nrc == self.goal: r, term = self.goal_reward, True
                    elif nrc in self.hazards: r, term = self.hazard_penalty, True
                    else: r, term = self.step_cost, False
                    P[s][a].append((prob, self._idx(nrc), r, term))
        return P

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.s = self._idx(self.start)
        return self.s, {}

    def step(self, a):
        trans = self.P[self.s][int(a)]
        i = self.np_random.choice(len(trans), p=[t[0] for t in trans])
        _, s2, r, term = trans[i]
        self.s = s2
        return s2, r, term, False, {}

    def render(self):
        g = [["." for _ in range(self.n)] for _ in range(self.n)]
        for w in self.walls: g[w[0]][w[1]] = "#"
        for h in self.hazards: g[h[0]][h[1]] = "H"
        g[self.goal[0]][self.goal[1]] = "G"
        r, c = self._rc(self.s if self.s is not None else 0); g[r][c] = "R"
        return "\n".join("".join(row) for row in g)
