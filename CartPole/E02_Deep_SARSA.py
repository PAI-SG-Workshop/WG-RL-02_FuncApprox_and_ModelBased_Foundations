# -*- coding: utf-8 -*-
"""E02. Deep SARSA (Q-Network SARSA)  ·  CartPole   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Q-Network  →  Deep SARSA (Q-Network SARSA)
바뀐 것   : 목표를 max 대신 실제 다음 행동 Q로
게임     : CartPole-v1 
실행     : python CartPole/E02_Deep_SARSA.py --seed 10          (결과: runs/Deep_SARSA_CartPole/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Deep SARSA (Q-Network SARSA)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : Q-network Q(s, a; θ)
Parameters : learning rate α, discount γ, batch size |B|
total_step ← 0
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        A ← A' chosen at the previous step (at the first step: ε-greedy(Q(S, ·; θ)))   ◀
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Choose A' from s_{t+1} using ε-greedy(Q(s_{t+1}, ·; θ))   ◀
        Use the current transition (s_t, a_t, r_t, s_{t+1}, d_t) as the minibatch B   (|B| = 1)
        y ← r + γ (1 − d) Q(s', A'; θ)   (on-policy target: the action actually taken next)   ◀
        Reset gradient dθ ← 0
        Take a gradient descent step on (y − Q(s, a; θ))²
        Decay ε
        s_t ← s_{t+1}
    end for
end for
"""

import argparse
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "Deep_SARSA_CartPole"
ENV_ID = "CartPole-v1"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=100000, warmup=1000, hidden=128, lr=0.0005,
    gamma=0.99, batch_size=64, buffer_size=100000, target_update=500,
    eps_start=1.0, eps_end=0.05, eps_decay_steps=20000, eval_interval=5000,
    eval_episodes=5,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


class ObsEncoder(nn.Module):
    """연속 관측 → observation_space의 low/high로 [-1, 1] 정규화. 범위가 ±∞인 차원은 그대로 둔다."""

    def __init__(self, space):
        super().__init__()
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        finite = torch.isfinite(low) & torch.isfinite(high)
        self.register_buffer("center", torch.where(finite, (high + low) / 2, torch.zeros_like(low)))
        self.register_buffer("scale", torch.where(finite, (high - low) / 2, torch.ones_like(low)))
        self.out_dim = int(space.shape[0])

    def forward(self, x):
        return (x.float() - self.center) / self.scale


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# 신경망 정의 (의사코드 Input)
# ======================================================================
class QNet(nn.Module):
    """Q(s, a; θ). 출력 (batch, 행동, atom) — atom = 1이면 스칼라 Q."""

    def __init__(self, obs_space, n_actions, hidden, atoms=1):
        super().__init__()
        Linear = nn.Linear
        self.enc = ObsEncoder(obs_space)
        self.n_actions, self.atoms = n_actions, atoms
        self.feature = nn.Sequential(nn.Linear(self.enc.out_dim, hidden), nn.ReLU())
        self.head = nn.Sequential(Linear(hidden, hidden), nn.ReLU(), Linear(hidden, n_actions * atoms))

    def forward(self, x):
        f = self.feature(self.enc(x))
        return self.head(f).view(-1, self.n_actions, self.atoms)


def q_values(net, x):
    return net(x).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    n_actions = env.action_space.n

    # [PC] Input  : Q-network Q(s, a; θ)
    q = QNet(env.observation_space, n_actions, cfg["hidden"]).to(device)
    # [PC] Parameters : learning rate α, discount γ, batch size |B|
    optimizer = optim.Adam(q.parameters(), lr=cfg["lr"])
    gamma = cfg["gamma"]
    # [PC] total_step ← 0
    total_step, update_cnt = 0, 0
    # [PC] trial_step ← T
    T = env.spec.max_episode_steps
    # [PC] Set ε_max, ε_min and the ε decay schedule
    eps_start, eps_end, eps_decay = cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"]
    epsilon = eps_start

    @torch.no_grad()
    def act_greedy(s_obs):
        return int(q_values(q, to_t([s_obs], device)).argmax(1).item())

    next_eval = cfg["eval_interval"]
    # [PC] for episode = 1, M do
    for episode in itertools.count(1):
        if total_step >= total_steps:
            break
        # [PC] done ← False
        done, ep_return, ep_len = False, 0.0, 0
        a_next = None
        # [PC] Reset the environment and observe s_1   (seed only at the first episode)
        s, _ = env.reset(seed=seed) if episode == 1 else env.reset()
        # [PC] for t = 1, T do   (or while not done)
        for t in range(1, T + 1):
            # [PC] A ← A' chosen at the previous step (at the first step: ε-greedy(Q(S, ·; θ)))
            if a_next is not None:
                a = a_next
            else:
                a = env.action_space.sample() if random.random() < epsilon else act_greedy(s)
            # [PC] Execute a_t in the environment
            s2, r, terminated, truncated, _ = env.step(a)
            # [PC] Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
            d = float(terminated)
            done = terminated or truncated
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC] Choose A' from s_{t+1} using ε-greedy(Q(s_{t+1}, ·; θ))
            a_next = env.action_space.sample() if random.random() < epsilon else act_greedy(s2)
            # [PC] Use the current transition (s_t, a_t, r_t, s_{t+1}, d_t) as the minibatch B   (|B| = 1)
            batch = dict(obs=[s], act=[a], rew=[float(r)], next_obs=[s2], done=[d], disc=[gamma], next_act=[a_next])
            sb, s2b = to_t(batch["obs"], device), to_t(batch["next_obs"], device)
            ab = to_t(batch["act"], device, torch.long)
            rb, db, discb = to_t(batch["rew"], device), to_t(batch["done"], device), to_t(batch["disc"], device)
            # [PC] y ← r + γ (1 − d) Q(s', A'; θ)   (on-policy target: the action actually taken next)
            with torch.no_grad():
                q_boot = q                                    # target network 없음: 같은 네트워크로 bootstrap
                a_next_b = to_t(batch["next_act"], device, torch.long)  # SARSA: 실제로 고른 다음 행동
                y = rb + discb * (1 - db) * q_values(q_boot, s2b).gather(1, a_next_b[:, None]).squeeze(1)
            q_sa = q_values(q, sb).gather(1, ab[:, None]).squeeze(1)
            elementwise = F.smooth_l1_loss(q_sa, y, reduction="none")
            loss = elementwise.mean()
            # [PC] Reset gradient dθ ← 0
            optimizer.zero_grad()
            # [PC] Take a gradient descent step on (y − Q(s, a; θ))²
            loss.backward()
            optimizer.step()
            update_cnt += 1

            # [PC] Decay ε
            epsilon = eps_start + min(total_step / eps_decay, 1.0) * (eps_end - eps_start)
            # [PC] s_t ← s_{t+1}
            s = s2
            if done or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        if total_step >= next_eval:
            rec.evaluate(act_greedy, total_step, cfg["eval_episodes"])
            next_eval += cfg["eval_interval"]
    env.close()
    torch.save(q.state_dict(), os.path.join(out_dir, "model.pt"))
    rec.close()


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

