# -*- coding: utf-8 -*-
"""W03. Model-based RL (random-shooting MPC)  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dynamics Model (1-step) + Dyna-Q  →  Model-based RL (random-shooting MPC)
바뀐 것   : 학습한 모델로 후보 행동열 평가, 첫 행동만 실행
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/W03_MPC_Random_Shooting.py --seed 10          (결과: runs/MPC_Random_Shooting_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Model-based RL (random-shooting MPC)   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : model f(s, a; θ) → (Δs, r̂, ĉ) predicting the state change, the reward and the termination logit
Parameters : planning horizon H, number of candidate sequences N, prefill steps S, retrain interval U, γ
Collect D with S random steps
while the step budget remains do   (one MPC episode per iteration)
    if at least U new steps were added: train f on D,  L = ‖Δŝ − Δs‖² + (r̂ − r)² + BCE(ĉ, d)   (normalized)
    Reset the environment and observe s
    for each step of the episode (until terminated or truncated) do
        Sample N action sequences (a_1 … a_H) uniformly at random
        Roll each sequence through f from s: ŝ ← ŝ + Δŝ, score = Σ_k γ^k alive_k r̂_k,  alive_{k+1} = alive_k (1 − σ(ĉ_k))
        Execute the first action of the best sequence; observe r, s', d; store (s, a, r, s', d) in D
        s ← s'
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


NAME = "MPC_Random_Shooting_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=25000, prefill=5000, hidden=200, lr=0.001,
    horizon=15, candidates=512, gamma=0.99, train_steps=500,
    train_every=1000, batch_size=256,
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
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False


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
# 모델 (의사코드 Input): (s, a) → Δs, r̂, 종료 logit
# ======================================================================
class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_in, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim + act_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.delta, self.reward, self.term = nn.Linear(hidden, obs_dim), nn.Linear(hidden, 1), nn.Linear(hidden, 1)

    def forward(self, s, a):
        h = self.body(torch.cat([s, a], dim=-1))
        return self.delta(h), self.reward(h).squeeze(-1), self.term(h).squeeze(-1)


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    rec = Recorder(out_dir, name, seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_in = act_dim
    low, high = env.action_space.low, env.action_space.high
    enc_a = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    # [PC] Input  : model f(s, a; θ) → (Δs, r̂, ĉ) predicting the state change, the reward and the termination logit
    model = WorldModel(obs_dim, act_in, cfg["hidden"]).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    # [PC] Parameters : planning horizon H, number of candidate sequences N, prefill steps S, retrain interval U, γ
    H, N, gamma = cfg["horizon"], cfg["candidates"], cfg["gamma"]
    D = {"s": [], "a": [], "r": [], "s2": [], "d": []}
    # [PC] Collect D with S random steps
    s, _ = env.reset(seed=seed)
    for _ in range(cfg["prefill"]):
        a = env.action_space.sample()
        s2, r, terminated, truncated, _ = env.step(a)
        for k, v in zip(D, (s, a, float(r), s2, float(terminated))):
            D[k].append(v)
        s = env.reset()[0] if (terminated or truncated) else s2
    total_step = cfg["prefill"]
    last_train = -cfg["train_every"]
    # [PC] while the step budget remains do   (one MPC episode per iteration)
    while total_step < total_steps:
        # [PC] if at least U new steps were added: train f on D,  L = ‖Δŝ − Δs‖² + (r̂ − r)² + BCE(ĉ, d)   (normalized)
        if total_step - last_train >= cfg["train_every"]:
            last_train = total_step
            S, S2 = np.asarray(D["s"], np.float32), np.asarray(D["s2"], np.float32)
            Dl = S2 - S
            s_mu, s_sd = S.mean(0), S.std(0) + 1e-6
            d_mu, d_sd = Dl.mean(0), Dl.std(0) + 1e-6
            Sn, Dn = T((S - s_mu) / s_sd), T((Dl - d_mu) / d_sd)
            An, Rt, Dt = enc_a(np.asarray(D["a"])), T(D["r"]), T(D["d"])
            for _ in range(cfg["train_steps"]):
                idx = torch.as_tensor(rng.integers(0, len(S), cfg["batch_size"]), device=device)
                dp, rp, tp = model(Sn[idx], An[idx])
                loss = ((dp - Dn[idx]) ** 2).mean() + ((rp - Rt[idx]) ** 2).mean() + \
                    F.binary_cross_entropy_with_logits(tp, Dt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            s_mu_t, s_sd_t, d_mu_t, d_sd_t = T(s_mu), T(s_sd), T(d_mu), T(d_sd)
        # [PC] Reset the environment and observe s
        s, _ = env.reset()
        ep_return, ep_len = 0.0, 0
        # [PC] for each step of the episode (until terminated or truncated) do
        while True:
            # [PC] Sample N action sequences (a_1 … a_H) uniformly at random
            seqs = rng.uniform(low, high, size=(N, H, act_dim)).astype(np.float32)
            # [PC] Roll each sequence through f from s: ŝ ← ŝ + Δŝ, score = Σ_k γ^k alive_k r̂_k,  alive_{k+1} = alive_k (1 − σ(ĉ_k))
            with torch.no_grad():
                sh = T(s).repeat(N, 1)
                score, alive = torch.zeros(N, device=device), torch.ones(N, device=device)
                for k in range(H):
                    dp, rp, tp = model((sh - s_mu_t) / s_sd_t, enc_a(seqs[:, k]))
                    sh = sh + dp * d_sd_t + d_mu_t
                    score += (gamma ** k) * alive * rp
                    alive = alive * (1.0 - torch.sigmoid(tp))
            # [PC] Execute the first action of the best sequence; observe r, s', d; store (s, a, r, s', d) in D
            a = seqs[int(score.argmax())][0]
            a = int(a) if np.ndim(a) == 0 else a
            s2, r, terminated, truncated, _ = env.step(a)
            for k, v in zip(D, (s, a, float(r), s2, float(terminated))):
                D[k].append(v)
            total_step += 1
            ep_return += float(r)
            ep_len += 1
            # [PC] s ← s'
            s = s2
            if terminated or truncated or total_step >= total_steps:
                break
        rec.episode(total_step, ep_return, ep_len, is_success(terminated, r))
        print(f"[iter] step={total_step} return={ep_return:.1f} len={ep_len} model_loss={float(loss):.4f}", flush=True)
    env.close()
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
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

