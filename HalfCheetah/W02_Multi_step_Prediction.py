# -*- coding: utf-8 -*-
"""W02. Multi-step Prediction  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : Dynamics Model (1-step)  →  Multi-step Prediction
바뀐 것   : H step open-loop rollout 누적 오차
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/W02_Multi_step_Prediction.py --seed 10          (결과: runs/Multi_step_Prediction_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — Multi-step Prediction   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : dynamics network f(s, a; θ) that predicts the state change Δs = s' − s
Parameters : number of random transitions N, epochs E, minibatch size |B|, learning rate α
Collect D = {(s, a, s')} with random actions (reset when an episode ends); hold out 10% as D_test
Compute mean and std of s, a and Δs on D_train; train on normalized values
for epoch = 1, E do
    for each minibatch B ⊂ D_train do
        L ← (1/|B|) Σ ‖f(s, a; θ) − Δs‖²
        θ ← θ − α ∇_θ L
    end for
    Evaluate the one-step MSE on D_test
end for
for each of K test start states do: replay a recorded random action sequence of length H   ◀
    ŝ_{k+1} ← ŝ_k + f(ŝ_k, a_k; θ) (open loop, the model feeds its own predictions back)   ◀
    e_k ← ‖ŝ_k − s_k‖² for k = 1 … H   ◀
Report the mean error e_k for each horizon k (compounding error)   ◀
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


NAME = "Multi_step_Prediction_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    total_steps=50000, hidden=256, lr=0.001, epochs=20,
    batch_size=256, horizon=25, rollouts=20,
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


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 실행의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)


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
# 동역학 신경망과 자료 수집 (의사코드 Input · collect)
# ======================================================================
class Dynamics(nn.Module):
    """f(s, a; θ) → Δs (정규화된 입력·출력)."""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, obs_dim))

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


def collect(env, n, seed):
    S, A, S2 = [], [], []
    s, _ = env.reset(seed=seed)
    for _ in range(n):
        a = env.action_space.sample()
        s2, _, terminated, truncated, _ = env.step(a)
        S.append(s)
        A.append(a)
        S2.append(s2)
        s = env.reset()[0] if (terminated or truncated) else s2
    return (np.asarray(x, dtype=np.float32) for x in (S, A, S2))


# ======================================================================
# train(): 의사코드 순서
# ======================================================================
def train(seed, total_steps, out_dir, device, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    device = pick_device(device)
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]

    # [PC] Input  : dynamics network f(s, a; θ) that predicts the state change Δs = s' − s
    f = Dynamics(obs_dim, act_dim, cfg["hidden"]).to(device)
    # [PC] Parameters : number of random transitions N, epochs E, minibatch size |B|, learning rate α
    N, E, B = total_steps, cfg["epochs"], cfg["batch_size"]
    opt = optim.Adam(f.parameters(), lr=cfg["lr"])
    # [PC] Collect D = {(s, a, s')} with random actions (reset when an episode ends); hold out 10% as D_test
    S, A, S2 = collect(env, N, seed)
    D = S2 - S
    perm = np.random.default_rng(seed).permutation(N)
    n_test = N // 10
    test, tr = perm[:n_test], perm[n_test:]
    # [PC] Compute mean and std of s, a and Δs on D_train; train on normalized values
    s_mu, s_sd = S[tr].mean(0), S[tr].std(0) + 1e-6
    a_mu, a_sd = A[tr].mean(0), A[tr].std(0) + 1e-6
    d_mu, d_sd = D[tr].mean(0), D[tr].std(0) + 1e-6
    T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    Sn, An, Dn = T((S - s_mu) / s_sd), T((A - a_mu) / a_sd), T((D - d_mu) / d_sd)
    log = []
    # [PC] for epoch = 1, E do
    for epoch in range(1, E + 1):
        # [PC] for each minibatch B ⊂ D_train do
        for idx in np.array_split(np.random.default_rng(seed + epoch).permutation(tr), max(len(tr) // B, 1)):
            # [PC] L ← (1/|B|) Σ ‖f(s, a; θ) − Δs‖²
            loss = ((f(Sn[idx], An[idx]) - Dn[idx]) ** 2).mean()
            # [PC] θ ← θ − α ∇_θ L
            opt.zero_grad()
            loss.backward()
            opt.step()
        # [PC] Evaluate the one-step MSE on D_test
        with torch.no_grad():
            pred = f(Sn[test], An[test]).cpu().numpy() * d_sd + d_mu
        mse = float(((pred - D[test]) ** 2).mean())
        log.append((epoch, float(loss), mse))
        print(f"[epoch {epoch:02d}] train_loss={float(loss):.5f} test_mse_raw={mse:.6f}", flush=True)
    summary = dict(name=name, seed=seed, transitions=N, epochs=E, final_test_mse=round(mse, 6),
                   baseline_mse_zero_change=round(float((D[test] ** 2).mean()), 6))
    # [PC] for each of K test start states do: replay a recorded random action sequence of length H
    H, K = cfg["horizon"], cfg["rollouts"]
    err = np.zeros((K, H))
    test_env = make_env()
    for k in range(K):
        s, _ = test_env.reset(seed=seed + 10_000 + k)
        s_hat = s.astype(np.float32).copy()
        for h in range(H):
            a = test_env.action_space.sample()
            s, _, terminated, truncated, _ = test_env.step(a)
            # [PC] ŝ_{k+1} ← ŝ_k + f(ŝ_k, a_k; θ) (open loop, the model feeds its own predictions back)
            with torch.no_grad():
                dn = f(T((s_hat - s_mu) / s_sd)[None], T((a - a_mu) / a_sd)[None])[0].cpu().numpy()
            s_hat = s_hat + dn * d_sd + d_mu
            # [PC] e_k ← ‖ŝ_k − s_k‖² for k = 1 … H
            err[k, h] = float(((s_hat - s) ** 2).mean())
            if terminated or truncated:
                err[k, h + 1:] = np.nan
                break
    test_env.close()
    # [PC] Report the mean error e_k for each horizon k (compounding error)
    per_h = np.nanmean(err, 0)
    with open(os.path.join(out_dir, "rollout_error.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["horizon", "mse"])
        w.writerows([(h + 1, round(float(v), 6)) for h, v in enumerate(per_h)])
    summary.update(rollout_mse_h1=round(float(per_h[0]), 6), rollout_mse_hmax=round(float(per_h[-1]), 6), horizon=H)
    env.close()
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss_norm", "test_mse_raw"])
        w.writerows(log)
    torch.save(f.state_dict(), os.path.join(out_dir, "model.pt"))
    summary["wall_sec"] = round(time.time() - t0, 1)
    finish(out_dir, summary)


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

