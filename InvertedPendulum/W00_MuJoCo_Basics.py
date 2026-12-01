# -*- coding: utf-8 -*-
"""W00. MuJoCo 물리 기초  ·  InvertedPendulum   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  MuJoCo 물리 기초
바뀐 것   : state + action → next state 관찰
게임     : InvertedPendulum-v5  
실행     : python InvertedPendulum/W00_MuJoCo_Basics.py --seed 10          (결과: runs/MuJoCo_Basics_InvertedPendulum/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 제어 알고리즘 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — MuJoCo 물리 기초   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : MuJoCo environment (physics simulator), observation space, action space
Parameters : number of steps N
Reset the environment and observe s_0
for t = 0, N − 1 do
    Sample a random action a_t ~ Uniform(action space)
    Execute a_t; the simulator integrates the physics and returns s_{t+1}, r_t, terminated, truncated
    Record (s_t, a_t, r_t, s_{t+1}) and the state change Δs = s_{t+1} − s_t
    if terminated or truncated then reset the environment
end for
Report episode lengths, |Δs| per dimension, and the action–Δs correlation
"""

import argparse
import csv
import heapq
import json
import os
import random
import time
from collections import defaultdict, deque

import numpy as np
import gymnasium as gym


NAME = "MuJoCo_Basics_InvertedPendulum"
ENV_ID = "InvertedPendulum-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (budget = 이 알고리즘의 예산 단위, 실행 인자 --budget으로 바꿀 수 있음)
CFG = dict(
    budget=1000, print_first=10,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 성공 판정, 결과 기록
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def is_success(terminated, reward):
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


def finish(out_dir, summary):
    """의사코드 밖: 에피소드 판정이 없는 알고리즘(밴딧, 탐색, DP, 예측)의 결과 저장."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] " + ", ".join(f"{k}={v}" for k, v in summary.items() if not isinstance(v, (list, dict))), flush=True)
    print("RL_RUN_END status=ok", flush=True)


# ======================================================================
# train(): 의사코드 순서 (학습 없음 — 물리 시뮬레이터 관찰)
# ======================================================================
def train(seed, budget, out_dir, name):
    cfg = CFG
    seed_everything(seed)
    env = make_env()
    env.action_space.seed(seed)
    t0 = time.time()

    # [PC] Input  : MuJoCo environment (physics simulator), observation space, action space
    print(f"[env] {ENV_ID} obs={env.observation_space.shape} action={env.action_space}", flush=True)
    # [PC] Parameters : number of steps N
    N = budget
    S, A, DS, lengths = [], [], [], []
    ep_len = 0
    # [PC] Reset the environment and observe s_0
    s, _ = env.reset(seed=seed)
    # [PC] for t = 0, N − 1 do
    for t in range(N):
        # [PC] Sample a random action a_t ~ Uniform(action space)
        a = env.action_space.sample()
        # [PC] Execute a_t; the simulator integrates the physics and returns s_{t+1}, r_t, terminated, truncated
        s2, r, terminated, truncated, _ = env.step(a)
        # [PC] Record (s_t, a_t, r_t, s_{t+1}) and the state change Δs = s_{t+1} − s_t
        S.append(s)
        A.append(a)
        DS.append(s2 - s)
        ep_len += 1
        if t < cfg["print_first"]:
            print(f"t={t:03d} a={np.round(a, 3)} s={np.round(s, 3)} -> s'={np.round(s2, 3)} r={float(r):.3f}", flush=True)
        # [PC] if terminated or truncated then reset the environment
        if terminated or truncated:
            lengths.append(ep_len)
            ep_len = 0
            s, _ = env.reset()
        else:
            s = s2
    # [PC] Report episode lengths, |Δs| per dimension, and the action–Δs correlation
    A, DS = np.asarray(A, dtype=float), np.asarray(DS, dtype=float)
    corr = [float(np.corrcoef(A[:, 0], DS[:, j])[0, 1]) for j in range(DS.shape[1])]
    env.close()
    finish(out_dir, dict(name=name, seed=seed, steps=N, episodes=len(lengths),
                         mean_episode_length=round(float(np.mean(lengths)), 2) if lengths else None,
                         mean_abs_delta=[round(float(v), 5) for v in np.abs(DS).mean(0)],
                         corr_action0_delta=[round(c, 4) for c in corr], wall_sec=round(time.time() - t0, 2)))


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="number of environment steps (default: CFG['budget'])")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.budget or CFG["budget"], out, NAME)

