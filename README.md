# WG-RL-02 FuncApprox_and_ModelBased_Foundations

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol10 Ch06~07 · Environments: Acrobot, CartPole, FrozenLake, HalfCheetah, InvertedPendulum, MountainCar, MountainCarContinuous, Pendulum

From tables to function approximation, first neural value functions, model learning and MPC basics.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| D14 | Table Q-Learning with State Discretization | D07 → continuous states mapped to bins | [Acrobot](Acrobot/D14_Table_Q_Discretized.py)<br>[CartPole](CartPole/D14_Table_Q_Discretized.py)<br>[MountainCar](MountainCar/D14_Table_Q_Discretized.py)<br>[MountainCarContinuous](MountainCarContinuous/D14_Table_Q_Discretized.py)<br>[Pendulum](Pendulum/D14_Table_Q_Discretized.py) | Done | D(Tab)_07.01~07.12 | V10 06_02 |
| E01 | Q-Network | D07 → neural Q, updated from the current transition | [CartPole](CartPole/E01_Q_Network.py)<br>[FrozenLake](FrozenLake/E01_Q_Network.py)<br>[MountainCar](MountainCar/E01_Q_Network.py) | Done | E-13 | V10 06_04 |
| E02 | Deep SARSA | E01 → target uses the next action actually taken | [CartPole](CartPole/E02_Deep_SARSA.py)<br>[FrozenLake](FrozenLake/E02_Deep_SARSA.py)<br>[MountainCar](MountainCar/E02_Deep_SARSA.py) | Done | E-14 | V10 06_04 |
| W00 | MuJoCo Physics Basics | - → observe state + action → next state | [InvertedPendulum](InvertedPendulum/W00_MuJoCo_Basics.py) | Done |  | V10 07_01 |
| W01 | Dynamics Model (one step) | - → supervised (s, a) → Δs | [HalfCheetah](HalfCheetah/W01_Dynamics_Model.py) | Done |  | V10 07_01 |
| W02 | Multi-step Prediction | W01 → open-loop rollout error over the horizon | [HalfCheetah](HalfCheetah/W02_Multi_step_Prediction.py) | Done |  | V10 07_01 |
| W03 | Model-based RL (random-shooting MPC) | W01 + D11 → evaluate candidate sequences with the model | [CartPole](CartPole/W03_MPC_Random_Shooting.py)<br>[HalfCheetah](HalfCheetah/W03_MPC_Random_Shooting.py) | Done |  | V10 07_02 |
| D17 | Linear Function Approximation (semi-gradient SARSA) | D06 → linear values on tile-coded features | [CartPole](CartPole/D17_Linear_SARSA_Tile_Coding.py)<br>[MountainCar](MountainCar/D17_Linear_SARSA_Tile_Coding.py) | Done |  | V10 06_01 |

8 of 8 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| Deep_SARSA_CartPole | 5 | 0/5 | - | 9.652 | - |
| Deep_SARSA_FrozenLake | 5 | 5/5 | 2937 | 0.930 | - |
| Deep_SARSA_MountainCar | 5 | 0/5 | - | -200.000 | - |
| Dynamics_Model_HalfCheetah | 5 | - | - | - | - |
| Linear_SARSA_Tile_Coding_CartPole | 5 | 4/5 | 905 | 448.262 | - |
| Linear_SARSA_Tile_Coding_MountainCar | 5 | 0/5 | - | -114.548 | - |
| MPC_Random_Shooting_CartPole | 5 | 0/5 | - | 152.709 | - |
| MPC_Random_Shooting_HalfCheetah | 5 | 0/5 | - | 90.095 | - |
| MuJoCo_Basics_InvertedPendulum | 5 | - | - | - | - |
| Multi_step_Prediction_HalfCheetah | 5 | - | - | - | - |
| Q_Network_CartPole | 5 | 0/5 | - | 9.548 | - |
| Q_Network_FrozenLake | 5 | 5/5 | 2363 | 0.932 | - |
| Q_Network_MountainCar | 5 | 0/5 | - | -200.000 | - |
| Table_Q_Discretized_Acrobot | 5 | 0/5 | - | -322.074 | - |
| Table_Q_Discretized_CartPole | 5 | 5/5 | 2196 | 460.574 | - |
| Table_Q_Discretized_MountainCar | 5 | 0/5 | - | -151.294 | - |
| Table_Q_Discretized_MountainCarContinuous | 5 | 0/5 | - | -0.499 | - |
| Table_Q_Discretized_Pendulum | 5 | 0/5 | - | -620.901 | - |

Source: results/summary.csv; curves: results/curves/

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-02_FuncApprox_and_ModelBased_Foundations
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### D14 Table Q-Learning with State Discretization

Parent: D07 · Change: continuous states mapped to bins

```text
Parameters : step size α ∈ (0, 1], ε schedule (decaying), discount γ, number of episodes M
Discretize: S ← index of the bin of each observation dimension (clipped to fixed bounds);   ◀
    for continuous actions use K evenly spaced action levels (A = level index)
Initialize Q(s, a) ← 0 for all s, a
for episode = 1, M do
    Observe o_1 and set S ← discretize(o_1)   (seed only at the first episode)   ◀
    for each step of the episode (until S is terminal or truncated) do
        Choose A from S using ε-greedy(Q)
        Take action A, observe R, o' and d;  S' ← discretize(o')   (d = 1 only if terminal)   ◀
        Q(S, A) ← Q(S, A) + α [R + γ (1 − d) max_a Q(S', a) − Q(S, A)]
        S ← S'
    end for
    Decay ε
end for
```

### E01 Q-Network

Parent: D07 · Change: neural Q, updated from the current transition

```text
Input  : Q-network Q(s, a; θ)
Parameters : learning rate α, discount γ, batch size |B|
total_step ← 0
trial_step ← T
Set ε_max, ε_min and the ε decay schedule
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1   (seed only at the first episode)
    for t = 1, T do   (or while not done)
        With probability ε select a random action a_t, otherwise a_t ← argmax_a Q(s_t, a; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and d_t   (d_t = 1 only if s_{t+1} is terminal; time-limit truncation is not terminal)
        Use the current transition (s_t, a_t, r_t, s_{t+1}, d_t) as the minibatch B   (|B| = 1)
        y ← r + γ (1 − d) max_a' Q(s', a'; θ)
        Reset gradient dθ ← 0
        Take a gradient descent step on (y − Q(s, a; θ))²
        Decay ε
        s_t ← s_{t+1}
    end for
end for
```

### E02 Deep SARSA

Parent: E01 · Change: target uses the next action actually taken

```text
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
```

### W00 MuJoCo Physics Basics

Parent: - · Change: observe state + action → next state

```text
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
```

### W01 Dynamics Model (one step)

Parent: - · Change: supervised (s, a) → Δs

```text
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
```

### W02 Multi-step Prediction

Parent: W01 · Change: open-loop rollout error over the horizon

```text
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
```

### W03 Model-based RL (random-shooting MPC)

Parent: W01 + D11 · Change: evaluate candidate sequences with the model

```text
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
```

### D17 Linear Function Approximation (semi-gradient SARSA)

Parent: D06 · Change: linear values on tile-coded features

```text
Input  : features x(s) ∈ {0, 1}^d from tile coding (n tilings, each a shifted grid); q̂(s, a, w) = w_aᵀ x(s)   ◀
Parameters : step size α (divided by the number of tilings), ε schedule (decaying), discount γ, number of episodes M
Initialize weights w_a ← 0 for every action a   ◀
for episode = 1, M do
    Initialize S (reset the environment; seed only at the first episode)
    Choose A from S using ε-greedy(q̂)
    for each step of the episode (until S is terminal or truncated) do
        Take action A, observe R, S' and d (d = 1 only if S' is terminal)
        Choose A' from S' using ε-greedy(q̂)
        w_A ← w_A + α [R + γ (1 − d) q̂(S', A', w) − q̂(S, A, w)] ∇q̂(S, A, w),   ∇q̂(S, A, w) = x(S)   ◀
        S ← S',  A ← A'
    end for
    Decay ε
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
