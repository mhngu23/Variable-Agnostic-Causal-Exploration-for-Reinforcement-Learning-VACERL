<h1 align="center">VACERL</h1>

<p align="center">
  <b>Variable-Agnostic Causal Exploration for Reinforcement Learning</b><br>
  ECML PKDD 2024. Exploration guided by cause and effect, without being told what the causal variables are.
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-031-70344-7_13"><img alt="ECML PKDD 2024" src="https://img.shields.io/badge/ECML%20PKDD-2024-2a9d8f"></a>
  <a href="https://arxiv.org/abs/2407.12437"><img alt="arXiv 2407.12437" src="https://img.shields.io/badge/arXiv-2407.12437-b31b1b"></a>
  <a href="https://rl-memory-exploration-tutorial.github.io/partc"><img alt="Notebook" src="https://img.shields.io/badge/notebook-tutorial-e9a11a"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
</p>

<p align="center">
  <img alt="The VACERL framework" src="image/framework.png" width="820">
</p>

## What it does

Reinforcement learning agents waste many steps when rewards are sparse. **VACERL** finds which past steps *caused*
success and steers exploration towards them.

1. **Find the crucial steps.** Attention picks out the observation-action steps that matter.
2. **Build a causal graph** connecting those steps.
3. **Guide the agent**, with an intrinsic reward or a hierarchy of subgoals.

No one has to define the causal variables by hand. The [paper](https://arxiv.org/abs/2407.12437) shows gains in
grid worlds, 2D games and robotics, especially with sparse rewards and noisy actions such as Noisy-TV.

## Try it in a notebook

The quickest way in: a [notebook walkthrough](https://rl-memory-exploration-tutorial.github.io/partc) of VACERL on
FrozenLake, with plots, from our AAMAS 2024 tutorial
([source](https://github.com/rl-memory-exploration-tutorial/rl-memory-exploration-tutorial.github.io/tree/main/resources/code/partC)).

## Setup

There is no pinned environment file. The code was run on Python 3.10 and imports these packages:

```bash
pip install torch stable-baselines3 minigrid gymnasium gym gymnasium-robotics wandb \
  numpy pandas matplotlib seaborn opencv-python tqdm simhash pygame
```

The `MH_*` environments also need [MiniHack](https://github.com/facebookresearch/minihack). Runs log to Weights &
Biases; use `wandb offline` to keep the logs local.

## Run it

VACERL with an intrinsic reward, on a grid world:

```bash
python main.py --env MG_1 --algorithm Updated --seed_type multi --buffer-size-causal-discovery 50
```

The other options default to the hyperparameters in Supp. D of the paper, including the ones that are tuned for each
environment (`--head_timestep`, `--number_attention`, `--policy_timestep`, `--total_timestep`).

The names of the environments differ from the paper:

| Paper | `--env` | Paper | `--env` |
|---|---|---|---|
| MG-1 | `MG_5` | MH-1 | `MH_1` |
| MG-2 | `MG_1` | MH-2 | `MH_8` |
| MG-3 | `MG_2` | MH-3 | `MH_3` |
| MG-4 | `MG_3` | MH-4 | `MH_10` |

The update of the structural parameter η defaults to the direction that minimises the MSE loss. As printed in the
paper, the formula has the opposite sign, which increases the loss; `--eta_update paper` runs that version.

| `--algorithm` | What it runs | Environments |
|---|---|---|
| `Updated` | PPO with VACERL's causal intrinsic reward | `4x4FL`, `8x8FL`, `MG_*`, `MH_*` |
| `ATTENTION` | Baseline: PPO with the attention scores as intrinsic reward | `4x4FL`, `8x8FL`, `MG_*`, `MH_*` |
| `HAC_U`, `HAC_U_loop` | Hierarchical agent with VACERL's causal subgoals, discovered once or repeatedly | `R_*` |
| `Based` | Baseline: PPO | `4x4FL`, `8x8FL`, `MG_*`, `MH_*` |
| `HER`, `HAC` | Baselines: hindsight replay, hierarchical actor-critic | `R_*` |

| `--env` | Environments |
|---|---|
| `4x4FL`, `8x8FL` | FrozenLake |
| `MG_1` to `MG_5` | MiniGrid tasks, some with a `noisy_TV` version |
| `MH_1` to `MH_10` | MiniHack rooms, mazes, corridors and river |
| `R_1` to `R_3` | Fetch robotics: reach, dense reach, pick and place |

`python main.py --help` lists every option.

## Repository layout

| Path | What |
|---|---|
| `main.py`, `main_utils.py` | Entry point, options and environments |
| `src/Causal_Discovery_Algorithm/` | Attention, causal graph, subgoal hierarchy, intrinsic reward |
| `src/Environments/` | Modified environments and wrappers |
| `src/Task_Training_Algorithm/` | PPO, HER and HAC training |

## Citation

```bibtex
@inproceedings{nguyen2024vacerl,
  title     = {Variable-Agnostic Causal Exploration for Reinforcement Learning},
  author    = {Nguyen, Minh Hoang and Le, Hung and Venkatesh, Svetha},
  booktitle = {Machine Learning and Knowledge Discovery in Databases. Research Track (ECML PKDD)},
  pages     = {216--232},
  year      = {2024},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-031-70344-7_13}
}
```
