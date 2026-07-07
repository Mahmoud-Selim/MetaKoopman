# MetaKoopman

Code accompanying *MetaKoopman* (NeurIPS 2025):
[paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2a5dd6bad2d10966a8bfa254dfb7dc76-Abstract-Conference.html)
· [project page](https://mahmoud-selim.github.io/MetaKoopman/).

MetaKoopman meta-learns a Bayesian Koopman operator over a latent
space, so that a single model can adapt in closed form to a new dynamics instance (a new
slope, gravity, friction, or joint-failure condition) from a short history, while also
producing calibrated predictive uncertainty.

This repository covers **simulated MuJoCo experiments only** — it does not include any
real-world or hardware deployment code.

The pipeline has four stages, run in order:

1. **Environments** — perturbed MuJoCo environments (`environments/`).
2. **Train an RL policy** per environment with TD3 (`TD3/`) — used later purely as a
   trajectory-generating behavior policy, not as the object of study.
3. **Collect meta-train / meta-test datasets** of (state, action) trajectories with that
   policy (`data-collection/`).
4. **Train a dynamics model** (MetaKoopman, Bayesian MetaKoopman, DKO, ...) on those
   datasets (`baselines/`).

## Repo layout

```
environments/       Perturbed MuJoCo envs (HalfCheetah, Hopper, Walker, Ant, Panda)
TD3/                 TD3 implementation used to train the data-collection policy
data-collection/     Rolls a trained TD3 policy to dump (state, action) trajectories to .npy
data/datasets/       Collected train.npy / test.npy per environment
baselines/           Dynamics-model training scripts (MetaKoopman, DKO, and variants)
  bayesian_koopman/  Cleaned-up, config-driven package for the Bayesian MetaKoopman model
configs/             YAML configs consumed by the cleaned-up training entrypoints
experiments/         Per-run logs, TensorBoard traces, and checkpoints
assets/              MuJoCo XML models perturbed at runtime (slope/gravity/friction edits)
```

## 1. Environments

Each environment (`environments/HalfCheetah.py`, `Hopper.py`, `Walker.py`, `Ant.py`,
`PandaLift.py`) is constructed with `mode="rl-train" | "meta-train" | "meta-test"`, which
selects which range the randomized shift parameter is drawn from at every `reset()`:

| Environment            | Meta-Train Range      | Meta-Test / RL-Train Range | Perturbation      |
|-------------------------|------------------------|------------------------------|-------------------|
| HalfCheetah-Slope       | `[-10°, 10°]`          | `[-15°, 15°]`                | terrain slope     |
| HalfCheetah (standard)  | —                      | —                            | none — vanilla HalfCheetah-v5, used as a stationary control |
| Walker2d-Friction       | `[0.3, 3.0]` (scale)   | `[0.2, 5.0]` (scale)         | ground friction   |
| Hopper-Gravity          | `[-1.0, 1.0]` (offset) | `[-1.5, 1.5]` (offset)       | gravity           |
| Ant-DisabledJoints      | partial joint set      | full joint set               | actuator failure  |

`HalfCheetahStationary` (`--env HalfCheetahStationary`) runs the standard, unmodified
`HalfCheetah-v5` environment from `gymnasium`, with no slope/gravity/friction shift
applied — a stationary baseline for checking whether adaptation machinery hurts
performance when there's nothing to adapt to.

`environments/PandaLift.py` additionally provides a Panda-arm lifting task with randomized
joint damping (`PandaLiftDampingEnv`): damping scale `[0.75, 1.25]` for meta-train,
`[0.6, 1.4]` for meta-test, and `[0.3, 2.0]` for RL training.

Every environment also adds Gaussian sensor noise to observations
(`observation_noise_std`, default `0.001`), and can be configured to resample its shift
parameter mid-episode rather than only at `reset()` (`dynamic_<slope|gravity|friction|damping>`,
default `False`).

## 2. Train an RL data-collection policy (TD3)

The TD3 policy is used solely to generate trajectories for the dynamics datasets; it is not used for anything else in this pipeline.

```bash
python -m TD3.main --env HalfCheetahSlope --save_model --device cuda:0
```

Key flags (see `TD3/main.py` for the full list): `--seed`, `--max_timesteps`,
`--expl_noise`, `--batch_size`, `--discount`, `--tau`. Trained actor/critic weights land in
`TD3/models/TD3_<env>_<seed>_{actor,critic}`.

## 3. Collect meta-train / meta-test datasets

`data-collection/collect_dataset.py` loads a saved TD3 policy, rolls it out, and dumps
overlapping history+future windows to a `.npy` file:

```bash
python -m data-collection.collect_dataset --env Hopper --dataset_type train \
  --dataset-size 30000 --seed 0 --device cuda:0

# Use a different seed than the one used to train the policy, so the collected
# meta-test trajectories aren't drawn from the same RNG stream as meta-train.
python -m data-collection.collect_dataset --env Hopper --dataset_type test \
  --dataset-size 5000 --seed 100 --device cuda:0
```

- `--dataset_type` (`train`/`test`) selects the environment's `mode` — `train` uses
  `meta-train`, `test` uses `meta-test` — which in turn selects the parameter range from
  the table above.
- The collector takes a uniform-random action instead of the policy's action with
  probability `random_chance` (`0.05`), to add exploration diversity to the collected
  trajectories.
- Each saved trajectory stores 32 history steps followed by 64 future steps; training
  scripts slice a shorter sub-window out of that (16 history / 32 prediction steps) at
  training time.
- Output: `data/datasets/<env>/{train,test}.npy`.

## 4. Train a dynamics model

Train the Bayesian MetaKoopman model with the config-driven entrypoint (see
`baselines/bayesian_koopman/` for the package and `configs/bayesian_koopman.yaml` for the
default hyperparameters):

```bash
python -m baselines.train_bayesiankoopman_v2 \
  -e Hopper -x experiments -i 0 --seed 10 --device cuda:0 \
  --config configs/bayesian_koopman.yaml
```
