# TSCS

Code for **Learning Zero-Shot Coordination via a Scalable Two-Stage Coordination Shaping Framework** (AAAI 2027).

![Overview](assets/overview.png)

## Installation

TSCS uses the Madrona Overcooked environment. Place a local checkout of
[madrona_rl_envs](https://github.com/bsarkar321/madrona_rl_envs) inside this folder and complete its standard
Overcooked installation:

```text
TSCS/
  madrona_rl_envs/
```

Copy the layouts used in the paper into the environment:

```bash
cp layouts/*.layout madrona_rl_envs/overcooked_ai/src/overcooked_ai_py/data/layouts/
```

Install the remaining dependencies and make the environment importable:

```bash
pip install stable-baselines3 gymnasium h5py tensorboard flask "numpy<2"
export PYTHONPATH=$PWD/madrona_rl_envs:$PYTHONPATH
```

Run every command from the TSCS folder. To check the installation:

```bash
python -m tests.test_salient_action
```

## Layouts

|  | 2 agents | 3 agents | 4 agents |
|---|---|---|---|
| Pipeline | <img src="assets/layouts/pipeline_two_agents.png" width="220"> | <img src="assets/layouts/pipeline_three_agents.png" width="220"> | <img src="assets/layouts/pipeline_four_agents.png" width="220"> |
| Forced Coordination | <img src="assets/layouts/forced_coordination_two_agents.png" width="220"> | <img src="assets/layouts/forced_coordination_three_agents.png" width="220"> | <img src="assets/layouts/forced_coordination_four_agents.png" width="220"> |
| Asymmetric Advantages | <img src="assets/layouts/asymmetric_advantages_two_agents.png" width="220"> | <img src="assets/layouts/asymmetric_advantages_three_agents.png" width="220"> | <img src="assets/layouts/asymmetric_advantages_four_agents.png" width="220"> |

## Training

Each step reads the previous step's output from `runs/`. Add
`--layout <name>` to use another layout, and `--help` to see a script's
options.

```bash
# Stage 1: build a team pool with influence and diversity rewards
python -m inf_div.train_population
python -m inf_div.extract_pool
python -m inf_div.eval_checkpoints

# Stage 2: train the team predictor, then the best response with the quality reward
python -m qual.predictor.export_pool_rollouts
python -m qual.predictor.build_team_id_dataset
python -m qual.predictor.train_team_id_transformer
python -m qual.train_best_response

# Evaluate the trained agent with teammates from a pool
python -m tests.eval_with_pool --partner-pool TSCS --fixed-agent-spec <path to the trained agent>
```

The baselines are in `sp_fcp/` (self-play and FCP), `qual/mep_br/`, and
`qual/gamma/`.

## Play

Play with an example agent in your browser:

```bash
python -m tests.human_study.app --game-id 1 \
  --agent tests/human_study/example_agents/pipeline_three_agents/actor0.pt
```

Then open http://127.0.0.1:5000. Use a new `--game-id` for each game.
Player 2 moves with W, A, S, D, interacts with E, and stays with Q; player 3
uses the arrow keys, Space, and Enter.

![Demo](assets/demo.gif)

To play with LLM teammates instead, see `tests/llm/llm_game.py`. It needs
your own OpenAI or Gemini API key.

## Human-Study Data

`user_study_dataset/` contains the 180 games from our human study: 6
layouts, 3 methods (TSCS, MEP, GAMMA), and 10 games each. Every file
records who played and the actions, reward, and score at each step.

## Citation

```bibtex
@inproceedings{sheng2027tscs,
  title     = {Learning Zero-Shot Coordination via a Scalable Two-Stage Coordination Shaping Framework},
  author    = {Sheng, Wei and Paleja, Rohan},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## Acknowledgements

This code builds on madrona_rl_envs, Madrona, and overcooked_ai. The GAMMA
and MEP-BR baselines are our re-implementations based on their papers. See
`THIRD_PARTY_NOTICES.md` for licenses. This repository is released under
the MIT license.
