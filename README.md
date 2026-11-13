# SAGER

Community reimplementation of SAGER for studying per-user reasoning skills in recommendation agents.

## Paper

**Personalizing How Recommendation Agents Reason: Self-Evolving Per-User Skills for Recommendation Agents**

EMNLP 2026

The [arXiv preprint](https://arxiv.org/abs/2604.14972) is available under the earlier title, *SAGER: Self-Evolving User Policy Skills for Recommendation Agent*.

Conference paper link: pending.

## Abstract

Recommendation agents often keep user-specific memories while applying the same reasoning rules to everyone. SAGER represents each user's decision policy as an evolving set of natural-language skills. Feedback from interactions is used to revise those skills, so personalization affects how candidates are compared as well as which preferences are remembered. A compact skill representation is then supplied to the agent during recommendation.

## Method

- Maintain a per-user policy skill alongside the interaction history.
- Compare chosen and unchosen items to diagnose reasoning errors and update the skill while retaining useful prior rules.
- Inject the condensed skill into listwise reasoning over recommendation candidates.

## Installation

Requires Python 3.9 or newer. Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

## Data

Use the [InstructRec/iAgent](https://github.com/agiresearch/iAgent) datasets. Each processed dataset contains three TSV files:

| File | Required columns |
|---|---|
| `.inter` | `user_id`, `item_id`, `timestamp` |
| `.meta` | `item_id`, `title`; `description` is recommended |
| `.instruction` | `user_id`, `instruction`; `persona` is optional |

For Yelp, use the prefix `instructrec-yelp` for all three filenames. Configurations for Books, Goodreads, MovieTV, and Yelp are provided in `configs/`.

To convert a trusted raw pickle and its catalogue mapping CSV:

```bash
sager preprocess \
  --input /path/to/yelp.pkl \
  --mapping /path/to/item_mapping.csv \
  --domain yelp \
  --output-dir data/processed/instructrec-yelp
```

The mapping needs `item_id` (or `index`) and `title`. The output directory must be new or empty.

## Configuration

Edit the selected YAML file to adjust settings. The default warm-up configuration is:

```yaml
warmup:
  enabled: true
  rounds: 2
```

Warm-up may require multiple rounds depending on the dataset; adjust `warmup.rounds` accordingly.

Defaults use `gpt-4o-mini`, 10 candidates, and 8 workers. Pruning rules are selected by `pruner.domain` (default: `books`). Personal skills are frozen during testing; `train.eval_feedback: gt` permits memory updates after ranking, while `none` disables them.

## Run

```bash
export OPENAI_API_KEY="your-api-key"

sager preflight \
  --config configs/yelp.yaml \
  --data-dir /path/to/instructrec-yelp

sager run \
  --config configs/yelp.yaml \
  --data-dir /path/to/instructrec-yelp \
  --users 150
```

Omit `--users` for full evaluation. Use `--user-list /path/to/eval_users.json` to supply an ordered JSON list of processed user IDs. An alternative API endpoint can be set through `OPENAI_BASE_URL`.

## Outputs

Each run creates a fresh directory under `runs/`, containing `metrics.json`, `eval_traces.json`, `summary.csv`, `run.log`, and generated personal skills in `user_skills/`. Launch concurrent experiments in separate processes.

## Offline Checks

```bash
sager smoke
python -m unittest discover -s tests -v
```

These checks use synthetic data and local responses without API calls.

## Citation

The citation below is for the arXiv version.

```bibtex
@article{tao2026sager,
  title={SAGER: Self-Evolving User Policy Skills for Recommendation Agent},
  author={Tao, Zhen and Lai, Riwei and Yu, Chenyun and Chen, Weixin and Chen, Li and Kong, Beibei and Cheng, Lei and Zhuo, Chengxiang and Li, Zang and Sun, Qingqiang},
  journal={arXiv preprint arXiv:2604.14972},
  year={2026},
  url={https://arxiv.org/abs/2604.14972}
}
```
