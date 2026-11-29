# SAGER

Unofficial community implementation of [**Personalizing How Recommendation Agents Reason: Self-Evolving Per-User Skills for Recommendation Agents**](https://aclanthology.org/2026.findings-emnlp.872/) (Findings of EMNLP 2026).

🌐 **[Explore the SAGER project page](https://jove-zhen.github.io/SAGER/)** — See the paper figures, four-stage method, interactive ranking example, and published results.

📄 **arXiv preprint:** [SAGER: Self-Evolving User Policy Skills for Recommendation Agent](https://arxiv.org/abs/2604.14972)

## Overview

💡 **Core idea.** Give each user a personal policy skill that guides how a recommendation agent compares candidates. The agent revises the skill from feedback and uses a compact version when ranking.

## Method

- 🧠 **Maintain a personal skill** alongside interaction history and memory.
- 🔄 **Refine the skill during warm-up** using feedback and comparisons between target and alternative items.
- 📋 **Rank candidates together** using the compact skill to guide listwise reasoning.

## Installation

📦 **Requires Python 3.9 or newer.** From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

## Data

🗂️ **Dataset format.** Use the [InstructRec/iAgent](https://github.com/agiresearch/iAgent) datasets in processed TSV format:

| File | Required columns |
|---|---|
| `.inter` | `user_id`, `item_id`, `timestamp` |
| `.meta` | `item_id`, `title`; `description` is recommended |
| `.instruction` | `user_id`, `instruction`; `persona` is optional |

All three filenames must share the dataset prefix, such as `instructrec-yelp`.

To convert a trusted raw pickle and its catalogue mapping CSV:

```bash
sager preprocess \
  --input /path/to/yelp.pkl \
  --mapping /path/to/item_mapping.csv \
  --domain yelp \
  --output-dir data/processed/instructrec-yelp
```

The mapping requires `item_id` (or `index`) and `title`. The output directory must be new or empty.

## Run

▶️ **Yelp quick start.** Check the input files first, then run the evaluation on 150 users.

```bash
export OPENAI_API_KEY="your-api-key"

sager preflight \
  --config configs/yelp.yaml \
  --data-dir data/processed/instructrec-yelp

sager run \
  --config configs/yelp.yaml \
  --data-dir data/processed/instructrec-yelp \
  --users 150
```

`preflight` checks inputs without API calls. Omit `--users` for full evaluation, or use `--user-list /path/to/eval_users.json` for an ordered list of processed user IDs. Set `OPENAI_BASE_URL` to use an alternative API endpoint.

## Settings

⚙️ **Defaults.** Configurations for Books, Goodreads, MovieTV, and Yelp are in `configs/`. Defaults use `gpt-4o-mini`, 10 candidates, 8 workers, and 2 warm-up rounds. Warm-up may require multiple rounds depending on the dataset; adjust `warmup.rounds` accordingly.

Neighbor pruning is controlled by `pruner.domain`, set to `books` in the supplied configurations. Personal skills stay fixed during testing. The default `train.eval_feedback: gt` allows post-ranking memory updates; set it to `none` to disable them.

## Outputs

📁 **Run artifacts.** Each evaluation creates a fresh directory under `runs/` with metrics, evaluation traces, token usage, logs, and generated personal skills in `user_skills/`.
