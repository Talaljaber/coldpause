# coldpause

**Will the agent be back soon?** Predicting the pauses of AI coding agents for users with no history.

![Score by the number of pauses the user already had](figures/cold_start.png)

While an AI coding agent waits for a tool or for its user, the GPU memory that holds its conversation (the KV cache) is idle. If the server knew whether the pause will be short or long, it could keep or drop this memory wisely. But a new server has no past pauses to learn from.

> Can a pre-trained GRU predict whether an AI agent's pause will be short or long on a new server with no history, and is it worth using over simpler models?

[Read the report (PDF)](report/coldpause_report.pdf) · [Slides](slides/coldpause_slides.html) (download, then open in a browser) · [Dataset](data/README.md)

## Results

A pause is "long" if it lasts more than 5 seconds. PR-AUC is the mean per user, over 29 users that the models never saw.

| Model | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Table of the user's own pauses, starts empty | 0.515 | 0.803 | 0.607 | 0.625 | 0.616 |
| Boosted trees, own data only | 0.695 | 0.842 | 0.689 | 0.688 | 0.689 |
| Table of tools, from other users | 0.701 | 0.829 | 0.698 | 0.576 | 0.631 |
| Boosted trees, pre-trained | 0.830 | 0.856 | 0.718 | 0.710 | 0.714 |
| **GRU, pre-trained** | 0.836 | 0.870 | 0.742 | 0.746 | 0.744 |
| Average of GRU and trees, richer inputs | 0.846 | 0.874 | 0.745 | 0.765 | 0.755 |

- **Training on other people matters most:** +0.1237 [+0.0851, +0.1604] PR-AUC over the same trees trained only on the user's own past.
- **The GRU is only slightly better than boosted trees** with the same inputs: +0.0059 [+0.0004, +0.0115]. After tool calls no difference was detected.
- The brackets are 95% intervals over users.

### An agent whose tools were never seen

Two known techniques are joined so that the model copes with new tools: tool names are hidden in part of the training, and every user gets a small personal last layer that keeps learning. The models were trained on Claude Code sessions and tested once on Codex sessions.

| Model | PR-AUC | F1 |
|---|---|---|
| GRU, unchanged | 0.682 | 0.513 |
| GRU + counts for each new tool | 0.827 | 0.669 |
| Boosted trees, full method | 0.861 | 0.781 |
| **GRU, full method** | 0.867 | 0.793 |

![Scores on Codex](figures/codex.png)

Everything is a simulation on recorded sessions. No server was run, and no speed-up was measured.

## The network

![The GRU network](figures/network.png)

An LSTM, a TCN and a Transformer were also tried. Every model and why it was kept or dropped is in [results/MODEL_LOG.md](results/MODEL_LOG.md).

## Run it

Tested on Windows with Python 3.13. No GPU is needed.

```
git clone https://github.com/Talaljaber/coldpause.git
cd coldpause
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\check_env.py
```

Download the dataset into `data/` (see [data/README.md](data/README.md)), then run the scripts from the project folder, for example `.venv\Scripts\python.exe src\build_dataset.py`:

| Order | Script | What it does |
|---|---|---|
| 1 | `build_dataset.py`, `check_dataset.py` | Makes one row per pause and checks it |
| 2 | `check_features.py`, `check_neural.py` | Tests that no model can see the future |
| 3 | `validate.py`, `tune.py`, `experiment.py` | Compare and tune the models on validation users |
| 4 | `final.py rehearse`, `final.py scores validation` | The final comparison, on validation users |
| 5 | `adapt.py check`, `adapt.py rehearse`, `adapt.py scores` | Hidden tool names and the personal last layer |
| 6 | `build_codex.py`, `codex.py dry` | Data of the second agent, Codex, and a trial of its test |
| 7 | `figures.py adapt`, `figures.py codex` | Two of the figures, from the saved results |

The two tests on unseen users (`final.py test` and `codex.py test`) were made to run only once. Their results are in `results/final/` and `results/codex/`.

## Folders

| Folder | Content |
|---|---|
| `src/` | The code. Start with `features.py` (inputs), `neural.py` (networks), `simple_models.py` (tables and trees), `adapt.py` (unseen tools) |
| `results/` | Saved scores and settings |
| `figures/` | The figures of the report |
| `report/`, `slides/` | The report and the animated slides |
| `data/` | Link to the dataset |

## Credits

Data: TraceLab v0.0.1, Zhu et al., [arXiv 2606.30560](https://arxiv.org/abs/2606.30560), licence CC BY 4.0.

Talal Jaber. Deep Learning final project, German Jordanian University, December 2026.
