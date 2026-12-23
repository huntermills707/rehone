# rehone

Repeated hyperparameter search for models that are retrained as their data
changes. Each session can start from what earlier sessions learned:

- `fresh`: a new search
- `warm`: re-evaluate the best earlier configs on today's data, then search on
- `greedy`: retrain only the best earlier configs

An sklearn-style interface over Ray Tune, Optuna and MLflow.

**Status: design only, no code yet.** Start with
[docs/openspec-brief.md](docs/openspec-brief.md); the reasoning is in
[docs/design-notes.md](docs/design-notes.md).
