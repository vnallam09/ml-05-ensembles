# ml-05-ensembles

[![Workflow Guide](https://img.shields.io/badge/Pro--Guide-pro--analytics--02-green)](https://denisecase.github.io/pro-analytics-02/workflow-b-apply-example-project/)
[![Python 3.14](https://img.shields.io/badge/python-3.14%2B-blue?logo=python)](./pyproject.toml)
[![MIT](https://img.shields.io/badge/license-see%20LICENSE-yellow.svg)](./LICENSE)

> Professional Python project: combining models with ensemble methods.

## Project Description

This project focuses on learning to combine models to get better predictions.

We learn to:

- understand why ensembles outperform single models
- train random forests and gradient boosting models
- read feature importance scores
- tune key hyperparameters

## Example Notebook + Your Notebook

Keep the example notebook as it is.
Either copy it or use it to build a new notebook that ends in _yourname.
See [docs/your-files.md] for more.

Links:

- [ml_05_ensembles.ipynb](notebooks/ml_05_ensembles.ipynb)

## Working Files

You'll work with these areas:

- **data/raw** - raw data for exploration (only if you add a dataset)
- **docs/** - project narrative and documentation
- **notebooks/src/mlstudio/** - the app is an example; run only (no need to modify)
- **notebooks/** - interactive analysis
- **pyproject.toml** - update authorship & links
- **zensical.toml** - update authorship & links

## My Files (Phase 4)

I copied the example module and made one small technical change to my copy.
The example files are unchanged and still run.

| Example (unchanged)                  | My copy                              |
| ------------------------------------- | ------------------------------------- |
| `notebooks/src/mlstudio/app_case.py` | `notebooks/src/mlstudio/app_teja.py` |
| `tests/test_app_case.py`             | `tests/test_app_teja.py`             |

Run mine with:

```shell
uv run python -m mlstudio.app_teja
```

**What I changed:** the example only charts the raw data and the model
coefficients, so there was no way to see how close the model's predictions
land to the actual held-out scores. I added a third chart to `make_plots()`
that plots predicted score vs actual score for the test rows, with a diagonal
reference line.

**Why:** points on the diagonal are perfect predictions; points off the line
show over- or under-prediction at a glance. It turns the abstract MAE/R-squared
numbers into a picture I can read in one look.

**Result:** on the 3 held-out test rows the model reports
`MAE 0.48` and `R-squared 1.00`, and the new chart shows all 3 points sitting
almost exactly on the diagonal line, confirming visually what the near-perfect
R-squared already said: on this small, clean, almost perfectly linear 10-row
dataset, the model's predictions barely miss the actual scores.

![Predicted vs actual score, all points near the diagonal](./docs/images/pred_vs_actual_teja.png)

## My Custom Project (Phase 5)

I built a custom ensembles project that predicts a restaurant **tip amount**
from the bill and party details, comparing a single decision tree against two
ensembles, the same comparison pattern taught in the example notebook.

- **Data:** `data/raw/tips_teja.csv` - 244 restaurant bills (Seaborn's
  built-in `tips` dataset, saved from `seaborn.load_dataset("tips")`)
- **Target:** `tip` (dollar amount, continuous)
- **Features:** total_bill, party size, sex, smoker, day, time (one-hot encoded)
- **Models compared:** `DecisionTreeRegressor` (baseline) vs
  `RandomForestRegressor` vs `GradientBoostingRegressor`

Run it:

```shell
uv run python -m mlstudio.app_tips_teja
```

**Result:** on this dataset the single decision tree actually **won** -
neither ensemble beat it. Adding trees added noise here, not signal.

| Model                     | MAE       | RMSE      | R-squared |
| -------------------------- | --------- | --------- | --------- |
| **Single Decision Tree**   | **0.697** | **0.883** | **0.376** |
| Random Forest               | 0.750     | 0.947     | 0.283     |
| Gradient Boosting            | 0.711     | 0.889     | 0.368     |

Tuning the random forest's `n_estimators` (10 vs 500 trees) moved test
R-squared from 0.213 to 0.295 - more trees helped the forest, but even the
500-tree forest still fell short of the 3-rule decision tree.

![Single model vs ensembles, single tree wins on test R-squared](./docs/images/tips_model_comparison_teja.png)

![Random forest feature importances, total_bill dominates](./docs/images/tips_importance_teja.png)

Full write-up: [docs/index.md](docs/index.md#phase-5-custom-project).

## Instructions (pro-analytics-02)

Follow the
[step-by-step workflow guide](https://denisecase.github.io/pro-analytics-02/workflow-b-apply-example-project/)
to complete:

1. Phase 1. **Start & Run**
2. Phase 2. **Change Authorship**
3. Phase 3. **Read & Understand**
4. Phase 4. **Modify**
5. Phase 5. **Apply**

## Challenges

Challenges are expected.
Sometimes instructions may not quite match your operating system.
When issues occur, share screenshots, error messages, and details about what you tried.
Working through issues is part of implementing professional projects.

## Success

After completing Phase 1. **Start & Run**, you'll have your own GitHub project,
with the example notebook executed and committed,
and running the example module will print out:

```shell
========================
Executed successfully!
========================
```

A new file `project.log` will appear in the root project folder.

## Command Reference

<details>
<summary>Show command reference</summary>

### In a machine terminal (open in your `Repos` folder)

After you get a copy of this repo in your own GitHub account,
open a machine terminal in your `Repos` folder:

```shell
# Replace username with YOUR GitHub username.
git clone https://github.com/vnallam09/ml-05-ensembles

cd ml-05-ensembles
code .
```

### In a VS Code terminal

These are listed for convenience.
For best results, follow the detailed instructions in
[pro-analytics-02 guide](https://denisecase.github.io/pro-analytics-02/).

```shell
uv self update
uv python pin 3.14
uv lock --upgrade
uv sync --extra dev --extra docs --upgrade

uvx pre-commit install
uvx pre-commit autoupdate

git add -A
uvx pre-commit run --all-files
# repeat if changes were made
uvx pre-commit run --all-files

# run the example module to verify the environment (.venv/)
uv run python -m mlstudio.app_case

# run common chores
uv run ruff format .
uv run ruff check . --fix
uv run python -m pyright
uv run python -m pytest
uv run python -m zensical build

# save progress
git add -A
git commit -m "update"
git push -u origin main
```

</details>

## Notes

- Use the **UP ARROW** and **DOWN ARROW** in the terminal to scroll through past commands.
- Use `CTRL+f` to find (and replace) text within a file.
- You do not need to add to or modify `tests/`. They are provided for example only.
- Many files are silent helpers. Explore as you like, but nothing is required.
- You do NOT need to understand everything; understanding builds naturally over time.

## Troubleshooting >>>

If you see something like this in your terminal: `>>>` or `...`
You accidentally started Python interactive mode.
It happens.
Press `Ctrl+c` (both keys together) or `Ctrl+Z` then `Enter` on Windows.

## Example Output (Can Remove this Section after You Verify)

```shell
| INFO | ML | Summarize workflow........
| INFO | ML | ========================
| INFO | ML | SUMMARY
| INFO | ML | ========================
| INFO | ML | Dataset: hours_scores_case
| INFO | ML | Original rows: 10
| INFO | ML | Clean rows: 10
| INFO | ML | Features: ['hours_studied', 'practice_quizzes', 'attendance_pct', 'sleep_hours', 'prior_score']
| INFO | ML | Target: score
| INFO | ML | ----- in a script, call plt.show() once at the end to display all charts -----
| INFO | ML | ----- in a script, CLOSE the chart windows with the close button to CONTINUE -----
| INFO | ML | Workflow complete
| INFO | ML | IMPORTANT: This script creates chart windows.
| INFO | ML | Close chart windows and terminate this process with CTRL+c as needed.
| INFO | ML | ========================
| INFO | ML | Executed successfully!
| INFO | ML | ========================
```

## Findings and Visuals

Take screenshots of your charts and provide them here with a discussion.
In Markdown, display a figure by using:
an exclamation mark immediately followed by square brackets containing a useful caption
immediately followed by parentheses containing the relative path to your figure.
Note: When you start typing the path with a dot (.) for "here, in this directory",
the IDE may help complete the path.

In your custom project, follow this example, but

- your figures and narrative should reflect your work,
- this `README.md` should include your commands, process, and visuals, and
- `docs/index.md` should include your narrative.

Remove unnecessary instructional comments in your custom files.

Update figures to present interesting results from your custom project:

![Provide a Useful Caption](./docs/images/Figure_1.png)

![Provide a Useful Caption](./docs/images/Figure_2.png)

## Project Documentation

Additional project instructions, terms, and notes:

[docs/index.md](docs/index.md)

## Citation

[CITATION.cff](./CITATION.cff)

## License

[MIT](./LICENSE)
