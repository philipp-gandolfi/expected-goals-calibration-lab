# Expected Goals Calibration Lab

[![tests](https://github.com/philipp-gandolfi/expected-goals-calibration-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/philipp-gandolfi/expected-goals-calibration-lab/actions/workflows/tests.yml)

**A simple expected-goals model from shot distance and angle, trained on earlier matches and checked for calibration on later ones, with Brier scores against a constant baseline.**

Status: `alpha` · Python 3.11 to 3.13 · Public Wyscout data, CC BY 4.0 · [Notebook with saved outputs](notebooks/xg_calibration.ipynb)

## Try it in two minutes

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/philipp-gandolfi/expected-goals-calibration-lab?quickstart=1)

**No install:** open a codespace, wait until the terminal is ready (about two minutes), then run `xglab evaluate`. A codespace runs on the free monthly hours of your own GitHub account.

With [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/philipp-gandolfi/expected-goals-calibration-lab
cd expected-goals-calibration-lab
uv run xglab evaluate
```

With pip and Python 3.11 or later:

```sh
git clone https://github.com/philipp-gandolfi/expected-goals-calibration-lab
cd expected-goals-calibration-lab
python3 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
xglab evaluate
```

The quickstart uses the shot table in [`data/`](data/), 351 KB, and checks it against its pinned SHA-256 before it fits anything. The [notebook](notebooks/xg_calibration.ipynb) walks through the same steps and opens on GitHub with all outputs.

## What you will see

```
Split at 2018-01-01 00:00 UTC: 20,549 league shots before it train the model, 19,912 after it test it
Model: logit(xG) = -1.5186 -0.0882 x distance [m] +1.4528 x angle [rad]

                               shots   goals  sum of xG      z  Brier model  Brier baseline   skill
Training, before the cutoff   20,549   2,094    2,094.0   0.00      0.08082         0.09152   0.117
Test, from the cutoff on      19,912   2,177    2,083.8   2.29      0.08636         0.09743   0.114
World Cup 2018                 1,419     128      135.6  -0.73      0.07224         0.08220   0.121
```

<img src="docs/calibration.png" alt="Calibration plot: observed goal rate against predicted xG by decile, for the later league matches and the 2018 World Cup, with 95% intervals and the diagonal of perfect calibration." width="640">

The numbers behind the plot are in [`results/`](results/).

## The question

An expected-goals model gives every shot a probability of scoring. It learns from past shots, so it is backward-looking by construction: it assumes that later shots convert like earlier ones. My essay on expected goals argues that xG can be computed correctly and still lead to wrong conclusions for exactly that reason. This lab tests the claim in its smallest form: one simple model, one time split, and a calibration check on matches the model has never seen.

## What it shows

- **The ranking holds.** On the later league matches the Brier skill is 0.114, close to 0.117 on the training matches. Distance and angle sort shots about as well after the cutoff as before it.
- **The level shifts.** The model expects 2,083.8 goals from the later league shots; 2,177 were scored, 4.5% more and 2.3 standard deviations above the model's own expectation. The later matches converted 10.9% of their shots, the earlier ones 10.2%. In three middle deciles, predicted 8% to 13%, the observed rate lies above the prediction and outside its 95% interval; in the second decile it lies below.
- **A different competition.** At the 2018 World Cup the model expects 135.6 goals and 128 were scored, 5.6% fewer but only 0.7 standard deviations: within chance for 1,419 shots.

The computation is correct and the model ranks chances well, yet its total for a later period is off in a direction it cannot see.

## Data and split

- **Source.** The public Wyscout match event dataset: Pappalardo, L., Massucco, E., [*Soccer match event dataset*](https://doi.org/10.6084/m9.figshare.c.4415000), figshare (2019), described in Pappalardo, L., Cintia, P., Rossi, A. et al., [A public data set of spatio-temporal match events in soccer competitions](https://doi.org/10.1038/s41597-019-0247-7), *Scientific Data* 6, 236 (2019). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated in the paper.
- **Derived table.** [`data/shots.csv.gz`](data/) holds the 43,078 shot events of all seven competitions with their location, a header flag and the outcome. [`data/README.md`](data/README.md) lists every change made to the original data. `xglab fetch` downloads the two original files from figshare and checks their SHA-256; `xglab check-table` rebuilds the table and compares it with the pin. GitHub Actions runs both on every push.
- **Split.** League matches that kicked off before 1 January 2018, 00:00 UTC, train the model (20,549 shots); league matches from then on test it (19,912 shots). No match is on both sides. The 2018 World Cup is a second, later test in a different competition.
- **No scraped data.** Everything comes from the published dataset.

## Model and metrics

- **Features.** The shot location in meters on a 105 x 68 m pitch, the distance to the center of the goal and the angle the 7.32 m goal mouth subtends at the shot.
- **Model.** A logistic regression without regularization on the two features, fitted on the training shots only.
- **Brier score.** The mean squared difference between predicted probability and outcome. The baseline predicts the training goal rate, 0.1019, for every shot; skill is 1 - Brier model / Brier baseline.
- **Calibration.** Ten bins by predicted xG, with edges from the deciles on the training shots, and the observed goal rate per bin with its 95% Wilson interval. z compares the goals with the sum of xG in standard deviations of the model's own expectation.

## Limits

- Two features only: no body part, assist type, defender or goalkeeper position, game state or player.
- Wyscout coordinates are approximate, and the conversion assumes a 105 x 68 m pitch for every stadium.
- One season and one cutoff; another cutoff or season can give another gap.
- Penalties and direct free kicks are separate event types in the dataset and are not modeled.

## Run the tests

```sh
uv run python -m unittest -v
```

13 tests: the table matches its pin and its documented shape, a tiny archive is derived as documented, a source file with another checksum is refused, the split keeps earlier and later matches apart, distance and angle follow the pitch geometry, the metrics reproduce [`results/metrics.json`](results/metrics.json), and the notebook keeps its outputs. GitHub Actions runs them on Python 3.11, 3.12 and 3.13, executes the notebook from top to bottom, and rebuilds the table from the original files.

## Status: alpha

The analysis is complete for the question above and reproducible from the original data. It is a calibration study of a deliberately simple model, not a production xG model.

## How this was built

Philipp Gandolfi set the question from his essay on expected goals, chose the time split, the baseline and the checks, and accepted the result against its tests. The code and the notebook were implemented with Claude.

## License

Code: Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Data: the shot table is derived from the Wyscout public dataset by Pappalardo and Massucco and stays under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribution and changes are in [`data/README.md`](data/README.md). This project is not affiliated with or endorsed by Wyscout or by the authors of the dataset.

## Contact

Philipp Gandolfi · [philipp.gandolfi@gmail.com](mailto:philipp.gandolfi@gmail.com) · [LinkedIn](https://www.linkedin.com/in/grinderxxi)
