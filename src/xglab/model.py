"""Features, the temporal split, the model and its evaluation.

Shot location is converted to meters on a 105 x 68 m pitch. Distance is measured to the center of
the goal; the angle is the angle the 7.32 m goal mouth subtends at the shot location. The model is
a logistic regression on these two features, trained on league matches that kicked off before the
cutoff and evaluated on the league matches after it, and on the 2018 World Cup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PITCH_LENGTH, PITCH_WIDTH, GOAL_WIDTH = 105.0, 68.0, 7.32  # m
CUTOFF = "2018-01-01 00:00:00"  # UTC; league matches before it train the model, later ones test it
LEAGUES = ("England", "France", "Germany", "Italy", "Spain")
FEATURES = ("distance_m", "angle_rad")
BINS = 10  # calibration bins: deciles of the predicted xG on the training shots


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, compression="gzip", dtype={"competition": str, "kickoff_utc": str, "period": str}
    )


def add_features(shots: pd.DataFrame) -> pd.DataFrame:
    out = shots.copy()
    along = (100 - out["x"]) * PITCH_LENGTH / 100  # m from the goal line
    across = (out["y"] - 50).abs() * PITCH_WIDTH / 100  # m from the center line of the pitch
    out["distance_m"] = np.hypot(along, across)
    out["angle_rad"] = np.arctan2(GOAL_WIDTH * along, along**2 + across**2 - (GOAL_WIDTH / 2) ** 2)
    return out


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame
    world_cup: pd.DataFrame


def split(shots: pd.DataFrame, cutoff: str = CUTOFF) -> Split:
    leagues = shots[shots["competition"].isin(LEAGUES)]
    return Split(
        leagues[leagues["kickoff_utc"] < cutoff],
        leagues[leagues["kickoff_utc"] >= cutoff],
        shots[shots["competition"] == "World_Cup"],
    )


def fit(train: pd.DataFrame) -> LogisticRegression:
    model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)  # no regularization
    model.fit(train[list(FEATURES)].to_numpy(), train["goal"].to_numpy())
    return model


def predict(model: LogisticRegression, shots: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(shots[list(FEATURES)].to_numpy())[:, 1]


def brier(probability: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean((np.asarray(probability, dtype=float) - np.asarray(outcome, dtype=float)) ** 2))


def wilson(goals: int, shots: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for an observed goal rate."""
    if shots == 0:
        return (math.nan, math.nan)
    rate = goals / shots
    centre = (rate + z * z / (2 * shots)) / (1 + z * z / shots)
    half = z * math.sqrt(rate * (1 - rate) / shots + z * z / (4 * shots * shots)) / (1 + z * z / shots)
    return (centre - half, centre + half)


@dataclass
class Evaluation:
    name: str
    shots: int
    goals: int
    expected_goals: float
    brier_model: float
    brier_baseline: float
    spread: float  # standard deviation of the goal count if the model were right: sqrt(sum p (1 - p))
    calibration: pd.DataFrame = field(repr=False)

    @property
    def skill(self) -> float:
        """Brier skill score against the constant baseline: 1 - model / baseline."""
        return 1 - self.brier_model / self.brier_baseline

    @property
    def z(self) -> float:
        """Goals scored minus expected goals, in standard deviations of the model's own expectation."""
        return (self.goals - self.expected_goals) / self.spread


def bin_edges(train_probability: np.ndarray, bins: int = BINS) -> np.ndarray:
    edges = np.quantile(train_probability, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    return edges


def evaluate(
    name: str, model: LogisticRegression, shots: pd.DataFrame, base_rate: float, edges: np.ndarray
) -> Evaluation:
    probability = predict(model, shots)
    outcome = shots["goal"].to_numpy()
    index = np.clip(np.searchsorted(edges, probability, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for number in range(len(edges) - 1):
        chosen = index == number
        count, scored = int(chosen.sum()), int(outcome[chosen].sum())
        low, high = wilson(scored, count)
        rows.append(
            {
                "bin": number + 1,
                "shots": count,
                "goals": scored,
                "mean_xg": float(probability[chosen].mean()) if count else math.nan,
                "goal_rate": scored / count if count else math.nan,
                "low": low,
                "high": high,
            }
        )
    return Evaluation(
        name,
        len(shots),
        int(outcome.sum()),
        float(probability.sum()),
        brier(probability, outcome),
        brier(np.full(len(outcome), base_rate), outcome),
        float(np.sqrt(np.sum(probability * (1 - probability)))),
        pd.DataFrame(rows),
    )


@dataclass
class Result:
    cutoff: str
    model: LogisticRegression
    base_rate: float
    train: Evaluation
    test: Evaluation
    world_cup: Evaluation


def run(shots: pd.DataFrame, cutoff: str = CUTOFF) -> Result:
    parts = split(add_features(shots), cutoff)
    model = fit(parts.train)
    base_rate = float(parts.train["goal"].mean())
    edges = bin_edges(predict(model, parts.train))
    return Result(
        cutoff,
        model,
        base_rate,
        evaluate("Training: league matches before the cutoff", model, parts.train, base_rate, edges),
        evaluate("Test: league matches from the cutoff on", model, parts.test, base_rate, edges),
        evaluate("World Cup 2018", model, parts.world_cup, base_rate, edges),
    )


def metrics(result: Result) -> dict:
    """The numbers the README and the tests rely on, rounded for a stable comparison."""

    def part(evaluation: Evaluation) -> dict:
        return {
            "shots": evaluation.shots,
            "goals": evaluation.goals,
            "expected_goals": round(evaluation.expected_goals, 1),
            "brier_model": round(evaluation.brier_model, 5),
            "brier_baseline": round(evaluation.brier_baseline, 5),
            "brier_skill": round(evaluation.skill, 4),
            "goals_vs_xg_z": round(evaluation.z, 2) + 0.0,
        }

    coefficients = dict(zip(FEATURES, (round(float(c), 4) for c in result.model.coef_[0]), strict=True))
    return {
        "cutoff_utc": result.cutoff,
        "baseline_goal_rate": round(result.base_rate, 5),
        "intercept": round(float(result.model.intercept_[0]), 4),
        "coefficients": coefficients,
        "train": part(result.train),
        "test": part(result.test),
        "world_cup_2018": part(result.world_cup),
    }
