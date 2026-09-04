"""Offline analysis of immutable expert-policy demonstration runs.

The live recorder deliberately has a small artifact boundary: one completed
top-level summary names and hashes every episode's summary and JSONL event
stream.  This module verifies that boundary before deriving any research
evidence.  It has no browser, Selenium, model, or API dependency.

Counterfactual replay feeds the teacher's recorded pre-action observations to
an FSM.  Its scores are useful imitation diagnostics, but they are not an
environment evaluation: the observations do not change when the replayed FSM
chooses a different action.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import ACTION_KEYS
from .fsm import (
    ControllerSpec,
    ControllerValidationError,
    FSMController,
    MAX_TICKS,
    load_controller,
    validate_controller,
)
from .state_features import STATE_FEATURES


MAX_SUMMARY_BYTES = 4 * 1024 * 1024
MAX_EVENTS_BYTES = 64 * 1024 * 1024
MAX_EVENT_LINE_BYTES = 2 * 1024 * 1024
MAX_EVENT_RECORDS = 100_000
MAX_FEATURES_PER_EVENT = 1_024
SHA256_HEX_LENGTH = 64


class DemoAnalysisError(ValueError):
    """Raised when a demonstration artifact or analysis request is invalid."""


class _DuplicateKeyError(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r}")


def _strict_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {value!r}")
    return number


def _parse_json(raw: bytes, *, label: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_strict_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise DemoAnalysisError(f"{label} is not strict UTF-8 JSON: {exc}") from exc


def _read_regular_file(path: Path, *, label: str, limit: int) -> bytes:
    if path.is_symlink():
        raise DemoAnalysisError(f"{label} must not be a symlink: {path}")
    try:
        if not path.is_file():
            raise DemoAnalysisError(f"{label} is not a regular file: {path}")
        size = path.stat().st_size
    except OSError as exc:
        raise DemoAnalysisError(f"cannot stat {label} {path}: {exc}") from exc
    if size > limit:
        raise DemoAnalysisError(f"{label} exceeds {limit} bytes: {path}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise DemoAnalysisError(f"cannot read {label} {path}: {exc}") from exc


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DemoAnalysisError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _artifact_path(run_root: Path, value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise DemoAnalysisError(f"{label} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise DemoAnalysisError(f"unsafe {label}: {value!r}")
    candidate = run_root / relative
    current = run_root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise DemoAnalysisError(f"{label} traverses a symlink: {value!r}")
    try:
        candidate.resolve().relative_to(run_root.resolve())
    except (OSError, ValueError) as exc:
        raise DemoAnalysisError(f"{label} escapes the run directory: {value!r}") from exc
    return candidate


def _finite_number(value: Any, *, label: str, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoAnalysisError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise DemoAnalysisError(f"{label} must be finite")
    if nonnegative and number < 0:
        raise DemoAnalysisError(f"{label} must be nonnegative")
    return number


def _canonical_keys(value: Any, *, label: str) -> str:
    if isinstance(value, str):
        characters = list(value)
    elif isinstance(value, list):
        characters = value
    else:
        raise DemoAnalysisError(f"{label} must be a key-mask string or string array")
    if any(not isinstance(key, str) or len(key) != 1 or key not in "qwop" for key in characters):
        raise DemoAnalysisError(f"{label} contains a non-QWOP key")
    if len(characters) != len(set(characters)):
        raise DemoAnalysisError(f"{label} contains duplicate keys")
    selected = set(characters)
    return "".join(key for key in "qwop" if key in selected)


@dataclass(frozen=True)
class ExpertEvent:
    """One verified teacher action paired with its pre-action observation."""

    slot: int
    action_index: int
    keys: str
    features: Mapping[str, float]
    score_time: float
    torso_x: float


@dataclass(frozen=True)
class ExpertEpisode:
    number: int
    events_path: Path
    events_sha256: str
    summary_path: Path
    summary_sha256: str
    summary: Mapping[str, Any]
    events: tuple[ExpertEvent, ...]


@dataclass(frozen=True)
class ExpertRun:
    """A fully hash-verified demonstration run."""

    run_dir: Path
    summary_sha256: str
    summary: Mapping[str, Any]
    episodes: tuple[ExpertEpisode, ...]
    splits: Mapping[str, tuple[int, ...]]
    feature_names: frozenset[str]

    def episodes_for(self, split: str) -> tuple[ExpertEpisode, ...]:
        if split == "all":
            return self.episodes
        if split not in self.splits:
            raise DemoAnalysisError(
                f"unknown split {split!r}; expected train, validation, heldout, or all"
            )
        wanted = set(self.splits[split])
        return tuple(episode for episode in self.episodes if episode.number in wanted)


def _episode_splits(numbers: Sequence[int]) -> Mapping[str, tuple[int, ...]]:
    """Return chronological 2/3, 1/6, 1/6 splits.

    Twelve episodes therefore use the protocol's exact 1-8 / 9-10 / 11-12
    assignment.  Smaller synthetic corpora keep all splits disjoint; three or
    more episodes reserve at least one validation and one held-out episode.
    """

    count = len(numbers)
    if count == 0:
        raise DemoAnalysisError("expert run must contain at least one episode")
    if count == 1:
        train_count, validation_count = 1, 0
    elif count == 2:
        train_count, validation_count = 1, 0
    else:
        validation_count = max(1, count // 6)
        heldout_count = max(1, count // 6)
        train_count = count - validation_count - heldout_count
    train = tuple(numbers[:train_count])
    validation = tuple(numbers[train_count : train_count + validation_count])
    heldout = tuple(numbers[train_count + validation_count :])
    return MappingProxyType(
        {"train": train, "validation": validation, "heldout": heldout}
    )


def _load_events(
    path: Path,
    *,
    expected_sha256: str,
    episode_number: int,
) -> tuple[tuple[ExpertEvent, ...], frozenset[str]]:
    raw = _read_regular_file(path, label=f"episode {episode_number} events", limit=MAX_EVENTS_BYTES)
    if _sha256(raw) != expected_sha256:
        raise DemoAnalysisError(f"episode {episode_number} events SHA-256 mismatch")
    if not raw:
        raise DemoAnalysisError(f"episode {episode_number} events file is empty")
    if not raw.endswith(b"\n"):
        raise DemoAnalysisError(f"episode {episode_number} events JSONL is truncated")

    events: list[ExpertEvent] = []
    expected_feature_names: frozenset[str] | None = None
    previous_score_time: float | None = None
    for line_number, raw_line in enumerate(raw.splitlines(keepends=True), start=1):
        if len(raw_line) > MAX_EVENT_LINE_BYTES:
            raise DemoAnalysisError(
                f"episode {episode_number} event line {line_number} exceeds "
                f"{MAX_EVENT_LINE_BYTES} bytes"
            )
        if raw_line == b"\n":
            raise DemoAnalysisError(
                f"episode {episode_number} event line {line_number} is blank"
            )
        if len(events) >= MAX_EVENT_RECORDS:
            raise DemoAnalysisError(
                f"episode {episode_number} exceeds {MAX_EVENT_RECORDS} event records"
            )
        event = _parse_json(
            raw_line,
            label=f"episode {episode_number} event line {line_number}",
        )
        if not isinstance(event, dict):
            raise DemoAnalysisError(
                f"episode {episode_number} event line {line_number} must be an object"
            )
        slot = len(events)
        if "slot" in event and event["slot"] != slot:
            raise DemoAnalysisError(
                f"episode {episode_number} event slots are not contiguous at line {line_number}"
            )
        if "observation_phase" in event and event["observation_phase"] != "pre_action":
            raise DemoAnalysisError(
                f"episode {episode_number} event {slot} is not pre_action"
            )
        action_index = event.get("action_index")
        if type(action_index) is not int or not 0 <= action_index < len(ACTION_KEYS):
            raise DemoAnalysisError(
                f"episode {episode_number} event {slot} has invalid action_index"
            )
        keys = _canonical_keys(
            event.get("keys"), label=f"episode {episode_number} event {slot} keys"
        )
        if keys != ACTION_KEYS[action_index]:
            raise DemoAnalysisError(
                f"episode {episode_number} event {slot} key mask does not match action_index"
            )
        raw_features = event.get("features")
        if not isinstance(raw_features, dict) or not raw_features:
            raise DemoAnalysisError(
                f"episode {episode_number} event {slot} features must be a non-empty object"
            )
        if len(raw_features) > MAX_FEATURES_PER_EVENT:
            raise DemoAnalysisError(
                f"episode {episode_number} event {slot} exceeds "
                f"{MAX_FEATURES_PER_EVENT} features"
            )
        features: dict[str, float] = {}
        for name, value in raw_features.items():
            if not isinstance(name, str) or not name:
                raise DemoAnalysisError(
                    f"episode {episode_number} event {slot} has an invalid feature name"
                )
            features[name] = _finite_number(
                value,
                label=f"episode {episode_number} event {slot} feature {name!r}",
            )
        feature_names = frozenset(features)
        if expected_feature_names is None:
            expected_feature_names = feature_names
        elif feature_names != expected_feature_names:
            raise DemoAnalysisError(
                f"episode {episode_number} event {slot} feature set changed"
            )
        score_time = _finite_number(
            event.get("score_time"),
            label=f"episode {episode_number} event {slot} score_time",
            nonnegative=True,
        )
        if previous_score_time is not None and score_time < previous_score_time:
            raise DemoAnalysisError(
                f"episode {episode_number} score_time decreased at event {slot}"
            )
        previous_score_time = score_time
        torso_x = _finite_number(
            event.get("torso_x"),
            label=f"episode {episode_number} event {slot} torso_x",
        )
        events.append(
            ExpertEvent(
                slot=slot,
                action_index=action_index,
                keys=keys,
                features=MappingProxyType(dict(sorted(features.items()))),
                score_time=score_time,
                torso_x=torso_x,
            )
        )
    assert expected_feature_names is not None
    return tuple(events), expected_feature_names


def load_expert_run(run_dir: str | Path) -> ExpertRun:
    """Load and hash-verify one completed expert demonstration run."""

    requested = Path(run_dir)
    if requested.is_symlink() or not requested.is_dir():
        raise DemoAnalysisError(f"expert run must be a real directory: {requested}")
    root = requested.resolve()
    top_path = root / "expert_run_summary.json"
    top_raw = _read_regular_file(
        top_path, label="expert run summary", limit=MAX_SUMMARY_BYTES
    )
    top = _parse_json(top_raw, label="expert run summary")
    if not isinstance(top, dict):
        raise DemoAnalysisError("expert run summary must be an object")
    if top.get("status") != "complete":
        raise DemoAnalysisError(
            f"expert run is not complete (status={top.get('status')!r})"
        )
    raw_entries = top.get("episodes")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise DemoAnalysisError("expert run summary episodes must be a non-empty array")
    if "requested_episodes" in top and top["requested_episodes"] != len(raw_entries):
        raise DemoAnalysisError("expert run requested_episodes does not match episodes")
    if "completed_episodes" in top and top["completed_episodes"] != len(raw_entries):
        raise DemoAnalysisError("expert run completed_episodes does not match episodes")

    episodes: list[ExpertEpisode] = []
    all_feature_names: frozenset[str] | None = None
    used_paths: set[Path] = set()
    for offset, entry in enumerate(raw_entries, start=1):
        if not isinstance(entry, dict):
            raise DemoAnalysisError(f"expert episode entry {offset} must be an object")
        episode_number = entry.get("episode", offset)
        if episode_number != offset:
            raise DemoAnalysisError(
                "expert episode numbers must be contiguous and one-based"
            )
        events_sha = _require_sha256(
            entry.get("events_sha256"), label=f"episode {offset} events_sha256"
        )
        summary_sha = _require_sha256(
            entry.get("summary_sha256"), label=f"episode {offset} summary_sha256"
        )
        events_path = _artifact_path(
            root, entry.get("events_path"), label=f"episode {offset} events_path"
        )
        summary_path = _artifact_path(
            root, entry.get("summary_path"), label=f"episode {offset} summary_path"
        )
        for path in (events_path, summary_path):
            resolved = path.resolve()
            if resolved in used_paths:
                raise DemoAnalysisError(f"expert artifact path is reused: {path}")
            used_paths.add(resolved)

        summary_raw = _read_regular_file(
            summary_path,
            label=f"episode {offset} summary",
            limit=MAX_SUMMARY_BYTES,
        )
        if _sha256(summary_raw) != summary_sha:
            raise DemoAnalysisError(f"episode {offset} summary SHA-256 mismatch")
        episode_summary = _parse_json(
            summary_raw, label=f"episode {offset} summary"
        )
        if not isinstance(episode_summary, dict):
            raise DemoAnalysisError(f"episode {offset} summary must be an object")
        if "episode" in episode_summary and episode_summary["episode"] != offset:
            raise DemoAnalysisError(f"episode {offset} summary number mismatch")

        events, feature_names = _load_events(
            events_path,
            expected_sha256=events_sha,
            episode_number=offset,
        )
        if all_feature_names is None:
            all_feature_names = feature_names
        elif feature_names != all_feature_names:
            raise DemoAnalysisError(
                f"episode {offset} feature set differs from earlier episodes"
            )
        episodes.append(
            ExpertEpisode(
                number=offset,
                events_path=events_path,
                events_sha256=events_sha,
                summary_path=summary_path,
                summary_sha256=summary_sha,
                summary=MappingProxyType(episode_summary),
                events=events,
            )
        )

    assert all_feature_names is not None
    numbers = tuple(episode.number for episode in episodes)
    return ExpertRun(
        run_dir=root,
        summary_sha256=_sha256(top_raw),
        summary=MappingProxyType(top),
        episodes=tuple(episodes),
        splits=_episode_splits(numbers),
        feature_names=all_feature_names,
    )


def _rle(actions: Sequence[int]) -> list[tuple[int, int, int]]:
    """Return ``(action, start_slot, length)`` segments."""

    if not actions:
        return []
    result: list[tuple[int, int, int]] = []
    start = 0
    current = actions[0]
    for index, action in enumerate(actions[1:], start=1):
        if action != current:
            result.append((current, start, index - start))
            current = action
            start = index
    result.append((current, start, len(actions) - start))
    return result


def _quantile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        raise DemoAnalysisError("cannot summarize an empty numeric population")
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    )


def _numeric_digest(values: Collection[int | float]) -> dict[str, float | int]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise DemoAnalysisError("cannot summarize an empty numeric population")
    return {
        "count": len(ordered),
        "min": ordered[0],
        "q10": _quantile(ordered, 0.10),
        "q25": _quantile(ordered, 0.25),
        "median": _quantile(ordered, 0.50),
        "q75": _quantile(ordered, 0.75),
        "q90": _quantile(ordered, 0.90),
        "max": ordered[-1],
        "mean": math.fsum(ordered) / len(ordered),
    }


def _selected_episodes(run: ExpertRun, split: str) -> tuple[ExpertEpisode, ...]:
    episodes = run.episodes_for(split)
    if episodes:
        return episodes
    # A one-episode unit corpus has no disjoint held-out partition.  Keep the
    # fallback explicit in outputs instead of silently returning no metrics.
    if len(run.episodes) == 1 and split in {"validation", "heldout"}:
        return run.episodes
    raise DemoAnalysisError(f"split {split!r} contains no episodes")


def _candidate_thresholds(values: Sequence[float], *, limit: int = 17) -> tuple[float, ...]:
    """Return a bounded deterministic threshold grid from observed values."""

    ordered = sorted(set(values))
    if len(ordered) <= limit:
        return tuple(ordered)
    indices = {
        round((len(ordered) - 1) * offset / (limit - 1))
        for offset in range(limit)
    }
    return tuple(ordered[index] for index in sorted(indices))


def _build_guard_hints(
    episodes: Sequence[ExpertEpisode],
    feature_names: Sequence[str],
    *,
    rules_per_edge: int = 6,
) -> dict[str, Any]:
    """Rank simple one-feature guards for observed teacher action switches.

    For a source action, every tick whose previous teacher action was that
    source is a sample.  A positive sample changes to the requested target;
    staying in the source or changing elsewhere is negative.  These are
    compact authoring hints, not a learned controller or a live-performance
    estimate.
    """

    samples: defaultdict[int, list[tuple[int, Mapping[str, float]]]] = defaultdict(list)
    for episode in episodes:
        for previous, current in zip(episode.events, episode.events[1:]):
            samples[previous.action_index].append(
                (current.action_index, current.features)
            )

    result: dict[str, Any] = {}
    for source, rows in sorted(samples.items()):
        targets = sorted({target for target, _features in rows if target != source})
        for target in targets:
            labels = [observed == target for observed, _features in rows]
            positive_count = sum(labels)
            negative_count = len(labels) - positive_count
            if positive_count == 0 or negative_count == 0:
                continue
            candidates: list[dict[str, Any]] = []
            for feature_name in feature_names:
                values = [features[feature_name] for _observed, features in rows]
                best_for_feature: dict[str, Any] | None = None
                best_key: tuple[Any, ...] | None = None
                for threshold in _candidate_thresholds(values):
                    for operator in ("<", ">="):
                        predictions = [
                            value < threshold if operator == "<" else value >= threshold
                            for value in values
                        ]
                        true_positive = sum(
                            predicted and label
                            for predicted, label in zip(predictions, labels)
                        )
                        false_positive = sum(
                            predicted and not label
                            for predicted, label in zip(predictions, labels)
                        )
                        false_negative = positive_count - true_positive
                        true_negative = negative_count - false_positive
                        precision = _division(
                            true_positive, true_positive + false_positive
                        )
                        recall = _division(true_positive, positive_count)
                        f1 = (
                            2.0 * precision * recall / (precision + recall)
                            if precision + recall
                            else 0.0
                        )
                        specificity = _division(true_negative, negative_count)
                        balanced_accuracy = (recall + specificity) * 0.5
                        key = (
                            -f1,
                            -balanced_accuracy,
                            -precision,
                            -recall,
                            operator,
                            threshold,
                        )
                        if best_key is None or key < best_key:
                            best_key = key
                            best_for_feature = {
                                "feature": feature_name,
                                "op": operator,
                                "value": threshold,
                                "f1": f1,
                                "balanced_accuracy": balanced_accuracy,
                                "precision": precision,
                                "recall": recall,
                                "true_positive": true_positive,
                                "false_positive": false_positive,
                                "false_negative": false_negative,
                                "true_negative": true_negative,
                            }
                if best_for_feature is not None:
                    candidates.append(best_for_feature)
            candidates.sort(
                key=lambda item: (
                    -item["f1"],
                    -item["balanced_accuracy"],
                    -item["precision"],
                    -item["recall"],
                    item["feature"],
                    item["op"],
                    item["value"],
                )
            )
            result[f"{source}->{target}"] = {
                "source_keys": ACTION_KEYS[source],
                "target_keys": ACTION_KEYS[target],
                "positive_switch_samples": positive_count,
                "other_or_stay_samples": negative_count,
                "rules": candidates[:rules_per_edge],
            }
    return result


def build_demonstration_digest(
    run: ExpertRun,
    *,
    split: str = "train",
    feature_names: Collection[str] | None = None,
) -> dict[str, Any]:
    """Summarize action phases, dwell times, transitions, and features."""

    if not isinstance(run, ExpertRun):
        raise TypeError("run must be an ExpertRun returned by load_expert_run")
    episodes = _selected_episodes(run, split)
    selected_features = (
        sorted(run.feature_names)
        if feature_names is None
        else sorted(set(feature_names))
    )
    missing = [name for name in selected_features if name not in run.feature_names]
    if missing:
        raise DemoAnalysisError(f"requested features are absent from the run: {missing!r}")

    tick_counts: Counter[int] = Counter()
    dwell_by_action: defaultdict[int, list[int]] = defaultdict(list)
    transition_counts: Counter[tuple[int, int]] = Counter()
    feature_values: defaultdict[str, list[float]] = defaultdict(list)
    action_feature_values: defaultdict[int, defaultdict[str, list[float]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    episode_segments: list[dict[str, Any]] = []
    total_ticks = 0
    for episode in episodes:
        actions = [event.action_index for event in episode.events]
        segments = _rle(actions)
        total_ticks += len(actions)
        tick_counts.update(actions)
        for action, _start, length in segments:
            dwell_by_action[action].append(length)
        transition_counts.update(
            (left[0], right[0]) for left, right in zip(segments, segments[1:])
        )
        for event in episode.events:
            for name in selected_features:
                feature_values[name].append(event.features[name])
                action_feature_values[event.action_index][name].append(
                    event.features[name]
                )
        episode_segments.append(
            {
                "episode": episode.number,
                "segments": [
                    {
                        "action_index": action,
                        "keys": ACTION_KEYS[action],
                        "start_slot": start,
                        "length_ticks": length,
                    }
                    for action, start, length in segments
                ],
            }
        )

    return {
        "digest_version": 2,
        "source_expert_run_summary_sha256": run.summary_sha256,
        "requested_split": split,
        "episode_ids": [episode.number for episode in episodes],
        "splits": {name: list(ids) for name, ids in run.splits.items()},
        "episode_count": len(episodes),
        "tick_count": total_ticks,
        "action_ticks": {
            str(action): tick_counts[action] for action in sorted(tick_counts)
        },
        "action_fractions": {
            str(action): tick_counts[action] / total_ticks
            for action in sorted(tick_counts)
        },
        "action_keys": {
            str(action): ACTION_KEYS[action] for action in sorted(tick_counts)
        },
        "action_transitions": {
            f"{source}->{target}": count
            for (source, target), count in sorted(transition_counts.items())
        },
        "dwell_ticks": {
            str(action): _numeric_digest(lengths)
            for action, lengths in sorted(dwell_by_action.items())
        },
        "feature_quantiles": {
            name: _numeric_digest(feature_values[name]) for name in selected_features
        },
        "action_feature_quantiles": {
            str(action): {
                "keys": ACTION_KEYS[action],
                "features": {
                    name: _numeric_digest(action_feature_values[action][name])
                    for name in selected_features
                },
            }
            for action in sorted(action_feature_values)
        },
        "guard_hints": _build_guard_hints(
            episodes,
            selected_features,
        ),
        "guard_hint_scope": (
            "Training-split one-feature switch classifiers only; thresholds are "
            "authoring hints and do not establish causal or live performance."
        ),
        "episode_outcomes": [
            {
                key: episode.summary[key]
                for key in (
                    "episode",
                    "ticks",
                    "game_time_s",
                    "net_distance_m",
                    "max_forward_distance_m",
                    "distance_auc_m_s",
                    "terminal_reason",
                )
                if key in episode.summary
            }
            for episode in episodes
        ],
        "episode_rle": episode_segments,
    }


def _load_spec(
    controller: ControllerSpec | Mapping[str, Any] | str | Path,
    *,
    allowed_features: Collection[str],
) -> ControllerSpec:
    if isinstance(controller, ControllerSpec):
        return controller
    try:
        return load_controller(controller, allowed_features=allowed_features)
    except ControllerValidationError as exc:
        raise DemoAnalysisError(str(exc)) from exc


def _switches(actions: Sequence[int]) -> list[tuple[int, int, int]]:
    return [
        (slot, actions[slot - 1], actions[slot])
        for slot in range(1, len(actions))
        if actions[slot] != actions[slot - 1]
    ]


def _match_switches(
    teacher: Sequence[tuple[int, int, int]],
    predicted: Sequence[tuple[int, int, int]],
    *,
    tolerance: int,
) -> int:
    teacher_by_edge: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    predicted_by_edge: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    for slot, source, target in teacher:
        teacher_by_edge[(source, target)].append(slot)
    for slot, source, target in predicted:
        predicted_by_edge[(source, target)].append(slot)
    matched = 0
    for edge in sorted(set(teacher_by_edge) | set(predicted_by_edge)):
        left = teacher_by_edge[edge]
        right = predicted_by_edge[edge]
        i = j = 0
        while i < len(left) and j < len(right):
            if right[j] < left[i] - tolerance:
                j += 1
            elif right[j] > left[i] + tolerance:
                i += 1
            else:
                matched += 1
                i += 1
                j += 1
    return matched


def _duration_errors(teacher: Sequence[int], predicted: Sequence[int]) -> list[float]:
    teacher_by_action: defaultdict[int, list[int]] = defaultdict(list)
    predicted_by_action: defaultdict[int, list[int]] = defaultdict(list)
    for action, _start, length in _rle(teacher):
        teacher_by_action[action].append(length)
    for action, _start, length in _rle(predicted):
        predicted_by_action[action].append(length)
    errors: list[float] = []
    for action in sorted(set(teacher_by_action) | set(predicted_by_action)):
        expected = teacher_by_action[action]
        actual = predicted_by_action[action]
        for index in range(max(len(expected), len(actual))):
            expected_length = expected[index] if index < len(expected) else 0
            actual_length = actual[index] if index < len(actual) else 0
            errors.append(float(abs(expected_length - actual_length)))
    return errors


def _division(numerator: int, denominator: int, *, empty_value: float = 0.0) -> float:
    return numerator / denominator if denominator else empty_value


def _action_trace_sha256(traces: Sequence[Mapping[str, Any]]) -> str:
    raw = json.dumps(
        traces,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _sha256(raw)


def score_controller_on_teacher_states(
    controller: ControllerSpec | Mapping[str, Any] | str | Path,
    run: ExpertRun,
    *,
    split: str = "heldout",
    switch_tolerance_ticks: int = 1,
    allowed_features: Collection[str] | None = None,
) -> dict[str, Any]:
    """Replay an FSM on recorded teacher states and score imitation fidelity."""

    if not isinstance(run, ExpertRun):
        raise TypeError("run must be an ExpertRun returned by load_expert_run")
    if type(switch_tolerance_ticks) is not int or switch_tolerance_ticks < 0:
        raise DemoAnalysisError("switch_tolerance_ticks must be a nonnegative integer")
    feature_allowlist = set(STATE_FEATURES)
    feature_allowlist.update(run.feature_names)
    if allowed_features is not None:
        feature_allowlist.update(allowed_features)
    spec = _load_spec(controller, allowed_features=feature_allowlist)
    episodes = _selected_episodes(run, split)

    confusion: Counter[tuple[int, int]] = Counter()
    state_ticks: Counter[str] = Counter()
    edge_counts: Counter[str] = Counter()
    total_ticks = correct = 0
    teacher_switch_count = predicted_switch_count = matched_switch_count = 0
    duration_errors: list[float] = []
    per_episode: list[dict[str, Any]] = []
    teacher_traces: list[dict[str, Any]] = []
    predicted_traces: list[dict[str, Any]] = []

    for episode in episodes:
        machine = FSMController(spec)
        teacher_actions: list[int] = []
        predicted_actions: list[int] = []
        episode_correct = 0
        for event in episode.events:
            result = machine.step(event.features)
            teacher_actions.append(event.action_index)
            predicted_actions.append(result.action_index)
            confusion[(event.action_index, result.action_index)] += 1
            state_ticks[result.state_name] += 1
            if result.action_index == event.action_index:
                correct += 1
                episode_correct += 1
            total_ticks += 1
            if result.transition is not None:
                trace = result.transition
                if trace.kind == "guard":
                    edge = (
                        f"guard:{trace.from_state}[{trace.transition_index}]"
                        f"->{trace.to_state}"
                    )
                else:
                    edge = f"timeout:{trace.from_state}->{trace.to_state}"
                edge_counts[edge] += 1

        teacher_switches = _switches(teacher_actions)
        predicted_switches = _switches(predicted_actions)
        matched = _match_switches(
            teacher_switches,
            predicted_switches,
            tolerance=switch_tolerance_ticks,
        )
        errors = _duration_errors(teacher_actions, predicted_actions)
        teacher_switch_count += len(teacher_switches)
        predicted_switch_count += len(predicted_switches)
        matched_switch_count += matched
        duration_errors.extend(errors)
        teacher_trace = {"episode": episode.number, "actions": teacher_actions}
        predicted_trace = {
            "episode": episode.number,
            "actions": predicted_actions,
        }
        teacher_traces.append(teacher_trace)
        predicted_traces.append(predicted_trace)
        per_episode.append(
            {
                "episode": episode.number,
                "ticks": len(teacher_actions),
                "accuracy": episode_correct / len(teacher_actions),
                "teacher_switches": len(teacher_switches),
                "predicted_switches": len(predicted_switches),
                "matched_switches": matched,
                "segment_duration_mae_ticks": (
                    math.fsum(errors) / len(errors) if errors else 0.0
                ),
                "teacher_action_trace_sha256": _action_trace_sha256(
                    [teacher_trace]
                ),
                "predicted_action_trace_sha256": _action_trace_sha256(
                    [predicted_trace]
                ),
            }
        )

    action_classes = sorted(
        {teacher for teacher, _predicted in confusion}
        | {predicted for _teacher, predicted in confusion}
    )
    per_action: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for action in action_classes:
        true_positive = confusion[(action, action)]
        false_positive = sum(
            count
            for (teacher, predicted), count in confusion.items()
            if predicted == action and teacher != action
        )
        false_negative = sum(
            count
            for (teacher, predicted), count in confusion.items()
            if teacher == action and predicted != action
        )
        precision = _division(true_positive, true_positive + false_positive)
        recall = _division(true_positive, true_positive + false_negative)
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        f1_values.append(f1)
        per_action[str(action)] = {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    switch_precision = _division(
        matched_switch_count,
        predicted_switch_count,
        empty_value=1.0 if teacher_switch_count == 0 else 0.0,
    )
    switch_recall = _division(
        matched_switch_count,
        teacher_switch_count,
        empty_value=1.0 if predicted_switch_count == 0 else 0.0,
    )
    switch_f1 = (
        2.0 * switch_precision * switch_recall / (switch_precision + switch_recall)
        if switch_precision + switch_recall
        else 0.0
    )

    possible_edges: set[str] = set()
    for state_name, state in spec.states.items():
        possible_edges.add(f"timeout:{state_name}->{state.timeout_state}")
        possible_edges.update(
            f"guard:{state_name}[{index}]->{transition.to}"
            for index, transition in enumerate(state.transitions)
        )

    return {
        "score_version": 2,
        "evidence_kind": "counterfactual_fsm_replay_on_teacher_states",
        "environment_performance_claim": False,
        "controller_id": spec.controller_id,
        "controller_sha256": spec.sha256,
        "source_expert_run_summary_sha256": run.summary_sha256,
        "requested_split": split,
        "episode_ids": [episode.number for episode in episodes],
        "ticks": total_ticks,
        "teacher_action_trace_sha256": _action_trace_sha256(teacher_traces),
        "predicted_action_trace_sha256": _action_trace_sha256(predicted_traces),
        "accuracy": correct / total_ticks,
        "macro_f1": math.fsum(f1_values) / len(f1_values),
        "per_action": per_action,
        "switch_tolerance_ticks": switch_tolerance_ticks,
        "switches": {
            "teacher": teacher_switch_count,
            "predicted": predicted_switch_count,
            "matched": matched_switch_count,
            "precision": switch_precision,
            "recall": switch_recall,
            "f1": switch_f1,
        },
        "segment_duration_mae_ticks": (
            math.fsum(duration_errors) / len(duration_errors)
            if duration_errors
            else 0.0
        ),
        "state_coverage": {
            "ticks": {name: state_ticks[name] for name in sorted(state_ticks)},
            "visited": len(state_ticks),
            "possible": len(spec.states),
            "fraction": len(state_ticks) / len(spec.states),
        },
        "edge_coverage": {
            "counts": {name: edge_counts[name] for name in sorted(edge_counts)},
            "visited": len(edge_counts),
            "possible": len(possible_edges),
            "fraction": (
                len(edge_counts) / len(possible_edges) if possible_edges else 1.0
            ),
        },
        "per_episode": per_episode,
    }


def generate_timing_perturbations(
    parent_controller: ControllerSpec | Mapping[str, Any] | str | Path,
    *,
    allowed_features: Collection[str] = STATE_FEATURES,
    deltas: Sequence[int] = (-1, 1),
    max_candidates: int = 128,
) -> list[dict[str, Any]]:
    """Generate deterministic schema-valid one-coordinate timing variants.

    Each returned value is a complete controller object that differs from the
    normalized parent in exactly one state's ``min_ticks`` or ``max_ticks``.
    Invalid boundary/crossing moves are skipped, and canonical duplicates are
    removed.  Controller identity is intentionally unchanged; the authoring
    registrar assigns the eventual candidate identity.
    """

    if type(max_candidates) is not int or not 1 <= max_candidates <= 128:
        raise DemoAnalysisError("max_candidates must be an integer from 1 to 128")
    if isinstance(deltas, (str, bytes)):
        raise DemoAnalysisError("deltas must be a sequence of nonzero integers")
    normalized_deltas: list[int] = []
    for delta in deltas:
        if type(delta) is not int or delta == 0 or abs(delta) > MAX_TICKS:
            raise DemoAnalysisError(
                f"timing delta {delta!r} must be a nonzero integer with "
                f"absolute value at most {MAX_TICKS}"
            )
        normalized_deltas.append(delta)
    normalized_deltas = sorted(set(normalized_deltas))
    if not normalized_deltas:
        return []

    spec = _load_spec(parent_controller, allowed_features=allowed_features)
    parent = spec.to_dict()
    parent_canonical = spec.canonical_json
    seen: set[str] = {parent_canonical}
    candidates: list[dict[str, Any]] = []
    for state_name in sorted(parent["states"]):
        for field in ("min_ticks", "max_ticks"):
            old_value = parent["states"][state_name][field]
            for delta in normalized_deltas:
                candidate = json.loads(json.dumps(parent, allow_nan=False))
                candidate["states"][state_name][field] = old_value + delta
                try:
                    candidate_spec = validate_controller(
                        candidate, allowed_features=allowed_features
                    )
                except ControllerValidationError:
                    continue
                canonical = candidate_spec.canonical_json
                if canonical in seen:
                    continue
                seen.add(canonical)
                candidates.append(candidate_spec.to_dict())
                if len(candidates) >= max_candidates:
                    return candidates
    return candidates


def generate_open_loop_lasso_candidates(
    run: ExpertRun,
    *,
    split: str = "train",
    max_candidates: int = 32,
    state_budgets: Sequence[int] = (8, 16, 24, 32),
) -> list[dict[str, Any]]:
    """Compress teacher RLE traces into bounded prefix-plus-loop FSMs.

    These deterministic open-loop candidates are deliberately weak symbolic
    baselines: a finite prefix reproduces one demonstrated action schedule and
    the last state loops to an earlier suffix.  They use only the requested
    split, contain no executable code, and provide useful bootstrap diversity
    for later guarded controllers.
    """

    if not isinstance(run, ExpertRun):
        raise TypeError("run must be an ExpertRun returned by load_expert_run")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 128:
        raise DemoAnalysisError("max_candidates must be an integer from 1 to 128")
    normalized_budgets: list[int] = []
    for budget in state_budgets:
        if type(budget) is not int or not 1 <= budget <= 32:
            raise DemoAnalysisError(
                "state_budgets must contain integers from 1 to 32"
            )
        normalized_budgets.append(budget)
    normalized_budgets = sorted(set(normalized_budgets))
    if not normalized_budgets:
        return []

    episode_variants: list[list[tuple[int, int, list[tuple[int, int, int]]]]] = []
    for episode in _selected_episodes(run, split):
        segments = _rle([event.action_index for event in episode.events])
        variants: list[tuple[int, int, list[tuple[int, int, int]]]] = []
        for budget in normalized_budgets:
            selected = segments[: min(budget, len(segments))]
            if not selected:
                continue
            state_count = len(selected)
            tail_lengths = sorted(
                {
                    min(state_count, 4),
                    min(state_count, 8),
                    min(state_count, max(1, state_count // 2)),
                    state_count,
                }
            )
            for tail_length in tail_lengths:
                loop_start = state_count - tail_length
                variants.append(
                    (episode.number, loop_start, list(selected))
                )
        episode_variants.append(variants)

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for offset in range(
        max((len(variants) for variants in episode_variants), default=0)
    ):
        for variants in episode_variants:
            if offset >= len(variants):
                continue
            episode_number, loop_start, segments = variants[offset]
            states: dict[str, Any] = {}
            for index, (action, _start, length) in enumerate(segments):
                state_name = f"phase_{index:02d}"
                timeout_index = index + 1 if index + 1 < len(segments) else loop_start
                states[state_name] = {
                    "keys": list(ACTION_KEYS[action]),
                    "min_ticks": length,
                    "max_ticks": length,
                    "transitions": [],
                    "timeout_state": f"phase_{timeout_index:02d}",
                }
            value = {
                "schema_version": 1,
                "controller_id": (
                    f"teacher-lasso-e{episode_number:04d}-"
                    f"s{len(segments):02d}-l{loop_start:02d}"
                ),
                "tick_ms": 100,
                "initial_state": "phase_00",
                "states": states,
            }
            try:
                spec = validate_controller(value, allowed_features=STATE_FEATURES)
            except ControllerValidationError as exc:  # defensive contract guard
                raise DemoAnalysisError(str(exc)) from exc
            behavior = spec.to_dict()
            behavior["controller_id"] = "teacher-lasso-behavior"
            digest = _sha256(
                json.dumps(
                    behavior,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
            )
            if digest in seen:
                continue
            seen.add(digest)
            candidates.append(spec.to_dict())
            if len(candidates) >= max_candidates:
                return candidates
    return candidates


__all__ = [
    "DemoAnalysisError",
    "ExpertEpisode",
    "ExpertEvent",
    "ExpertRun",
    "build_demonstration_digest",
    "generate_timing_perturbations",
    "generate_open_loop_lasso_candidates",
    "load_expert_run",
    "score_controller_on_teacher_states",
]
