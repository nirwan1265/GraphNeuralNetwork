"""Algorithm selection from input availability, never from benchmark scores."""
from __future__ import annotations

import json
from pathlib import Path

from .registry import ALGORITHMS, DataRequirement


LEAP_CACHE_VERSION = "ordered-trajectories-v1"


def validate_input_paths(*, time_series=None, knockouts=None):
    for kind, path in (("time_series", time_series), ("knockouts", knockouts)):
        if path is not None and not Path(path).is_file():
            raise ValueError(f"{kind} input file does not exist: {path}")


def leap_cache_valid(directory):
    marker = Path(directory) / "GRN_LEAP.input_contract.txt"
    return marker.is_file() and marker.read_text().strip() == LEAP_CACHE_VERSION


def select_for_data(methods, *, time_series=False, knockouts=False, explicit=(), cache_dir=None):
    """Return compatible names and exclusion reasons; reject incompatible explicit names.

    STEADY_STATE means the method can use the expression matrix without time
    ordering, not that it must be excluded when ordered measurements exist.
    EITHER methods optionally use the supplied time-series view.
    """
    selected, excluded = [], {}
    explicit = set(explicit)
    for name in dict.fromkeys(methods):
        if name not in ALGORITHMS:
            raise ValueError(f"Unknown method: {name}")
        requirement = ALGORITHMS[name].requires
        if requirement is DataRequirement.TIME_SERIES and not time_series:
            excluded[name] = "requires ordered time-series data (--time-series)"
        elif requirement is DataRequirement.KNOCKOUT and not knockouts:
            excluded[name] = "requires knockout experiments (--knockouts)"
        elif (name == "LEAP" and cache_dir is not None
              and (Path(cache_dir) / "GRN_LEAP.csv").exists() and not leap_cache_valid(cache_dir)):
            excluded[name] = "legacy LEAP cache lacks ordered-trajectory provenance; regenerate it"
        else:
            selected.append(name)
    errors = [f"{name}: {why}" for name, why in excluded.items() if name in explicit]
    if errors:
        raise ValueError("Incompatible explicitly requested algorithms: " + "; ".join(errors))
    return selected, excluded


def write_selection(path, selected, excluded, *, time_series=False, knockouts=False,
                    loaded=None):
    """Record requested-compatible methods separately from available fusion members."""
    path = Path(path)
    record = {
        "selection_basis": "input requirements only; no gold standards or performance scores",
        "data_type": "time_series" if time_series else "steady_state",
        "has_knockouts": bool(knockouts),
        "selected": list(selected),
        "excluded": dict(excluded),
    }
    if loaded is not None:
        record["fusion_members"] = sorted(loaded)
        record["selected_without_usable_output"] = sorted(set(selected) - set(loaded))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
