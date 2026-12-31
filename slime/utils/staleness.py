"""Policy age in weight-update units (fresh samples have age zero)."""

from slime.data.attempts import group_attempts
from slime.utils.types import Sample


def fully_async_metrics_enabled(args) -> bool:
    return "fully_async" in (getattr(args, "rollout_function_path", None) or "")


def sample_staleness(sample: Sample, current_weight_version: int) -> int | None:
    return version_staleness(sample.weight_versions, current_weight_version)


def version_staleness(versions, current_weight_version: int) -> int | None:
    """Use the oldest generation version, skipping incomplete or future histories."""
    if not isinstance(versions, (list, tuple)) or not versions:
        return None
    if any(not str(v).isascii() or not str(v).removeprefix("-").isdigit() for v in versions):
        return None
    numeric_versions = [int(v) for v in versions]
    if max(numeric_versions) > current_weight_version:
        return None
    return current_weight_version - min(numeric_versions)


def compute_staleness_metrics(samples: list[Sample], current_weight_version: int | None) -> dict[str, float | int]:
    if current_weight_version is None:
        return {}
    ages, segments = [], []
    for rows in group_attempts(samples):
        values = [sample_staleness(s, current_weight_version) for s in rows]
        segments.extend(values)
        # One missing history makes the oldest policy of the attempt unknowable.
        ages.append(None if None in values else max(values))
    metrics = _age_metrics(ages)
    if len(segments) != len(ages):
        metrics.update({f"segment/{key}": value for key, value in _age_metrics(segments).items()})
    return metrics


def _age_metrics(ages):
    known = [age for age in ages if age is not None]
    metrics: dict[str, float | int] = {"staleness/unknown_count": len(ages) - len(known)}
    if known:
        metrics["staleness/mean"] = sum(known) / len(known)
        metrics["staleness/max"] = max(known)
    return metrics


def staleness_enabled(args) -> bool:
    return getattr(args, "max_rollout_staleness", None) is not None


def require_version(value, *, source="serving") -> int:
    """Strict version clock for admission. Never infer a version from a rollout ID."""
    if type(value) not in (int, str) or not str(value).isascii() or not str(value).isdigit():
        raise ValueError(f"Unknown or invalid {source} weight version {value!r}")
    return int(value)


def published_version(args) -> int:
    return require_version(getattr(args, "rollout_weight_version", None))


def check_version_floor(version, previous):
    current = require_version(version)
    floor = require_version(previous, source="saved")
    if current < floor:
        raise ValueError(f"Serving weight version regressed from {floor} to {current}. Cannot compare rollout ages")
    return current


def generation_versions(meta, count):
    """SGLang in-place updates may split even a single request across policies."""
    if "weight_versions" not in meta:
        return [str(require_version(meta.get("weight_version"), source="generation"))]
    spans = meta["weight_versions"]
    if not isinstance(spans, list) or not spans:
        raise ValueError(f"Missing generation weight version spans for {count} tokens")
    end = 0
    versions = []
    for span in spans:
        if (
            not isinstance(span, dict)
            or type(span.get("start")) is not int
            or span["start"] != end
            or type(span.get("end")) is not int
            or span["end"] <= end
        ):
            raise ValueError(f"Invalid generation weight version span {span!r} after token {end}")
        versions.append(str(require_version(span.get("version"), source="generation")))
        end = span["end"]
    if end != count:
        raise ValueError(f"Generation weight version spans cover {end} of {count} tokens")
    if "weight_version" in meta and require_version(meta["weight_version"], source="generation") != int(versions[-1]):
        raise ValueError("Terminal weight version disagrees with generation spans")
    return versions


def oldest_group_version(group, *, partial=False, current=None):
    """Scan every segment, skipping only untouched prompts in partial inputs.

    A live request can see a newly installed version before the learner has
    acknowledged it. At admission, pass the fixed serving snapshot as current.
    """
    from slime.rollout.base_types import iter_samples

    oldest = None
    for sample in iter_samples(group):
        versions = sample.weight_versions
        if not versions and partial and not sample.response_length and sample.status in (
            Sample.Status.PENDING,
            Sample.Status.ABORTED,
        ):
            continue
        if not isinstance(versions, (list, tuple)) or not versions:
            raise ValueError(f"Missing weight_versions for sample {sample.index} with --max-rollout-staleness")
        for raw in versions:
            version = require_version(raw, source=f"sample {sample.index}")
            if current is not None and version > current:
                raise ValueError(
                    f"Sample {sample.index} has future weight version {version} > serving {current}. "
                    "Check restored learner and rollout queue versions"
                )
            oldest = version if oldest is None else min(oldest, version)
    if oldest is None and not partial:
        raise ValueError("Cannot determine weight_versions for an empty rollout group")
    return oldest


def group_staleness(group, current_weight_version, *, partial=False):
    """Maximum age across all attempts and segments, including retained siblings."""
    current = require_version(current_weight_version)
    oldest = oldest_group_version(group, partial=partial, current=current)
    return current - oldest if oldest is not None else None
