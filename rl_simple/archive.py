"""CheckpointRecord and CheckpointArchive for harvesting and resuming mid-run states.

Stores Ante 2-7 shop states created by archetype shoppers and restores them
losslessly via jackdaw 0.2.3 Game.from_dict / Run.from_snapshot, backed by an
in-memory Run.clone() cache for microsecond-fast restarts.
"""

from __future__ import annotations

import gzip
import json
import random
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from rl_upgrade.sim import Run


@dataclass
class CheckpointRecord:
    state_id: str
    root_seed: str
    ante: int
    round: int
    archetype: str
    snapshot: dict
    dollars: int = 0
    jokers: list[str] | None = None
    bosses_cleared: int = 0
    cleared_rounds: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointRecord:
        return cls(
            state_id=str(data["state_id"]),
            root_seed=str(data["root_seed"]),
            ante=int(data["ante"]),
            round=int(data["round"]),
            archetype=str(data["archetype"]),
            snapshot=dict(data["snapshot"]),
            dollars=int(data.get("dollars", 0)),
            jokers=list(data.get("jokers") or []),
            bosses_cleared=int(data.get("bosses_cleared", 0)),
            cleared_rounds=int(data.get("cleared_rounds", 0)),
        )


class CheckpointArchive:
    """In-memory and on-disk collection of harvested checkpoint states."""

    def __init__(self, max_cached_runs: int = 500) -> None:
        self.records: dict[str, CheckpointRecord] = OrderedDict()
        self._max_cached_runs = int(max_cached_runs)
        self._run_cache: dict[str, Run] = {}
        self._by_ante: dict[int, list[CheckpointRecord]] = {}

    def add(self, record: CheckpointRecord) -> None:
        self.records[record.state_id] = record
        self._by_ante.setdefault(record.ante, []).append(record)

    def get(self, state_id: str) -> CheckpointRecord | None:
        return self.records.get(state_id)

    def __len__(self) -> int:
        return len(self.records)

    def restore(self, record: CheckpointRecord, track_deck: bool = True) -> Run:
        """Restore a live Run object from record.snapshot with in-memory caching."""
        cached = self._run_cache.get(record.state_id)
        if cached is not None:
            return cached.clone()

        run = Run.from_snapshot(record.snapshot, seed=record.root_seed, track_deck=track_deck)
        if len(self._run_cache) >= self._max_cached_runs:
            # Drop oldest entry
            oldest_key = next(iter(self._run_cache))
            del self._run_cache[oldest_key]
        self._run_cache[record.state_id] = run.clone()
        return run

    def sample(
        self,
        ante: int | None = None,
        archetype: str | None = None,
        rng: random.Random | None = None,
        balanced_by: str | None = None,
    ) -> CheckpointRecord:
        picker = rng or random
        if balanced_by == "ante" and ante is None and archetype is None:
            available_antes = [a for a, recs in self._by_ante.items() if recs]
            if not available_antes:
                raise KeyError("No records available in archive")
            selected_ante = picker.choice(available_antes)
            return picker.choice(self._by_ante[selected_ante])

        candidates = self.filter(
            ante_min=ante if ante is not None else 1,
            ante_max=ante if ante is not None else 8,
            archetype=archetype,
        )
        if not candidates:
            raise KeyError(f"No records matching ante={ante}, archetype={archetype}")
        return picker.choice(candidates)

    def filter(
        self,
        ante_min: int = 2,
        ante_max: int = 7,
        archetype: str | None = None,
    ) -> list[CheckpointRecord]:
        out = []
        for r in self.records.values():
            if ante_min <= r.ante <= ante_max:
                if archetype is None or r.archetype == archetype:
                    out.append(r)
        return out

    def deduplicated_ante6_runs(self) -> dict[str, list[CheckpointRecord]]:
        """Deduplicated Ante 6+ shop states: matched 1 per unique root seed per archetype."""
        grouped: dict[str, dict[str, CheckpointRecord]] = {}
        for r in self.records.values():
            if r.ante >= 6:
                arch_dict = grouped.setdefault(r.archetype, {})
                if r.root_seed not in arch_dict:
                    arch_dict[r.root_seed] = r
                elif r.ante < arch_dict[r.root_seed].ante or (
                    r.ante == arch_dict[r.root_seed].ante and r.round < arch_dict[r.root_seed].round
                ):
                    arch_dict[r.root_seed] = r

        return {arch: list(seeds.values()) for arch, seeds in grouped.items()}

    def summary(self) -> dict[str, Any]:
        antes: dict[int, int] = {}
        archetypes: dict[str, int] = {}
        unique_seeds_by_arch: dict[str, set[str]] = {}
        for r in self.records.values():
            antes[r.ante] = antes.get(r.ante, 0) + 1
            archetypes[r.archetype] = archetypes.get(r.archetype, 0) + 1
            unique_seeds_by_arch.setdefault(r.archetype, set()).add(r.root_seed)

        a6_dedup = self.deduplicated_ante6_runs()
        return {
            "total_records": len(self.records),
            "by_ante": {int(k): v for k, v in sorted(antes.items())},
            "by_archetype": archetypes,
            "unique_seeds_by_archetype": {k: len(v) for k, v in unique_seeds_by_arch.items()},
            "unique_ante6_plus": {k: len(v) for k, v in a6_dedup.items()},
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.name.endswith(".gz"):
            with gzip.open(p, "wt", encoding="utf-8") as f:
                f.write("[\n")
                first = True
                for r in self.records.values():
                    if not first:
                        f.write(",\n")
                    f.write(json.dumps(r.to_dict()))
                    first = False
                f.write("\n]\n")
        else:
            with open(p, "w", encoding="utf-8") as f:
                f.write("[\n")
                first = True
                for r in self.records.values():
                    if not first:
                        f.write(",\n")
                    f.write(json.dumps(r.to_dict()))
                    first = False
                f.write("\n]\n")

    @classmethod
    def load(cls, path: str | Path, max_per_ante: int | None = None) -> CheckpointArchive:
        p = Path(path)
        # Transparent fast-path for the 60MB raw harvest archive if compact cache exists
        if max_per_ante is not None and p.name == "harvest_archive.json.gz":
            fast_path = p.with_name("harvest_archive_train.json.gz")
            if fast_path.exists():
                p = fast_path

        archive = cls()
        if p.name.endswith(".gz"):
            f = gzip.open(p, "rt", encoding="utf-8")
        else:
            f = open(p, "r", encoding="utf-8")

        try:
            for line in f:
                line = line.strip()
                if not line or line in ("[", "]"):
                    continue
                if line.endswith(","):
                    line = line[:-1]
                data = json.loads(line)
                ante = int(data.get("ante", 1))
                if max_per_ante is not None and ante < 6:
                    current_count = len(archive._by_ante.get(ante, []))
                    if current_count >= max_per_ante:
                        continue
                archive.add(CheckpointRecord.from_dict(data))
        finally:
            f.close()

        return archive
