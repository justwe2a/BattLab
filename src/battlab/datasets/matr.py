"""Bounded MATR HDF5 reader with explicit raw and merged cycle identities."""
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace

CONTINUATIONS = dict(zip(
    ("b1c0", "b1c1", "b1c2", "b1c3", "b1c4"),
    ("b2c7", "b2c8", "b2c9", "b2c15", "b2c16")))


@dataclass(frozen=True)
class CycleLocation:
    source_cell: str
    raw_key: int
    merged_raw_key: int
    processed_index: int


class MergedCycles(Sequence):
    """Skip only merged raw key zero; continuation raw key zero is retained."""

    def __init__(self, segments, reader):
        self.segments = tuple(segments)  # (cell ID, raw cycle count)
        if not self.segments or any(n <= 0 for _, n in self.segments):
            raise ValueError("Each source segment needs positive cycle count")
        self.reader = reader

    def __len__(self):
        return sum(n for _, n in self.segments) - 1

    def location(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        merged_key = index + 1
        offset = 0
        for cell, count in self.segments:
            if merged_key < offset + count:
                return CycleLocation(cell, merged_key - offset, merged_key, index)
            offset += count
        raise AssertionError("Unreachable cycle location")

    def __getitem__(self, index):
        if isinstance(index, slice):
            raise TypeError("Use explicit indices; materializing a cycle slice is not supported")
        return self.reader(self.location(index))


class MATRStore:
    """Own the HDF5 handles; close all handles on success and exceptions."""

    def __init__(self, paths):
        self.paths = paths  # batch number -> Path
        self.stack = ExitStack()
        self.files = {}
        self._groups_cache = {}

    def __enter__(self):
        import h5py
        try:
            for batch, path in self.paths.items():
                self.files[batch] = self.stack.enter_context(h5py.File(path, "r"))
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *args):
        self._groups_cache.clear()
        self.stack.close()

    def groups(self, cell):
        if cell in self._groups_cache:
            return self._groups_cache[cell]
        batch, index = cell[1:].split("c")
        file = self.files[int(batch)]
        root = file["batch"]
        index = int(index)
        result = file, file[root["cycles"][index, 0]], file[root["summary"][index, 0]]
        self._groups_cache[cell] = result
        return result

    def count(self, cell):
        _, cycles, _ = self.groups(cell)
        return cycles["I"].shape[0]

    def vector(self, cell, field):
        import numpy as np
        _, _, summary = self.groups(cell)
        return np.asarray(summary[field][0, :]).reshape(-1)

    def values(self, location, field):
        import numpy as np
        file, cycles, _ = self.groups(location.source_cell)
        return np.asarray(file[cycles[field][location.raw_key, 0]][:]).reshape(-1)

    def cycle(self, location):
        # Variance uses Qdlin; the label uses Qd. All other fields are deliberately
        # absent, so accidentally using this view for full_model fails visibly.
        return SimpleNamespace(
            cycle_number=location.merged_raw_key,
            discharge_capacity_in_Ah=self.values(location, "Qd").tolist(),
            additional_data={"Qdlin": self.values(location, "Qdlin").tolist()},
        )

    def view(self, cell):
        segments = [(cell, self.count(cell))]
        if cell in CONTINUATIONS:
            other = CONTINUATIONS[cell]
            segments.append((other, self.count(other)))
        return SimpleNamespace(
            cell_id=f"MATR_{cell}", nominal_capacity_in_Ah=1.1,
            cycle_data=MergedCycles(segments, self.cycle),
        )

    def audit_cycles(self, cell):
        """Return source facts, not a guessed physical-cycle interpretation."""
        view = self.view(cell)
        summaries = {name: self.vector(name, "cycle") for name, _ in view.cycle_data.segments}
        summary_lengths = {name: len(v) for name, v in summaries.items()}
        offset = 0
        offsets = {}
        for name, _ in view.cycle_data.segments:
            offsets[name] = offset
            offset += summary_lengths[name]
        for index in range(len(view.cycle_data)):
            location = view.cycle_data.location(index)
            vector = summaries[location.source_cell]
            # Do not silently align a summary vector with a different length.
            if len(vector) != self.count(location.source_cell):
                raise ValueError(f"Summary/cycle length mismatch for {location.source_cell}")
            qd = self.values(location, "Qd").tolist()
            if not qd:
                raise ValueError(f"Empty discharge-capacity curve: {location}")
            yield {
                "cell_id": cell, "processed_index": index,
                "source_cell": location.source_cell, "raw_key": location.raw_key,
                "upstream_cycle_number": location.merged_raw_key,
                "source_summary_cycle": float(vector[location.raw_key]),
                "upstream_merged_summary_cycle": float(vector[location.raw_key]) + offsets[location.source_cell],
                "max_discharge_capacity_Ah": max(qd),
                "crosses_official_EOL": max(qd) <= 1.1 * 0.8,
            }
