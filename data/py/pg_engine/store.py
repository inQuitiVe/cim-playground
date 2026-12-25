"""The generated site data, as the engine reads it."""

import json
from pathlib import Path


class Store:
    def __init__(self):
        self._sizes, self._curves, self._dims, self._areas = {}, {}, {}, {}
        self._folder = None

    @classmethod
    def from_directory(cls, path):
        """All of a build. A size is read from disk when it is first asked for."""
        store, folder = cls(), Path(path)
        store._folder = folder
        store.set_index(json.loads((folder / "index.json").read_text()))
        store.set_buffer_areas(json.loads((folder / "buffer-area.json").read_text()))
        for curve in (folder / "curves").glob("*.json"):
            store.add_curve(curve.stem, json.loads(curve.read_text()))
        return store

    def add_size(self, key, payload):
        self._sizes[key] = payload

    def add_curve(self, workload, curve):
        self._curves[workload] = curve

    def set_index(self, index):
        self._dims = {workload["name"]: workload["dims"] for workload in index["workloads"]}

    def set_buffer_areas(self, table):
        self._areas = {(int(technology), float(tile_kib)): area for technology, sizes in table.items()
                       for tile_kib, area in sizes.items()}

    def size(self, key):
        if key not in self._sizes and self._folder is not None:
            path = self._folder / "sizes" / f"{key}.json"
            if path.is_file():
                self._sizes[key] = json.loads(path.read_text())
        return self._sizes[key]

    def curve(self, workload):
        return self._curves[workload]

    def dims(self, workload):
        return self._dims[workload]

    def buffer_area(self, technology_nm, tile_kib):
        """Area of one tile buffer in mm2, or None if that size has no stored area."""
        return self._areas.get((int(technology_nm), float(tile_kib)))
