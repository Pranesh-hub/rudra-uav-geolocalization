"""serve.features_ram: the feature grids of the coarser levels (cell >= serve.ram_min_cell_m) live in RAM instead of being memory-mapped from disk, and
(serve.ram_whiten) their map-side whitening (the same whiten_window code, applied once to the whole grid) is done at start-up instead of on every window."""
import time

import numpy as np


def load_into_ram(grids: dict, ccfg: dict, log=print, min_cell: float = 16.0, whiten: bool = True) -> None:
    from geoloc.coarse.stats import encoder_of, grid_transform, whiten_window
    from geoloc.coarse.window import SearchWindow
    for cell, g in sorted(grids.items()):
        if float(cell) < float(min_cell):
            continue
        t0 = time.monotonic()
        g.features = np.ascontiguousarray(g.features)
        g.valid = np.ascontiguousarray(g.valid)
        note = "raw"
        if whiten:
            t = grid_transform(g, ccfg["query"], log=log, encoder=encoder_of(ccfg))
            if t is not None and t.mode == "m2":
                win = SearchWindow(g.features, g.valid, 0, 0, g.transform, float(g.cell_m), g.epsg, (0.0, 0.0), "whole_map")
                g.features = whiten_window(win, t).features
                g.whitened = True
                note = "whitened"
        log(f"features in RAM: level {cell:g} m, {g.features.shape}, {g.features.nbytes / 2**30:.2f} GiB, {note}, {time.monotonic() - t0:.1f} s")
