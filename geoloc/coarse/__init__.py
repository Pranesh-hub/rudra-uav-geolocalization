"""Search-window crop and coarse localisation (online steps 2-3): the map features within the search centre +/- (5 km + half the
footprint), the query's DINOv2 cells correlated against them over a few rotations -> heat map -> NMS top-K peaks, re-ranked with CFOG and MIND.
"""
