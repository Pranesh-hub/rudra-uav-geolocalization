"""geoloc: UAV visual geo-localisation on a satellite map.

Locates the image-centre ground point of an EO/IR UAV image on a ~100 x 100 km map,
given a 5 km prior plus altitude/attitude/camera metadata, or answers "no match".
Steps: normalise, coarse search, verify, confidence, decide.
"""
