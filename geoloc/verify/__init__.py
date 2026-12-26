"""Candidate verification (online step 4).

Point matching (XoFTR) between
the normalised query and the map tile at each coarse candidate, MAGSAC++ homography fitting,
the near-pure-shift sanity check, centre refinement through the homography, and an optional
early exit on a strongly verified candidate. See verify.py and matchers.py.
"""
