"""SIFT stand-in for the XoFTR matcher in the unit tests: OpenCV SIFT + ratio test + mutual nearest neighbour (no network, no GPU)."""

import cv2
import numpy as np

from geoloc.verify.matchers import Matcher


class SiftMatcher(Matcher):
    name = "sift"

    def __init__(self, vcfg: dict):
        super().__init__(vcfg)
        c = vcfg["sift"]
        self.sift = cv2.SIFT_create(nfeatures=int(c["max_keypoints"]))
        self.ratio = float(c["ratio"])
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def _match(self, q, m):
        kq, dq = self.sift.detectAndCompute(q, None)
        km, dm = self.sift.detectAndCompute(m, None)
        empty = (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
        if dq is None or dm is None or len(kq) < 2 or len(km) < 2:
            return empty
        back = {b.queryIdx: b.trainIdx for b in self.bf.match(dm, dq)}
        pairs, conf = [], []
        for a, b in self.bf.knnMatch(dq, dm, k=2):
            if a.distance < self.ratio * b.distance and back.get(a.trainIdx) == a.queryIdx:
                pairs.append((a.queryIdx, a.trainIdx))
                conf.append(1.0 - a.distance / max(b.distance, 1e-6))
        if not pairs:
            return empty
        pairs = np.array(pairs)
        pq = np.array([kq[i].pt for i in pairs[:, 0]])
        pm = np.array([km[i].pt for i in pairs[:, 1]])
        return pq, pm, np.array(conf)
