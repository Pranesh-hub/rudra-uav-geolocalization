"""One synthetic sample's row of the organiser's metadata.csv (used by `code/preprocess`)."""


def kit_row(m: dict, truth: str = "ground") -> dict:
    """One sample's metadata.csv row in the organiser's schema (`export-kit`; also the preprocessing pipeline's kits). truth: ground
    (lat/lon_gtruth = the image-centre ground point G) | camera (the camera position). Columns starting with _ are bookkeeping."""
    from geoloc.geometry.crs import utm_to_latlon
    if truth not in ("ground", "camera"):
        raise ValueError(f"truth must be ground | camera, got {truth!r}")
    tl, tn = ("lat", "lon") if truth == "camera" else ("G_lat", "G_lon")
    p, K, dist = m["pose"], m["camera"]["K"], m["camera"]["dist"]
    plat, plon = utm_to_latlon(m["search"]["prior_en"][0], m["search"]["prior_en"][1], m["epsg"])
    z_cam_ground = p["C_enz"][2] - p["h_agl"]
    return {"filename": f"{m['key']}.png", "lat_sc": f"{float(plat):.8f}", "lon_sc": f"{float(plon):.8f}",
            "lat_gtruth": f"{p[tl]:.8f}", "lon_gtruth": f"{p[tn]:.8f}", "alt": f"{p['h_agl']:.2f}",
            "alt_takeoff_pt_dem": f"{z_cam_ground:.2f}", "yaw": f"{p['yaw'] % 360:.4f}", "pitch": f"{p['pitch'] % 360:.4f}",
            "roll": f"{p['roll'] % 360:.4f}", "cam_fx": K[0][0], "cam_fy": K[1][1], "cam_cx": K[0][2], "cam_cy": K[1][2],
            "cam_k1": dist[0], "cam_k2": dist[1], "cam_k3": dist[4] if len(dist) > 4 else 0.0, "cam_p1": dist[2],
            "cam_p2": dist[3], "_split": m["split"], "_condition": m["style"]["condition"],
            "_inverted": m["sensor"]["inverted"], "_map": m["map"]}
