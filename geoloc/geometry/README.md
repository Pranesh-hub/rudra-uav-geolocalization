# `geoloc/geometry`: coordinates, camera, attitude and homographies

The foundation of the package: it imports nothing else from `geoloc`. Everything else assumes its conventions.

## Conventions
- **World**: UTM metres (E, N), up = U; one UTM zone per map (Pokhran: EPSG:32642). Lat / lon are WGS84.
- **Pixels**: continuous (x, y) with (0, 0) at the top-left corner of the top-left pixel (rasterio / GDAL). OpenCV puts pixel centres at
  integers; `homography.to_cv2` converts.
- **Camera**: x right, y down, z along the optical axis. R maps world → camera; its rows are the camera axes in world coordinates.
- **Attitude** (official ideaForge definition, `attitude.py`): body FRD → NED, R = Rz(yaw) Ry(pitch) Rx(roll); yaw clockwise from north,
  pitch nose up, roll right wing down. The camera looks straight down and is rotated −90° about its axis, so the image top points
  along yaw + 180°. That is `serve.conventions.heading_offset_deg: 180`; the heading is then corrected by the grid convergence
  (`convergence.py`) because UTM north is not true north.

## Files

| file | what it does | main entry points |
|---|---|---|
| `crs.py` | lat / lon ↔ UTM ↔ raster pixels | `latlon_to_utm`, `utm_to_latlon`, `pixel_to_utm`, `utm_to_pixel` |
| `camera.py` | pinhole K, GSD and the nadir footprint | `intrinsics_from_focal`, `gsd`, `footprint` |
| `pose.py` | world → camera rotation from heading and tilt | `rotation_world_to_camera`, `nadir_rotation` |
| `attitude.py` | the official attitude as one function: camera → world rotation, image-up heading (`geometry.attitude_model: official`) | `camera_to_world`, `image_up_heading_deg` |
| `convergence.py` | angle wrap and the UTM grid convergence | `wrap_deg`, `grid_convergence_deg` |
| `homography.py` | ground-plane homographies, the image-centre ground point (the point the pipeline answers), the top-down normalisation | `normalisation_homography`, `image_centre_ground_point`, `ground_footprint` |
| `dem_height.py` | height above ground from a DEM (`geometry.height: dem_agl`); rudra_v1 uses flat ground (`takeoff`: AGL = `alt`) | `height_above_ground` |
