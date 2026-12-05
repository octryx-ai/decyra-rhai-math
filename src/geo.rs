//! Geo distances on a sphere (haversine, mean Earth radius 6371.0088 km, IUGG).
//! Survey-grade accuracy (ellipsoid) would require Vincenty/Karney – for risk and
//! analytics purposes the sphere is sufficient (error < 0.5 %).

use rhai::plugin::*;

use crate::util::*;

const EARTH_KM: f64 = 6371.0088;
const KM_PER_MILE: f64 = 1.609344;

fn haversine(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let dp = (lat2 - lat1).to_radians();
    let dl = (lon2 - lon1).to_radians();
    let a = (dp / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * EARTH_KM * a.sqrt().min(1.0).asin()
}

fn coords(func: &str, v: [&Dynamic; 4]) -> RResult<Option<[f64; 4]>> {
    let mut out = [0.0; 4];
    for (i, d) in v.iter().enumerate() {
        match num(func, d)? {
            Some(x) => out[i] = x,
            None => return Ok(None),
        }
    }
    for lat in [out[0], out[2]] {
        if !(-90.0..=90.0).contains(&lat) {
            return err(func, format!("latitude {lat} outside [-90, 90]"));
        }
    }
    Ok(Some(out))
}

#[export_module]
pub mod geo {
    use super::*;

    /// Distance in km between (lat1, lon1) and (lat2, lon2), given in degrees.
    #[rhai_fn(return_raw)]
    pub fn geo_distance_km(
        lat1: Dynamic,
        lon1: Dynamic,
        lat2: Dynamic,
        lon2: Dynamic,
    ) -> RResult<Dynamic> {
        Ok(
            match coords("geo_distance_km", [&lat1, &lon1, &lat2, &lon2])? {
                Some([a, b, c, d]) => f(haversine(a, b, c, d)),
                None => unit(),
            },
        )
    }

    #[rhai_fn(return_raw)]
    pub fn geo_distance_miles(
        lat1: Dynamic,
        lon1: Dynamic,
        lat2: Dynamic,
        lon2: Dynamic,
    ) -> RResult<Dynamic> {
        Ok(
            match coords("geo_distance_miles", [&lat1, &lon1, &lat2, &lon2])? {
                Some([a, b, c, d]) => f(haversine(a, b, c, d) / KM_PER_MILE),
                None => unit(),
            },
        )
    }

    /// true if the point is at most radius_km away from the center.
    #[rhai_fn(return_raw)]
    pub fn geo_in_radius(
        lat: Dynamic,
        lon: Dynamic,
        clat: Dynamic,
        clon: Dynamic,
        radius_km: Dynamic,
    ) -> RResult<Dynamic> {
        let Some([a, b, c, d]) = coords("geo_in_radius", [&lat, &lon, &clat, &clon])? else {
            return Ok(unit());
        };
        let r = req("geo_in_radius", "radius_km", &radius_km)?;
        Ok(Dynamic::from_bool(haversine(a, b, c, d) <= r))
    }

    /// true if the point lies within the rectangle [min_lat, max_lat] x [min_lon, max_lon].
    /// min_lon > max_lon means the rectangle crosses the antimeridian.
    #[rhai_fn(return_raw)]
    pub fn geo_bbox_contains(
        lat: Dynamic,
        lon: Dynamic,
        min_lat: FLOAT,
        min_lon: FLOAT,
        max_lat: FLOAT,
        max_lon: FLOAT,
    ) -> RResult<Dynamic> {
        let (Some(la), Some(lo)) = (
            num("geo_bbox_contains", &lat)?,
            num("geo_bbox_contains", &lon)?,
        ) else {
            return Ok(unit());
        };
        let lat_ok = la >= min_lat && la <= max_lat;
        let lon_ok = if min_lon <= max_lon {
            lo >= min_lon && lo <= max_lon
        } else {
            lo >= min_lon || lo <= max_lon
        };
        Ok(Dynamic::from_bool(lat_ok && lon_ok))
    }
}
