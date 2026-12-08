//! T-5548: a country's far-end length on the commute curves a joint solve (`bin/joint_gravity.rs`)
//! writes. The far end is the same curve with a shorter length, 1/km = 1/base + 1/far_km, written
//! into `gravity.decay_km` (which the game reads as it is) with the base beside it in
//! `decay_km_base`, so solving again composes once.

use serde_json::{json, Value};

/// The far-end length for a country's commutes: `--far-km` (`flag`), else borders.json
/// `commute_far_km` for the country, else its `default`; absent, null or 0 is none.
pub fn far_km_of(borders: &Value, flag: Option<&str>, cc: &str) -> Option<f32> {
    let t = &borders["commute_far_km"];
    let km = flag.map(|f| f.parse::<f64>().expect("--far-km takes km")).or(t[cc].as_f64()).or(t["default"].as_f64());
    km.filter(|&k| k > 0.0).map(|k| k as f32)
}

/// A solved pack's (base, curve) lengths from its gravity block: composed on `decay_km_base` when
/// an earlier solve wrote one; none gives `decay_km` back untouched.
pub fn pack_decay_km(g: &Value, far_km: Option<f32>) -> (f32, f32) {
    let base = g["decay_km_base"].as_f64().or(g["decay_km"].as_f64()).expect("gravity block lacks decay_km") as f32;
    (base, far_km.map_or(base, |f| (1.0 / (1.0 / base as f64 + 1.0 / f as f64)) as f32))
}

/// The base beside the composed `decay_km` in a written header (the far end itself is in `gravity.joint`).
pub fn record_base_km(header: &str, base_km: f32) -> String {
    let mut v: Value = serde_json::from_str(header).unwrap();
    v["gravity"]["decay_km_base"] = json!(base_km);
    serde_json::to_string_pretty(&v).unwrap() + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no table entry, a solved pack's curve length is its header's, to the bit.
    #[test]
    fn far_km_absent_leaves_decay_km() {
        let g = json!({"decay_km": 17.3});
        for b in [json!({}), json!({"commute_far_km": {"default": null}}), json!({"commute_far_km": {"JP": 30.0}})] {
            let far = far_km_of(&b, None, "FR");
            assert_eq!(far, None);
            assert_eq!(pack_decay_km(&g, far), (17.3f32, 17.3f32));
        }
        assert_eq!(far_km_of(&json!({"commute_far_km": {"JP": 30.0}}), Some("0"), "JP"), None);
    }

    /// The far end composes with the base, and a second solve composes from the recorded base.
    #[test]
    fn far_km_composes_once() {
        let b = json!({"commute_far_km": {"default": 60.0, "JP": 30.0}});
        assert_eq!((far_km_of(&b, None, "JP"), far_km_of(&b, None, "FR"), far_km_of(&b, Some("45"), "JP")), (Some(30.0), Some(60.0), Some(45.0)));
        let (base, km) = pack_decay_km(&json!({"decay_km": 20.0}), Some(30.0));
        assert_eq!((base, km), (20.0, 12.0));
        // the header as written: the composed length in decay_km, the base beside it
        let h = json!({"gravity": {"decay_km": km, "decay_pow": 1.2}}).to_string();
        let again: Value = serde_json::from_str(&record_base_km(&h, base)).unwrap();
        assert_eq!(again["gravity"]["decay_km_base"], json!(20.0));
        assert_eq!(pack_decay_km(&again["gravity"], Some(30.0)), (20.0, 12.0));
        assert_eq!(pack_decay_km(&again["gravity"], None), (20.0, 20.0));
    }
}
