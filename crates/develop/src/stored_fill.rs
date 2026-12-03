//! Model fills stored with a Sneaky Erase spot ([`StoredFill`]), so rendering never needs the model.

use serde::{Deserialize, Serialize, Serializer};

use crate::segmask::{base64_decode, base64_encode, interned};

/// Largest fill side a stored fill may claim (hostile input caps the allocation).
pub const MAX_FILL_SIDE: usize = 1024;
/// Most fill data (base64 bytes) one settings document keeps when read from outside the app.
pub const MAX_STORED_FILL_BYTES: usize = 32 << 20;
/// Stored log ratios are clamped to ±`MAX_STOPS` stops.
pub const MAX_STOPS: f32 = 8.0;
/// Stored in steps of 1/`SCALE` stop.
const SCALE: f32 = 256.0;

/// A model's fill for a spot: a `w × h` grid of per-channel log ratios (in stops) over the part
/// `rect` of the image (normalized `[x0, y0, x1, y1]`, the frame of `Spot::points`), quantized to
/// `i16` little endian, deflated and base64 encoded.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct StoredFill {
    // (a damaged fill missing a field reads with its default, which never decodes: only that fill
    // is lost, not the settings document around it)
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub rect: [f64; 4],
    #[serde(default)]
    pub w: u32,
    #[serde(default)]
    pub h: u32,
    /// The grid's bytes, unless this is a reference into the snapshot's shared grid table
    /// (`grid` is set and `data` is empty), as for `SegMask`.
    #[serde(default)]
    pub data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<u32>,
}

impl StoredFill {
    /// From `w × h` log ratios (stops per channel); non-finite values store as 0.
    pub fn from_log_ratio(model: &str, rect: [f64; 4], w: usize, h: usize, stops: &[[f32; 3]]) -> StoredFill {
        let lim = MAX_STOPS * SCALE;
        let mut bytes = Vec::with_capacity(w * h * 6);
        for px in stops.iter().take(w * h) {
            for v in px {
                let q = if v.is_finite() { (v * SCALE).round().clamp(-lim, lim) as i16 } else { 0 };
                bytes.extend_from_slice(&q.to_le_bytes());
            }
        }
        let z = miniz_oxide::deflate::compress_to_vec(&bytes, 8);
        StoredFill { model: model.to_owned(), rect, w: w as u32, h: h as u32, data: base64_encode(&z), grid: None }
    }

    /// The covered part, normalized; `None` when damaged.
    pub fn bounds(&self) -> Option<[f64; 4]> {
        let r = self.rect;
        (r.iter().all(|v| v.is_finite()) && r[2] > r[0] && r[3] > r[1]).then_some(r)
    }

    /// The `w × h` log ratios, or `None` when the data is damaged or claims an absurd size.
    pub fn log_ratio(&self) -> Option<Vec<[f32; 3]>> {
        let (w, h) = (self.w as usize, self.h as usize);
        if w == 0 || h == 0 || w > MAX_FILL_SIDE || h > MAX_FILL_SIDE {
            return None;
        }
        self.bounds()?;
        let z = base64_decode(&self.data)?;
        let q = miniz_oxide::inflate::decompress_to_vec_with_limit(&z, w * h * 6).ok()?;
        if q.len() != w * h * 6 {
            return None;
        }
        Some(
            q.chunks_exact(6)
                .map(|c| {
                    let v = |i: usize| f32::from(i16::from_le_bytes([c[i], c[i + 1]])) / SCALE;
                    [v(0), v(2), v(4)]
                })
                .collect(),
        )
    }
}

impl Serialize for StoredFill {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        // As `SegMask`: a grid in the snapshot's shared table is written as its index; otherwise
        // the data is inline and a stray `grid` read from a document is dropped.
        let id = interned(&self.data);
        let mut map = serializer.serialize_map(Some(5))?;
        map.serialize_entry("model", &self.model)?;
        map.serialize_entry("rect", &self.rect)?;
        map.serialize_entry("w", &self.w)?;
        map.serialize_entry("h", &self.h)?;
        match id {
            Some(id) => map.serialize_entry("grid", &id)?,
            None => map.serialize_entry("data", &self.data)?,
        }
        map.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_ratio_round_trips_within_quantization() {
        let stops: Vec<[f32; 3]> = (0..12).map(|i| [i as f32 * 0.3 - 1.5, 0.25, -2.0]).collect();
        let f = StoredFill::from_log_ratio("test@1", [0.1, 0.2, 0.3, 0.4], 4, 3, &stops);
        let back = f.log_ratio().unwrap();
        for (a, b) in stops.iter().zip(&back) {
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() <= 1.0 / 256.0);
            }
        }
    }

    #[test]
    fn out_of_range_stops_are_clamped_not_wrapped() {
        let f = StoredFill::from_log_ratio("t", [0.0, 0.0, 1.0, 1.0], 1, 1, &[[100.0, -100.0, f32::NAN]]);
        let v = f.log_ratio().unwrap()[0];
        assert!(v[0] > 0.0 && v[0] <= MAX_STOPS && v[1] < 0.0 && v[1] >= -MAX_STOPS && v[2].is_finite());
    }

    #[test]
    fn a_fill_missing_its_size_loses_only_itself() {
        let ok = StoredFill::from_log_ratio("t", [0.4, 0.4, 0.6, 0.6], 2, 2, &[[0.0; 3]; 4]);
        let mut fill = serde_json::to_value(&ok).unwrap();
        fill.as_object_mut().unwrap().remove("w");
        let doc = serde_json::json!({
            "light": {"exposure": 1.25},
            "spots": [{"mode": "sneakyErase", "points": [{"x": 0.5, "y": 0.5}], "size": 0.05, "fill": fill}],
        });
        let s = crate::DevelopSettings::from_json(&doc).expect("the settings parse");
        assert_eq!(s.light.exposure, 1.25, "the other edits are kept");
        assert_eq!(s.spots.len(), 1, "the spot is kept");
        assert!(s.spots[0].fill.as_ref().is_none_or(|f| f.log_ratio().is_none()), "the damaged fill is not used");
    }

    #[test]
    fn hostile_fills_decode_to_none() {
        let ok = StoredFill::from_log_ratio("t", [0.0, 0.0, 1.0, 1.0], 2, 2, &[[0.0; 3]; 4]);
        for bad in [
            StoredFill { w: 0, ..ok.clone() },
            StoredFill { w: (MAX_FILL_SIDE + 1) as u32, ..ok.clone() },
            StoredFill { h: 3, ..ok.clone() },
            StoredFill { rect: [0.5, 0.0, 0.5, 1.0], ..ok.clone() },
            StoredFill { rect: [f64::NAN, 0.0, 1.0, 1.0], ..ok.clone() },
            StoredFill { data: "!!".into(), ..ok.clone() },
        ] {
            assert!(bad.log_ratio().is_none());
        }
    }
}
