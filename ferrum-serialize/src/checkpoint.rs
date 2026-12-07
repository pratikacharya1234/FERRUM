//! Training checkpoints: named tensors plus named `u64` scalars (step counts,
//! random-generator state, configuration) in one file.
//!
//! The file is an ordinary [`save`](crate::save) file; each scalar is stored as
//! a one-element I64 tensor named `__scalar__.<name>` holding the `u64`'s bits.
//! Writes go to `<path>.tmp` first and are renamed into place, so an
//! interrupted save leaves the previous checkpoint intact.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use ferrum_core::{Device, FerrumError, Result, Tensor};

const SCALAR_PREFIX: &str = "__scalar__.";

#[derive(Debug, Clone, Default)]
pub struct Checkpoint {
    pub tensors: BTreeMap<String, Tensor>,
    pub scalars: BTreeMap<String, u64>,
}

impl Checkpoint {
    pub fn new() -> Self {
        Self::default()
    }

    /// The tensor `name`, or an error naming what is missing.
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| FerrumError::SerializationError {
            message: format!("checkpoint has no tensor `{name}`"),
        })
    }

    /// The same checkpoint with every tensor on `device` (scalars are host
    /// values and stay as they are). Saving works from any device, since
    /// each tensor is read back for writing, but loading gives CPU tensors:
    /// use this, or [`load_checkpoint_to`], to resume a GPU run.
    pub fn to_device(&self, device: Device) -> Result<Checkpoint> {
        let mut tensors = BTreeMap::new();
        for (name, t) in &self.tensors {
            let moved = if t.device() == device { t.clone() } else { t.detach().to_device(device)? };
            tensors.insert(name.clone(), moved);
        }
        Ok(Checkpoint { tensors, scalars: self.scalars.clone() })
    }

    /// The scalar `name`, or an error naming what is missing.
    pub fn scalar(&self, name: &str) -> Result<u64> {
        self.scalars.get(name).copied().ok_or_else(|| FerrumError::SerializationError {
            message: format!("checkpoint has no scalar `{name}`"),
        })
    }
}

/// Write `ck` to `path` (via `<path>.tmp` and a rename).
pub fn save_checkpoint<P: AsRef<Path>>(ck: &Checkpoint, path: P) -> Result<()> {
    let path = path.as_ref();
    let mut all: HashMap<String, Tensor> = HashMap::with_capacity(ck.tensors.len() + ck.scalars.len());
    for (name, t) in &ck.tensors {
        if name.starts_with(SCALAR_PREFIX) {
            return Err(FerrumError::SerializationError {
                message: format!("tensor name `{name}` uses the reserved prefix `{SCALAR_PREFIX}`"),
            });
        }
        all.insert(name.clone(), t.clone());
    }
    for (name, &v) in &ck.scalars {
        all.insert(format!("{SCALAR_PREFIX}{name}"), Tensor::from_slice(&[v as i64], vec![1], Device::Cpu)?);
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    crate::save(&all, &tmp)?;
    std::fs::rename(&tmp, path).map_err(|e| FerrumError::SerializationError {
        message: format!("could not move checkpoint into place at {}: {e}", path.display()),
    })
}

/// [`load_checkpoint`], with every tensor moved to `device`.
pub fn load_checkpoint_to<P: AsRef<Path>>(path: P, device: Device) -> Result<Checkpoint> {
    load_checkpoint(path)?.to_device(device)
}

pub fn load_checkpoint<P: AsRef<Path>>(path: P) -> Result<Checkpoint> {
    let mut ck = Checkpoint::new();
    for (name, t) in crate::load(path)? {
        match name.strip_prefix(SCALAR_PREFIX) {
            Some(s) => {
                let v = t.to_vec::<i64>()?;
                if v.len() != 1 {
                    return Err(FerrumError::SerializationError {
                        message: format!("scalar `{s}` has {} values", v.len()),
                    });
                }
                ck.scalars.insert(s.to_string(), v[0] as u64);
            }
            None => {
                ck.tensors.insert(name, t);
            }
        }
    }
    Ok(ck)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_is_bit_exact() {
        let dir = std::env::temp_dir().join(format!("ferrum-ckpt-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.ckpt");

        let mut ck = Checkpoint::new();
        let w: Vec<f32> = vec![1.0, -0.0, f32::MIN_POSITIVE, 1.0e-45, 3.4e38, 0.1, -2.5, 7.0];
        ck.tensors.insert("w".into(), Tensor::from_slice(&w, vec![2, 4], Device::Cpu).unwrap());
        ck.tensors.insert("ids".into(), Tensor::from_slice(&[3i64, -1, 9], vec![3], Device::Cpu).unwrap());
        ck.scalars.insert("step".into(), 1234);
        ck.scalars.insert("rng".into(), u64::MAX - 5);
        save_checkpoint(&ck, &path).unwrap();
        assert!(!dir.join("a.ckpt.tmp").exists(), "temporary file left behind");

        let back = load_checkpoint(&path).unwrap();
        assert_eq!(back.scalars, ck.scalars);
        let got = back.tensor("w").unwrap();
        assert_eq!(got.shape(), &[2, 4]);
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(got.to_vec::<f32>().unwrap()), bits(w));
        assert_eq!(back.tensor("ids").unwrap().to_vec::<i64>().unwrap(), vec![3, -1, 9]);
        assert!(back.tensor("missing").is_err());
        assert!(back.scalar("missing").is_err());

        let mut bad = Checkpoint::new();
        bad.tensors.insert("__scalar__.x".into(), Tensor::from_slice(&[1.0f32], vec![1], Device::Cpu).unwrap());
        assert!(save_checkpoint(&bad, dir.join("b.ckpt")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod determinism_tests {
    use super::*;

    /// The same contents give the same file, byte for byte.
    #[test]
    fn same_checkpoint_same_bytes() {
        let dir = std::env::temp_dir().join(format!("ferrum-ckpt-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ck = Checkpoint::new();
        for i in 0..40 {
            ck.tensors.insert(format!("t{i}"), Tensor::from_slice(&[i as f32; 3], vec![3], Device::Cpu).unwrap());
            ck.scalars.insert(format!("s{i}"), i);
        }
        save_checkpoint(&ck, dir.join("a")).unwrap();
        save_checkpoint(&ck, dir.join("b")).unwrap();
        assert_eq!(std::fs::read(dir.join("a")).unwrap(), std::fs::read(dir.join("b")).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
