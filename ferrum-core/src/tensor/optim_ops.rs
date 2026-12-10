//! Multi-tensor optimizer kernels on CUDA: the global gradient norm and
//! the AdamW update of many tensors in a few launches, driven by a table of
//! device pointers (`gpu::MtEntry`) uploaded once per call. Used by
//! `ferrum_optim::Adam`; its per-tensor path stays the fallback.

use crate::gpu::MtAdamwScalars;
use crate::{DType, Device, FerrumError, Result, Tensor};


impl Tensor {
    /// Whether the multi-tensor kernels take these tensors: the crate is
    /// built with `cuda`, and every tensor is F32, contiguous and on the
    /// same CUDA device. An empty list is not supported.
    pub fn cuda_multi_tensor_supported(tensors: &[&Tensor]) -> bool {
        let Some(first) = tensors.first() else { return false };
        cfg!(feature = "cuda")
            && first.device.is_cuda()
            && tensors.iter().all(|t| t.device == first.device && t.dtype == DType::F32 && t.is_contiguous())
    }

    /// Global L2 norm of `grads` (all supported, see
    /// [`Self::cuda_multi_tensor_supported`]), two launches and one 16-byte
    /// read back to the host: f32 squares summed in f64, per chunk of
    /// `gpu::MT_CHUNK` elements and then over the chunks, both in a fixed
    /// order (no atomics), sqrt in f64. With `max_norm`, also returns a
    /// device tensor `[scale, clipped]` (F32) for [`Self::cuda_multi_adamw`]:
    /// `coef = max_norm / (norm + 1e-6)` in f64, `scale = f32(coef)` and
    /// `clipped = 1` when `coef < 1`, else `[1, 0]` (also when the norm is
    /// not finite). `cache` keeps the pointer table between calls; it is
    /// uploaded again only when a gradient's pointer or size changed.
    pub fn cuda_multi_grad_norm(grads: &[&Tensor], max_norm: Option<f64>, cache: &mut Option<MtTable>) -> Result<(f64, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        {
            if !Self::cuda_multi_tensor_supported(grads) {
                return Err(FerrumError::InvalidShape {
                    message: "multi-tensor grad norm: gradients must be F32, contiguous and on one CUDA device".into(),
                });
            }
            let device = grads[0].device;
            let backend = Self::gpu_backend("multi_sumsq")?;
            let entries: Vec<crate::gpu::MtEntry> = grads
                .iter()
                .map(|g| crate::gpu::MtEntry { g: g.cuda_elem_ptr(), n: g.numel() as u64, ..Default::default() })
                .collect();
            let t = MtTable::get(cache, entries, device)?;
            let partial = Self::cuda_output([t.nchunks.max(1)], DType::F64, device);
            let out = Self::cuda_output([2], DType::F64, device);
            let clip = max_norm.map(|_| Self::cuda_output([2], DType::F32, device));
            backend
                .multi_sumsq_f32(
                    t.table.cuda_elem_ptr(),
                    t.table.cuda_elem_ptr() + t.chunks_off,
                    t.nchunks,
                    partial.cuda_elem_ptr(),
                    out.cuda_elem_ptr(),
                    clip.as_ref().map_or(0, |c| c.cuda_elem_ptr()),
                    max_norm.unwrap_or(0.0),
                    t.elements,
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA multi_sumsq failed: {e}") })?;
            let host = out.to_vec::<f64>()?;
            Ok((host[1], clip))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (grads, max_norm, cache);
            Self::no_cuda("multi_sumsq")
        }
    }

    /// One AdamW update of every `params[i]` from `grads[i]` and its
    /// moments `m[i]`, `v[i]`, one launch, everything in place. With
    /// `has_state[i]` false the moments are not read (the first-update
    /// formulas) and only written. The per-element arithmetic and its order
    /// are those of `ferrum_optim::Adam::step`, each operation rounded to
    /// f32 on its own. With `clip` (from [`Self::cuda_multi_grad_norm`]) the
    /// gradient is first multiplied by its scale when its flag is set. All
    /// tensors supported, moments of their parameter's shape. The caller
    /// makes sure no one else shares the moments' storage. `cache` keeps
    /// the pointer table between calls; it is uploaded again only when a
    /// pointer, size or `has_state` changed.
    #[allow(clippy::too_many_arguments)]
    pub fn cuda_multi_adamw(
        params: &[&Tensor],
        grads: &[&Tensor],
        m: &[&Tensor],
        v: &[&Tensor],
        has_state: &[bool],
        scalars: MtAdamwScalars,
        clip: Option<&Tensor>,
        cache: &mut Option<MtTable>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let n = params.len();
            let bad = |msg: String| Err(FerrumError::InvalidShape { message: format!("multi-tensor adamw: {msg}") });
            if grads.len() != n || m.len() != n || v.len() != n || has_state.len() != n {
                return bad(format!("{n} params, {} grads, {} m, {} v, {} flags", grads.len(), m.len(), v.len(), has_state.len()));
            }
            let all: Vec<&Tensor> = params.iter().chain(grads).chain(m).chain(v).copied().collect();
            if !Self::cuda_multi_tensor_supported(&all) {
                return bad("tensors must be F32, contiguous and on one CUDA device".into());
            }
            for i in 0..n {
                let shape = params[i].shape();
                if grads[i].shape() != shape || m[i].shape() != shape || v[i].shape() != shape {
                    return bad(format!("tensor {i}: shapes do not match"));
                }
            }
            if let Some(c) = clip {
                if c.dtype != DType::F32 || c.numel() != 2 || c.device != params[0].device || !c.is_contiguous() {
                    return bad("clip must be a contiguous [2] F32 tensor on the same device".into());
                }
            }
            let device = params[0].device;
            let backend = Self::gpu_backend("multi_adamw")?;
            let entries: Vec<crate::gpu::MtEntry> = (0..n)
                .map(|i| crate::gpu::MtEntry {
                    p: params[i].cuda_elem_ptr(),
                    g: grads[i].cuda_elem_ptr(),
                    m_in: m[i].cuda_elem_ptr(),
                    v_in: v[i].cuda_elem_ptr(),
                    m_out: m[i].cuda_elem_ptr(),
                    v_out: v[i].cuda_elem_ptr(),
                    n: params[i].numel() as u64,
                    flags: has_state[i] as u64,
                })
                .collect();
            let t = MtTable::get(cache, entries, device)?;
            backend
                .multi_adamw_f32(
                    t.table.cuda_elem_ptr(),
                    t.table.cuda_elem_ptr() + t.chunks_off,
                    t.nchunks,
                    clip.map_or(0, |c| c.cuda_elem_ptr()),
                    scalars,
                    t.elements,
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA multi_adamw failed: {e}") })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (params, grads, m, v, has_state, scalars, clip, cache);
            Self::no_cuda("multi_adamw")
        }
    }

    /// A new contiguous CUDA F32 tensor of this shape whose contents are
    /// not set: for buffers a kernel writes in full before reading, such
    /// as the moments [`Self::cuda_multi_adamw`] writes on a first update.
    pub fn cuda_uninit_like(&self) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        {
            if !self.device.is_cuda() || self.dtype != DType::F32 {
                return Err(FerrumError::InvalidShape { message: format!("uninit_like: {:?} {:?}, want CUDA F32", self.device, self.dtype) });
            }
            Ok(Self::cuda_output(self.shape.clone(), DType::F32, self.device))
        }
        #[cfg(not(feature = "cuda"))]
        Self::no_cuda("uninit_like")
    }

    /// Give this tensor storage no other tensor shares, copying the data
    /// first when it is shared (a device-to-device copy on CUDA). Returns
    /// whether it copied. For writing into a tensor in place without
    /// changing what other handles to the old storage see.
    pub fn make_storage_unique(&mut self) -> Result<bool> {
        self.storage.make_unique()
    }
}

/// A multi-tensor pointer table on the device (see `gpu::MtEntry`) with the
/// entries it was built from. Callers keep one between steps and pass it
/// back; [`MtTable::get`] uploads a new table only when the entries differ.
/// The table's contents are a function of the entries alone, so reusing it
/// for equal entries is always correct.
pub struct MtTable {
    entries: Vec<crate::gpu::MtEntry>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    table: Tensor,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    chunks_off: u64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    nchunks: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    elements: u64,
    builds: u64,
}

impl MtTable {
    /// How many times this cache has uploaded a table (its first build
    /// included).
    pub fn builds(cache: &Option<MtTable>) -> u64 {
        cache.as_ref().map_or(0, |t| t.builds)
    }

    /// The table for `entries`: the cached one when its entries are equal,
    /// otherwise a new upload (one host-to-device copy) stored in `cache`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn get(cache: &mut Option<MtTable>, entries: Vec<crate::gpu::MtEntry>, device: Device) -> Result<&MtTable> {
        let same = cache.as_ref().is_some_and(|t| t.entries == entries && t.table.device == device);
        if !same {
            let builds = Self::builds(cache) + 1;
            let (words, nchunks) = crate::gpu::MtEntry::table_and_chunks(&entries);
            let words: Vec<i64> = words.into_iter().map(|w| w as i64).collect();
            let table = Tensor::from_slice(&words, [words.len()], device)?;
            let elements = entries.iter().map(|e| e.n).sum();
            let chunks_off = 8 * 8 * entries.len() as u64;
            *cache = Some(MtTable { entries, table, chunks_off, nchunks, elements, builds });
        }
        Ok(cache.as_ref().expect("set above"))
    }
}
