//! Multi-tensor optimizer kernels on CUDA: the global gradient norm and
//! the AdamW update of many tensors in a few launches, driven by a table of
//! device pointers (`gpu::MtEntry`) uploaded once per call. Used by
//! `ferrum_optim::Adam`; its per-tensor path stays the fallback.

use crate::gpu::MtAdamwScalars;
use crate::{DType, Result, Tensor};
#[cfg(feature = "cuda")]
use crate::{Device, FerrumError};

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
    /// not finite).
    pub fn cuda_multi_grad_norm(grads: &[&Tensor], max_norm: Option<f64>) -> Result<(f64, Option<Tensor>)> {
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
            let elements: u64 = entries.iter().map(|e| e.n).sum();
            let (table, chunks_ptr_off, nchunks) = Self::cuda_mt_table(&entries, device)?;
            let partial = Self::cuda_output([nchunks.max(1)], DType::F64, device)?;
            let out = Self::cuda_output([2], DType::F64, device)?;
            let clip = max_norm.map(|_| Self::cuda_output([2], DType::F32, device)).transpose()?;
            backend
                .multi_sumsq_f32(
                    table.cuda_elem_ptr(),
                    table.cuda_elem_ptr() + chunks_ptr_off,
                    nchunks,
                    partial.cuda_elem_ptr(),
                    out.cuda_elem_ptr(),
                    clip.as_ref().map_or(0, |c| c.cuda_elem_ptr()),
                    max_norm.unwrap_or(0.0),
                    elements,
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA multi_sumsq failed: {e}") })?;
            let host = out.to_vec::<f64>()?;
            Ok((host[1], clip))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (grads, max_norm);
            Self::no_cuda("multi_sumsq")
        }
    }

    /// One AdamW update of every `params[i]` from `grads[i]` and the
    /// moments `m[i]`, `v[i]` (`None`: the parameter's first update), one
    /// launch. The per-element arithmetic and its order are those of
    /// `ferrum_optim::Adam::step`, each operation rounded to f32 on its own.
    /// With `clip` (from [`Self::cuda_multi_grad_norm`]) the gradient is
    /// first multiplied by its scale when its flag is set. The parameters
    /// are updated in place; the new moments are new tensors, returned in
    /// order (the old ones are only read). All tensors supported, moments
    /// of their parameter's shape.
    pub fn cuda_multi_adamw(
        params: &[&Tensor],
        grads: &[&Tensor],
        m: &[Option<&Tensor>],
        v: &[Option<&Tensor>],
        scalars: MtAdamwScalars,
        clip: Option<&Tensor>,
    ) -> Result<Vec<(Tensor, Tensor)>> {
        #[cfg(feature = "cuda")]
        {
            let n = params.len();
            let bad = |msg: String| Err(FerrumError::InvalidShape { message: format!("multi-tensor adamw: {msg}") });
            if grads.len() != n || m.len() != n || v.len() != n {
                return bad(format!("{n} params, {} grads, {} m, {} v", grads.len(), m.len(), v.len()));
            }
            let mut all: Vec<&Tensor> = params.iter().chain(grads.iter()).copied().collect();
            all.extend(m.iter().chain(v.iter()).flatten().copied());
            if !Self::cuda_multi_tensor_supported(&all) {
                return bad("tensors must be F32, contiguous and on one CUDA device".into());
            }
            for i in 0..n {
                let same = |t: &Tensor| t.shape() == params[i].shape();
                if !same(grads[i]) || !m[i].is_none_or(same) || !v[i].is_none_or(same) || m[i].is_some() != v[i].is_some() {
                    return bad(format!("tensor {i}: shapes or moment presence do not match"));
                }
            }
            if let Some(c) = clip {
                if c.dtype != DType::F32 || c.numel() != 2 || c.device != params[0].device || !c.is_contiguous() {
                    return bad("clip must be a contiguous [2] F32 tensor on the same device".into());
                }
            }
            let device = params[0].device;
            let backend = Self::gpu_backend("multi_adamw")?;
            let out: Vec<(Tensor, Tensor)> = params
                .iter()
                .map(|p| {
                    let state = || Self::cuda_output(p.shape.clone(), DType::F32, device);
                    Ok((state()?, state()?))
                })
                .collect::<Result<_>>()?;
            let entries: Vec<crate::gpu::MtEntry> = (0..n)
                .map(|i| crate::gpu::MtEntry {
                    p: params[i].cuda_elem_ptr(),
                    g: grads[i].cuda_elem_ptr(),
                    m_in: m[i].map_or(0, |t| t.cuda_elem_ptr()),
                    v_in: v[i].map_or(0, |t| t.cuda_elem_ptr()),
                    m_out: out[i].0.cuda_elem_ptr(),
                    v_out: out[i].1.cuda_elem_ptr(),
                    n: params[i].numel() as u64,
                    flags: m[i].is_some() as u64,
                })
                .collect();
            let elements: u64 = entries.iter().map(|e| e.n).sum();
            let (table, chunks_ptr_off, nchunks) = Self::cuda_mt_table(&entries, device)?;
            backend
                .multi_adamw_f32(
                    table.cuda_elem_ptr(),
                    table.cuda_elem_ptr() + chunks_ptr_off,
                    nchunks,
                    clip.map_or(0, |c| c.cuda_elem_ptr()),
                    scalars,
                    elements,
                )
                .map_err(|e| FerrumError::InternalError { message: format!("CUDA multi_adamw failed: {e}") })?;
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (params, grads, m, v, scalars, clip);
            Self::no_cuda("multi_adamw")
        }
    }

    /// Upload the table and chunk list of `entries` (one host-to-device
    /// copy). Returns the device buffer, the byte offset of the chunk list
    /// in it and the number of chunks.
    #[cfg(feature = "cuda")]
    fn cuda_mt_table(entries: &[crate::gpu::MtEntry], device: Device) -> Result<(Tensor, u64, usize)> {
        let (words, nchunks) = crate::gpu::MtEntry::table_and_chunks(entries);
        let words: Vec<i64> = words.into_iter().map(|w| w as i64).collect();
        let table = Tensor::from_slice(&words, [words.len()], device)?;
        Ok((table, 8 * 8 * entries.len() as u64, nchunks))
    }
}
