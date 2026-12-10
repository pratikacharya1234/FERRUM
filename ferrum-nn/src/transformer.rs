//! Transformer architecture components.
//!
//! Implements Multi-Head Attention, Transformer Encoder/Decoder layers.

use ferrum_core::{Device, DType, Result, Tensor};
use crate::module::Module;
use crate::linear::Linear;

/// Multi-Head Attention mechanism.
pub struct MultiHeadAttention {
    embed_dim: usize,
    num_heads: usize,
    head_dim: usize,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    scale: f32,
    training: bool,
}

impl MultiHeadAttention {
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        assert!(embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads");
        let head_dim = embed_dim / num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        Self {
            embed_dim,
            num_heads,
            head_dim,
            q_proj: Linear::new(embed_dim, embed_dim),
            k_proj: Linear::new(embed_dim, embed_dim),
            v_proj: Linear::new(embed_dim, embed_dim),
            out_proj: Linear::new(embed_dim, embed_dim),
            scale,
            training: true,
        }
    }

    /// Compute attention: softmax(Q @ K^T / sqrt(d_k)) @ V
    pub fn forward_attn(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let shape = query.shape();
        let batch = shape[0];
        let seq_len = shape[1];

        // Project Q, K, V
        let q = self.q_proj.forward(query)?;
        let k = self.k_proj.forward(key)?;
        let v = self.v_proj.forward(value)?;

        // Reshape for multi-head: [batch, seq, embed] -> [batch, heads, seq, head_dim]
        let q = self.reshape_for_attention(&q, batch, seq_len)?;
        let k = self.reshape_for_attention(&k, batch, seq_len)?;
        let v = self.reshape_for_attention(&v, batch, seq_len)?;

        // Attention scores: Q @ K^T
        let scores = self.compute_attention_scores(&q, &k)?;

        // Apply mask if provided
        let scores = if let Some(m) = mask {
            self.apply_mask(&scores, m)?
        } else {
            scores
        };

        // Softmax
        let attn_weights = self.softmax_last_dim(&scores)?;

        // Apply attention to values
        let attn_output = self.apply_attention(&attn_weights, &v)?;

        // Reshape back: [batch, heads, seq, head_dim] -> [batch, seq, embed]
        let output = self.reshape_from_attention(&attn_output, batch, seq_len)?;

        // Final projection
        self.out_proj.forward(&output)
    }

    fn reshape_for_attention(&self, x: &Tensor, batch: usize, seq_len: usize) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("reshape_for_attention", &[x])?;
        // [batch, seq, embed] -> [batch, seq, heads, head_dim] -> [batch, heads, seq, head_dim]
        let data = x.to_vec::<f32>()?;
        let mut reshaped = vec![0.0f32; batch * self.num_heads * seq_len * self.head_dim];

        for b in 0..batch {
            for s in 0..seq_len {
                for h in 0..self.num_heads {
                    for d in 0..self.head_dim {
                        let src_idx = b * seq_len * self.embed_dim + s * self.embed_dim + h * self.head_dim + d;
                        let dst_idx = b * self.num_heads * seq_len * self.head_dim 
                            + h * seq_len * self.head_dim + s * self.head_dim + d;
                        reshaped[dst_idx] = data[src_idx];
                    }
                }
            }
        }

        Tensor::from_slice(&reshaped, (batch, self.num_heads, seq_len, self.head_dim), x.device())
    }

    fn reshape_from_attention(&self, x: &Tensor, batch: usize, seq_len: usize) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("reshape_from_attention", &[x])?;
        let data = x.to_vec::<f32>()?;
        let mut reshaped = vec![0.0f32; batch * seq_len * self.embed_dim];

        for b in 0..batch {
            for h in 0..self.num_heads {
                for s in 0..seq_len {
                    for d in 0..self.head_dim {
                        let src_idx = b * self.num_heads * seq_len * self.head_dim 
                            + h * seq_len * self.head_dim + s * self.head_dim + d;
                        let dst_idx = b * seq_len * self.embed_dim + s * self.embed_dim + h * self.head_dim + d;
                        reshaped[dst_idx] = data[src_idx];
                    }
                }
            }
        }

        Tensor::from_slice(&reshaped, (batch, seq_len, self.embed_dim), x.device())
    }

    fn compute_attention_scores(&self, q: &Tensor, k: &Tensor) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("compute_attention_scores", &[q, k])?;
        let q_data = q.to_vec::<f32>()?;
        let k_data = k.to_vec::<f32>()?;
        let shape = q.shape();
        let (batch, heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut scores = vec![0.0f32; batch * heads * seq_len * seq_len];

        for b in 0..batch {
            for h in 0..heads {
                for i in 0..seq_len {
                    for j in 0..seq_len {
                        let mut sum = 0.0f32;
                        for d in 0..head_dim {
                            let q_idx = b * heads * seq_len * head_dim + h * seq_len * head_dim + i * head_dim + d;
                            let k_idx = b * heads * seq_len * head_dim + h * seq_len * head_dim + j * head_dim + d;
                            sum += q_data[q_idx] * k_data[k_idx];
                        }
                        let s_idx = b * heads * seq_len * seq_len + h * seq_len * seq_len + i * seq_len + j;
                        scores[s_idx] = sum * self.scale;
                    }
                }
            }
        }

        Tensor::from_slice(&scores, (batch, heads, seq_len, seq_len), q.device())
    }

    fn apply_mask(&self, scores: &Tensor, mask: &Tensor) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("apply_mask", &[scores, mask])?;
        let s_data = scores.to_vec::<f32>()?;
        let m_data = mask.to_vec::<f32>()?;
        let mut result = s_data.clone();
        let len = result.len();

        for (i, &m) in m_data.iter().enumerate() {
            if m == 0.0 {
                result[i % len] = f32::NEG_INFINITY;
            }
        }

        Tensor::from_slice(&result, scores.shape().to_vec(), scores.device())
    }

    fn softmax_last_dim(&self, x: &Tensor) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("softmax_last_dim", &[x])?;
        let data = x.to_vec::<f32>()?;
        let shape = x.shape();
        let last_dim = shape[shape.len() - 1];
        let outer = data.len() / last_dim;

        let mut result = vec![0.0f32; data.len()];

        for i in 0..outer {
            let start = i * last_dim;
            let end = start + last_dim;
            let slice = &data[start..end];

            let max_val = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_sum: f32 = slice.iter().map(|&v| (v - max_val).exp()).sum();

            for (j, &v) in slice.iter().enumerate() {
                result[start + j] = (v - max_val).exp() / exp_sum;
            }
        }

        Tensor::from_slice(&result, shape.to_vec(), x.device())
    }

    fn apply_attention(&self, weights: &Tensor, v: &Tensor) -> Result<Tensor> {
        ferrum_core::autograd_ops::require_backward("apply_attention", &[weights, v])?;
        let w_data = weights.to_vec::<f32>()?;
        let v_data = v.to_vec::<f32>()?;
        let shape = v.shape();
        let (batch, heads, seq_len, head_dim) = (shape[0], shape[1], shape[2], shape[3]);

        let mut output = vec![0.0f32; batch * heads * seq_len * head_dim];

        for b in 0..batch {
            for h in 0..heads {
                for i in 0..seq_len {
                    for d in 0..head_dim {
                        let mut sum = 0.0f32;
                        for j in 0..seq_len {
                            let w_idx = b * heads * seq_len * seq_len + h * seq_len * seq_len + i * seq_len + j;
                            let v_idx = b * heads * seq_len * head_dim + h * seq_len * head_dim + j * head_dim + d;
                            sum += w_data[w_idx] * v_data[v_idx];
                        }
                        let o_idx = b * heads * seq_len * head_dim + h * seq_len * head_dim + i * head_dim + d;
                        output[o_idx] = sum;
                    }
                }
            }
        }

        Tensor::from_slice(&output, (batch, heads, seq_len, head_dim), v.device())
    }
}

impl Module for MultiHeadAttention {
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        [&mut self.q_proj, &mut self.k_proj, &mut self.v_proj, &mut self.out_proj]
            .into_iter()
            .flat_map(|l| l.tensors_mut())
            .collect()
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_attn(input, input, input, None)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::new();
        params.extend(self.q_proj.parameters());
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.out_proj.parameters());
        params
    }

    fn train(&mut self) { self.training = true; }
    fn eval(&mut self) { self.training = false; }
    fn is_training(&self) -> bool { self.training }
    fn name(&self) -> &str { "MultiHeadAttention" }
}

/// Transformer Encoder Layer.
pub struct TransformerEncoderLayer {
    self_attn: MultiHeadAttention,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
    training: bool,
}

impl TransformerEncoderLayer {
    pub fn new(d_model: usize, nhead: usize, dim_feedforward: usize) -> Self {
        Self {
            self_attn: MultiHeadAttention::new(d_model, nhead),
            linear1: Linear::new(d_model, dim_feedforward),
            linear2: Linear::new(dim_feedforward, d_model),
            norm1: LayerNorm::new(d_model),
            norm2: LayerNorm::new(d_model),
            training: true,
        }
    }
}

impl Module for TransformerEncoderLayer {
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        let mut t = self.self_attn.tensors_mut();
        t.extend(self.linear1.tensors_mut());
        t.extend(self.linear2.tensors_mut());
        t.extend(self.norm1.tensors_mut());
        t.extend(self.norm2.tensors_mut());
        t
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        // Self attention with residual
        let attn_out = self.self_attn.forward(input)?;
        let x = input.add(&attn_out)?;
        let x = self.norm1.forward(&x)?;

        // FFN with residual
        let ff = self.linear1.forward(&x)?;
        let ff = ff.relu()?;
        let ff = self.linear2.forward(&ff)?;
        let x = x.add(&ff)?;
        self.norm2.forward(&x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::new();
        params.extend(self.self_attn.parameters());
        params.extend(self.linear1.parameters());
        params.extend(self.linear2.parameters());
        params.extend(self.norm1.parameters());
        params.extend(self.norm2.parameters());
        params
    }

    fn train(&mut self) { self.training = true; }
    fn eval(&mut self) { self.training = false; }
    fn is_training(&self) -> bool { self.training }
    fn name(&self) -> &str { "TransformerEncoderLayer" }
}

/// Simple Layer Normalization.
pub struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    normalized_shape: usize,
    eps: f32,
}

impl LayerNorm {
    pub fn new(normalized_shape: usize) -> Self {
        Self {
            weight: Tensor::ones([normalized_shape], DType::F32, Device::Cpu).with_requires_grad(true),
            bias: Tensor::zeros([normalized_shape], DType::F32, Device::Cpu).with_requires_grad(true),
            normalized_shape,
            eps: 1e-5,
        }
    }

    /// Size of the normalized (last) dimension.
    pub fn normalized_shape(&self) -> usize {
        self.normalized_shape
    }
}

impl Module for LayerNorm {
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight, &mut self.bias]
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        // Per-row normalization lives in the functional API, which is differentiable.
        crate::norm::layer_norm(input, &self.weight, &self.bias, self.eps as f64)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }

    fn name(&self) -> &str { "LayerNorm" }
}

/// Positional Encoding for transformer.
pub struct PositionalEncoding {
    encoding: Tensor,
    max_len: usize,
    d_model: usize,
}

impl PositionalEncoding {
    pub fn new(d_model: usize, max_len: usize) -> Self {
        let mut pe = vec![0.0f32; max_len * d_model];

        for pos in 0..max_len {
            for i in 0..d_model / 2 {
                let angle = pos as f32 / 10000.0f32.powf(2.0 * i as f32 / d_model as f32);
                pe[pos * d_model + 2 * i] = angle.sin();
                pe[pos * d_model + 2 * i + 1] = angle.cos();
            }
        }

        let encoding = Tensor::from_slice(&pe, (max_len, d_model), Device::Cpu).unwrap();

        Self { encoding, max_len, d_model }
    }
}

impl Module for PositionalEncoding {
    /// The encoding table (a buffer, not a parameter).
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.encoding]
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let shape = input.shape();
        let seq_len = shape[1];
        
        ferrum_core::autograd_ops::require_backward("positional_encoding", &[input])?;
        // Add positional encoding
        let pe_data = self.encoding.to_vec::<f32>()?;
        let input_data = input.to_vec::<f32>()?;
        
        let batch = shape[0];
        let mut result = input_data.clone();

        for b in 0..batch {
            for s in 0..seq_len.min(self.max_len) {
                for d in 0..self.d_model {
                    let idx = b * seq_len * self.d_model + s * self.d_model + d;
                    let pe_idx = s * self.d_model + d;
                    result[idx] += pe_data[pe_idx];
                }
            }
        }

        Tensor::from_slice(&result, shape.to_vec(), input.device())
    }

    fn parameters(&self) -> Vec<Tensor> { vec![] }
    fn name(&self) -> &str { "PositionalEncoding" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_norm() {
        let ln = LayerNorm::new(64);
        let input = Tensor::randn((2, 64), DType::F32, Device::Cpu);
        let output = ln.forward(&input).unwrap();
        assert_eq!(output.shape(), &[2, 64]);
    }
}

#[cfg(test)]
mod silent_grad_tests {
    use super::*;
    use ferrum_autograd::tape::GradientTape;

    #[test]
    fn attention_helpers_error_on_tape() {
        let mha = MultiHeadAttention::new(4, 1);
        let x = Tensor::from_slice(&[0.0f32; 8], [2, 4], Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let err = GradientTape::with_tape(|_| mha.softmax_last_dim(&x))
            .expect_err("softmax_last_dim must not drop gradients silently");
        assert!(err.to_string().contains("softmax_last_dim"), "{err}");
    }
}

// ============================================================================
// Decoder blocks: rotary embeddings, causal self-attention, SwiGLU
// ============================================================================

/// Rotary position embedding (Su et al., 2021) in the "rotate half" layout
/// used by LLaMA and Hugging Face models: for `x` of shape `[..., seq, d]`,
///
/// ```text
/// rope(x) = x * cos + rotate_half(x) * sin,  rotate_half([x1, x2]) = [-x2, x1]
/// ```
///
/// with angle `pos * base^(-2i/d)` for pair `i` (repeated over both halves).
/// `rotate_half` is a product with a constant ±1 matrix, so the whole map is
/// built from differentiable ops.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    dim: usize,
    base: f64,
    /// `[dim, dim]`: `x @ rotate == rotate_half(x)`.
    rotate: Tensor,
}

impl RotaryEmbedding {
    /// `dim` is the per-head size and must be even.
    pub fn new(dim: usize, base: f64) -> Result<Self> {
        if dim % 2 != 0 {
            return Err(ferrum_core::FerrumError::InvalidShape {
                message: format!("RotaryEmbedding needs an even dimension, got {dim}"),
            });
        }
        let half = dim / 2;
        let mut r = vec![0.0f32; dim * dim];
        for j in 0..half {
            r[(j + half) * dim + j] = -1.0; // out[j] = -x[j + half]
            r[j * dim + j + half] = 1.0; // out[j + half] = x[j]
        }
        Ok(Self { dim, base, rotate: Tensor::from_slice(&r, [dim, dim], Device::Cpu)? })
    }

    /// Move the rotation matrix to `device`. `apply` builds its tables on
    /// the input's device, so this only saves the upload per call.
    pub fn to_device(&mut self, device: Device) -> Result<()> {
        self.rotate = crate::module::move_tensor(&self.rotate, device)?;
        Ok(())
    }

    /// `(cos, sin)`, each `[seq_len, dim]`, for positions `0..seq_len`, on the CPU.
    pub fn cos_sin(&self, seq_len: usize) -> Result<(Tensor, Tensor)> {
        self.cos_sin_on(seq_len, Device::Cpu)
    }

    /// `(cos, sin)` as [`Self::cos_sin`], on `device`.
    pub fn cos_sin_on(&self, seq_len: usize, device: Device) -> Result<(Tensor, Tensor)> {
        let half = self.dim / 2;
        let mut cos = Vec::with_capacity(seq_len * self.dim);
        let mut sin = Vec::with_capacity(seq_len * self.dim);
        for pos in 0..seq_len {
            for j in 0..self.dim {
                // Same arithmetic as the usual f32 reference: inv_freq in f32,
                // then an f32 product with the position.
                let inv_freq = (1.0 / self.base.powf((2 * (j % half)) as f64 / self.dim as f64)) as f32;
                let angle = pos as f32 * inv_freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Ok((
            Tensor::from_slice(&cos, [seq_len, self.dim], device)?,
            Tensor::from_slice(&sin, [seq_len, self.dim], device)?,
        ))
    }

    /// Rotate `x` of shape `[..., seq, dim]` by position along `seq`.
    ///
    /// The composed computation, every step its own f32 op (on CUDA, its
    /// own launch). With `half = dim / 2`, for position `t` and index `j`:
    ///
    /// ```text
    /// cos[t][j], sin[t][j]   f32 tables [seq, dim] from cos_sin_on, built on
    ///                        the host each call and uploaded: angle =
    ///                        f32(t) * inv_freq(j % half), both halves equal
    /// rotate                 [dim, dim] constant, one ±1 per column:
    ///                        (x @ rotate)[j] = -x[j + half] for j < half,
    ///                                           x[j - half] for j >= half
    /// a = x * cos            elementwise, cos broadcast over leading dims
    /// r = x @ rotate         matmul; each r[j] is a dot product over all
    ///                        dim entries of x, so it is exactly ±x[partner]
    ///                        for finite x (the other terms are ±0), and
    ///                        NaN for every j of a row holding an inf or NaN
    /// b = r * sin            elementwise
    /// y = a + b              elementwise; y is a new contiguous tensor
    /// ```
    ///
    /// Backward (rotate and the tables get no gradient): `dx = dy * cos +
    /// (dy * sin) @ rotate^T`, where `(v @ rotate^T)[j] = v[j + half]` for
    /// `j < half` and `-v[j - half]` for `j >= half`; the two contributions
    /// to dx are added by the autograd accumulation.
    ///
    /// Call site (`CausalSelfAttention::forward`): `x` is `split_heads` of a
    /// `[b, t, d_model]` projection, i.e. a permuted view `[b, heads, t,
    /// head_dim]` with strides `[t * d_model, head_dim, d_model, 1]` (for
    /// the language model, t = 128, d_model = 128, head_dim = 32: strides
    /// `[16384, 32, 128, 1]`), not contiguous. It is called for q and for k.
    ///
    /// Launches per call of the composed ops on CUDA, from the b9b profile
    /// at batch 256 (5 layers, so 10 calls; launch groups inside the
    /// attention scope) and the gpu_smoke rope-scope check: forward one
    /// `mul_nd` (`x * cos`, x strided, cos broadcast), several cuBLAS
    /// `gemm_batched` calls for `x @ rotate` on the strided x (4 per call in
    /// the language model, [256, 4, 128, 32]: one per head, batched over
    /// the 256; 3 for a [3, 4, 5, 32] input), one `mul_row` (`r * sin`) and
    /// one `add_flat`; backward two elementwise products (`dy * cos`, `dy *
    /// sin`; `mul_nd` or `mul_row` depending on the layout of dy), one
    /// cuBLAS `gemm` (`@ rotate^T` on the contiguous product) and two
    /// `add_flat`.
    ///
    /// On CUDA, an F32 `x` of rank 2 to 4 (any strides) runs instead the
    /// fused kernels (`Tensor::cuda_rope`): one launch forward, one
    /// backward, the same f32 operations in the same order, reading `x`
    /// through its strides. That is bitwise the composed result for finite
    /// inputs, up to the sign of a zero. For an inf or NaN in `x` it differs:
    /// the composed matmul spreads NaN (inf * 0) over the whole row, the
    /// fused kernel only touches the elements whose formula reads it.
    /// `FERRUM_ROPE_COMPOSED=1` turns the fused kernels off for the whole
    /// process (read once); [`Self::apply_composed`] always composes.
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let shape = self.check_input(x)?;
        let (cos, sin) = self.cos_sin_on(shape[shape.len() - 2], x.device())?;
        if !rope_composed_forced() && x.cuda_rope_supported(&cos, &sin) {
            let y = x.cuda_rope(&cos, &sin, false)?;
            return ferrum_core::autograd_ops::record_rope(x, &cos, &sin, y);
        }
        self.composed(x, &cos, &sin)
    }

    /// [`Self::apply`] always from the composed ops, on any device.
    pub fn apply_composed(&self, x: &Tensor) -> Result<Tensor> {
        let shape = self.check_input(x)?;
        let (cos, sin) = self.cos_sin_on(shape[shape.len() - 2], x.device())?;
        self.composed(x, &cos, &sin)
    }

    fn check_input(&self, x: &Tensor) -> Result<Vec<usize>> {
        let shape = x.shape().to_vec();
        if shape.len() < 2 || shape[shape.len() - 1] != self.dim {
            return Err(ferrum_core::FerrumError::InvalidShape {
                message: format!("RotaryEmbedding({}) got input of shape {shape:?}", self.dim),
            });
        }
        Ok(shape)
    }

    fn composed(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        // cos, sin and the rotation are constants, on x's device (on the CPU
        // they were a device mismatch for a GPU `x`).
        let rotate = self.rotate.to_device(x.device())?;
        x.mul(cos)?.add(&x.matmul(&rotate)?.mul(sin)?)
    }
}

/// `FERRUM_ROPE_COMPOSED=1`: no fused RoPE kernels in this process.
fn rope_composed_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRUM_ROPE_COMPOSED").as_deref() == Ok("1"))
}

/// `softmax(x * scale + mask)` over the last axis of `x`: the attention
/// weights from raw scores `x` (e.g. `[b, heads, t, t]`) with an additive
/// `mask` (e.g. [`causal_mask_on`], `[t, t]`, broadcast over the leading
/// dims) or none.
///
/// Composed (any device and dtype): `x.mul_scalar(scale)`, then `add(mask)`
/// (broadcast), then [`crate::activation::softmax`] on the last axis; each
/// step is its own f32 op and the backward is softmax_backward, then the
/// multiply by `scale` (see the comment in `CausalSelfAttention::forward`).
///
/// On CUDA, F32 `x` with no mask or a contiguous F32 mask of shape equal to
/// the last two dims of `x` runs instead one fused kernel forward and one
/// backward (`Tensor::cuda_attn_softmax`): the same f32 operations in the
/// same order (the product and the sum rounded on their own, the
/// reductions of the softmax kernel), so the result is meant to be the
/// composed one bit for bit, inf and NaN included (gpu_smoke checks this
/// on the GPU). A strided `x` is made contiguous first. Other masks
/// (other shapes, strided, other dtypes) and the CPU take the composed ops. `FERRUM_ATTN_SOFTMAX_COMPOSED=1` turns the fused
/// kernels off for the whole process (read once);
/// [`attn_softmax_composed`] always composes.
///
/// `scale` is f64 and rounded to f32 as `mul_scalar` rounds it. The mask
/// gets no gradient and must not require grad (an error on every path, so
/// a model does not train differently on the CPU and the GPU). When `x`
/// does not require grad, nothing is recorded.
pub fn attn_softmax(x: &Tensor, scale: f64, mask: Option<&Tensor>) -> Result<Tensor> {
    check_attn_mask(mask)?;
    if !attn_softmax_composed_forced() && x.cuda_attn_softmax_supported(mask) {
        let y = x.cuda_attn_softmax(scale, mask)?;
        return ferrum_core::autograd_ops::record_attn_softmax(x, mask, scale, y);
    }
    composed_attn_softmax(x, scale, mask)
}

/// [`attn_softmax`] always from the composed ops (`mul_scalar`, `add`,
/// `softmax`), on any device.
pub fn attn_softmax_composed(x: &Tensor, scale: f64, mask: Option<&Tensor>) -> Result<Tensor> {
    check_attn_mask(mask)?;
    composed_attn_softmax(x, scale, mask)
}

fn check_attn_mask(mask: Option<&Tensor>) -> Result<()> {
    if mask.is_some_and(|m| m.requires_grad()) {
        return Err(ferrum_core::FerrumError::InvalidShape {
            message: "attn_softmax: the mask gets no gradient; it must not require grad".into(),
        });
    }
    Ok(())
}

fn composed_attn_softmax(x: &Tensor, scale: f64, mask: Option<&Tensor>) -> Result<Tensor> {
    let scaled = x.mul_scalar(scale)?;
    let masked = match mask {
        Some(m) => scaled.add(m)?,
        None => scaled,
    };
    crate::activation::softmax(&masked, -1)
}

/// `FERRUM_ATTN_SOFTMAX_COMPOSED=1`: no fused attention softmax kernels in
/// this process.
fn attn_softmax_composed_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRUM_ATTN_SOFTMAX_COMPOSED").as_deref() == Ok("1"))
}

/// `[seq, seq]` additive causal mask: 0 on and below the diagonal, `-inf`
/// above it, so position `t` attends to positions `0..=t`. On the CPU.
pub fn causal_mask(seq_len: usize) -> Result<Tensor> {
    causal_mask_on(seq_len, Device::Cpu)
}

/// [`causal_mask`] on `device`.
pub fn causal_mask_on(seq_len: usize, device: Device) -> Result<Tensor> {
    let mut m = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in i + 1..seq_len {
            m[i * seq_len + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_slice(&m, [seq_len, seq_len], device)
}

/// Multi-head causal self-attention with rotary position embeddings, no
/// biases (LLaMA style). Input and output are `[batch, seq, d_model]`.
///
/// Built from differentiable ops (batched matmul, softmax), so it trains.
pub struct CausalSelfAttention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    num_heads: usize,
    head_dim: usize,
    rope: RotaryEmbedding,
}

impl CausalSelfAttention {
    pub fn new(d_model: usize, num_heads: usize) -> Result<Self> {
        let lin = || Linear::with_bias(d_model, d_model, false);
        Self::from_linears(lin(), lin(), lin(), lin(), num_heads)
    }

    /// Use existing projections (each `[d_model, d_model]`, no bias).
    pub fn from_linears(wq: Linear, wk: Linear, wv: Linear, wo: Linear, num_heads: usize) -> Result<Self> {
        let d_model = wq.in_features();
        if num_heads == 0 || d_model % num_heads != 0 {
            return Err(ferrum_core::FerrumError::InvalidShape {
                message: format!("d_model {d_model} is not divisible by {num_heads} heads"),
            });
        }
        let head_dim = d_model / num_heads;
        Ok(Self { wq, wk, wv, wo, num_heads, head_dim, rope: RotaryEmbedding::new(head_dim, 10000.0)? })
    }

    /// `[b, t, d]` -> `[b, heads, t, head_dim]`.
    fn split_heads(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape();
        x.reshape(vec![s[0], s[1], self.num_heads, self.head_dim])?.permute(&[0, 2, 1, 3])
    }
}

impl Module for CausalSelfAttention {
    /// The four projections and the RoPE rotation matrix (a buffer).
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        let mut t: Vec<&mut Tensor> = [&mut self.wq, &mut self.wk, &mut self.wv, &mut self.wo]
            .into_iter()
            .flat_map(|l| l.tensors_mut())
            .collect();
        t.push(&mut self.rope.rotate);
        t
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.shape().to_vec();
        if s.len() != 3 {
            return Err(ferrum_core::FerrumError::InvalidShape {
                message: format!("CausalSelfAttention expects [batch, seq, d_model], got {s:?}"),
            });
        }
        let (b, t, d) = (s[0], s[1], s[2]);
        let q = self.rope.apply(&self.split_heads(&self.wq.forward(x)?)?)?;
        let k = self.rope.apply(&self.split_heads(&self.wk.forward(x)?)?)?;
        let v = self.split_heads(&self.wv.forward(x)?)?;

        // Attention scores, the composed computation. Each step is its own
        // f32 op (on CUDA, its own launch), in this order:
        //
        //   raw     = q @ k^T              cuBLAS gemm_batched; a new
        //                                  contiguous [b, heads, t, t]
        //   scaled  = raw * scale          mul_scalar (scalar_kernel, op 2):
        //                                  one f32 multiply per element
        //   masked  = scaled + mask        add, mask [t, t] broadcast over
        //                                  [b, heads] (add_row kernel): one
        //                                  f32 add per element
        //   weights = softmax(masked, -1)  last axis (softmax_rows_warp_kernel
        //                                  for rows up to 1024, block kernel
        //                                  above): per row m = max_j x[j],
        //                                  s = sum_j exp(x[j] - m) (warp or
        //                                  block reduction), y[j] =
        //                                  exp(x[j] - m) / s
        //
        // scale = 1.0 / sqrt(head_dim), computed in f64 and passed to
        // mul_scalar as f64, which rounds it to f32 (`scalar as f32`, on the
        // CPU and on CUDA). For the language model, head_dim = 32: scale =
        // 0.17677669529663687 (f64) -> 0.17677669 (f32 bits 0x3e3504f3).
        //
        // mask = causal_mask_on(t, device): F32 [t, t], contiguous, filled
        // on the host on every forward and uploaded (an H2D copy, no
        // launch): 0.0 on and below the diagonal (j <= i), -inf above. It is
        // a new leaf that does not require grad.
        //
        // Backward, in reverse order (autograd): softmax_backward, on CUDA
        // the last-axis kernel, g_m[j] = (dy[j] - dot) * y[j] with dot =
        // sum_j dy[j] * y[j] per row and y the saved softmax output;
        // add_backward hands g_m to `scaled` unchanged (same shape, no
        // reduction, no launch) and computes nothing for the mask (it does
        // not require grad); scale_backward multiplies by the same scalar,
        // g_raw = g_m * f32(scale) (mul_scalar, its own launch). So
        // d(raw) = mul_scalar(softmax_backward(y, dy), scale), each step
        // rounded to f32, and the mask gets no gradient.
        //
        // Launches per layer on CUDA (b9 launch groups, b10 --launch-top
        // 100, attention scope): forward mul_scalar, add_row, softmax;
        // backward softmax_backward, mul_scalar.
        //
        // attn_softmax runs these steps as one fused launch forward
        // (attn_softmax) and one backward (attn_softmax_backward) on CUDA,
        // the same f32 operations in the same order; the composed ops stay
        // for the CPU and with FERRUM_ATTN_SOFTMAX_COMPOSED=1.
        let raw = q.matmul(&k.transpose(-1, -2)?)?;
        let mask = causal_mask_on(t, x.device())?;
        let weights = attn_softmax(&raw, 1.0 / (self.head_dim as f64).sqrt(), Some(&mask))?;
        let heads = weights.matmul(&v)?; // [b, heads, t, head_dim]
        let merged = heads.permute(&[0, 2, 1, 3])?.reshape(vec![b, t, d])?;
        self.wo.forward(&merged)
    }

    fn parameters(&self) -> Vec<Tensor> {
        [&self.wq, &self.wk, &self.wv, &self.wo].iter().flat_map(|l| l.parameters()).collect()
    }

    fn name(&self) -> &str {
        "CausalSelfAttention"
    }
}

/// SwiGLU feed-forward block (Shazeer, 2020):
/// `w_down(silu(w_gate(x)) * w_up(x))`, no biases.
pub struct SwiGLU {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
}

impl SwiGLU {
    pub fn new(d_model: usize, hidden: usize) -> Self {
        Self {
            w_gate: Linear::with_bias(d_model, hidden, false),
            w_up: Linear::with_bias(d_model, hidden, false),
            w_down: Linear::with_bias(hidden, d_model, false),
        }
    }
}

impl Module for SwiGLU {
    fn tensors_mut(&mut self) -> Vec<&mut Tensor> {
        [&mut self.w_gate, &mut self.w_up, &mut self.w_down]
            .into_iter()
            .flat_map(|l| l.tensors_mut())
            .collect()
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = crate::activation::silu(&self.w_gate.forward(x)?)?;
        self.w_down.forward(&gate.mul(&self.w_up.forward(x)?)?)
    }

    fn parameters(&self) -> Vec<Tensor> {
        [&self.w_gate, &self.w_up, &self.w_down].iter().flat_map(|l| l.parameters()).collect()
    }

    fn name(&self) -> &str {
        "SwiGLU"
    }
}
