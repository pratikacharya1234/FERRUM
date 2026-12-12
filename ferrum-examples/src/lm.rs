//! A small decoder-only language model and everything needed to train it on a
//! text file: seeded initialization, AdamW with gradient clipping and
//! a warmup-cosine schedule, random training windows, a fixed validation set,
//! checkpoints that resume bit-for-bit, and sampling.
//!
//! The architecture, initialization, data order and schedule are reproduced
//! exactly by `examples/train_shakespeare.py` (PyTorch), so the two loss curves
//! can be compared step by step.
//!
//! Runs on the CPU or on a CUDA device ([`Trainer::new_on`]): parameters,
//! activations, gradients and the AdamW moments then all stay on the GPU;
//! per step the host reads back only the loss and the gradient norm.
//!
//! Model (LLaMA-style, no biases): token embedding, `n_layers` pre-norm blocks
//! `x += attn(rms_norm(x)); x += swiglu(rms_norm(x))` with causal multi-head
//! attention and rotary embeddings, a final RMSNorm and an untied LM head.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use ferrum::autograd::tape::GradientTape;
use ferrum::core::autograd_ops::no_grad;
use ferrum::core::gpu;
use ferrum::core::{AutogradTensor, Device, FerrumError, Result, Tensor};
use ferrum::data::text::{CharTokenizer, SplitMix64, Tokenizer, WindowSampler};
use ferrum::nn::module::{move_tensor, parameters_device};
use ferrum::nn::{activation, embedding::Embedding, loss, CausalSelfAttention, Linear, Module, RMSNorm, SwiGLU};
use ferrum::optim::{AdamConfig, AdamState, AdamW, Optimizer, WarmupCosineLR};
use ferrum::serialize::{load_checkpoint, save_checkpoint, Checkpoint};

const NORM_EPS: f64 = 1e-5;
const INIT_STD: f64 = 0.02;

/// Model shape and training hyperparameters. Every field is stored in the
/// checkpoint and checked on resume.
#[derive(Debug, Clone, PartialEq)]
pub struct LmConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub hidden: usize,
    pub seq_len: usize,
    /// Windows per micro-batch: what one forward and backward holds in memory.
    pub batch: usize,
    /// Micro-batches per optimizer step, their gradients averaged; 1 for none.
    pub grad_accum: usize,
    pub lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub grad_clip: f64,
    /// Seeds the parameter initialization.
    pub init_seed: u64,
    /// Seeds the training-window sampler.
    pub data_seed: u64,
}

impl LmConfig {
    fn to_scalars(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("cfg.vocab", self.vocab as u64),
            ("cfg.d_model", self.d_model as u64),
            ("cfg.n_layers", self.n_layers as u64),
            ("cfg.n_heads", self.n_heads as u64),
            ("cfg.hidden", self.hidden as u64),
            ("cfg.seq_len", self.seq_len as u64),
            ("cfg.batch", self.batch as u64),
            ("cfg.grad_accum", self.grad_accum as u64),
            ("cfg.lr", self.lr.to_bits()),
            ("cfg.min_lr", self.min_lr.to_bits()),
            ("cfg.warmup_steps", self.warmup_steps as u64),
            ("cfg.total_steps", self.total_steps as u64),
            ("cfg.weight_decay", self.weight_decay.to_bits()),
            ("cfg.beta1", self.beta1.to_bits()),
            ("cfg.beta2", self.beta2.to_bits()),
            ("cfg.grad_clip", self.grad_clip.to_bits()),
            ("cfg.init_seed", self.init_seed),
            ("cfg.data_seed", self.data_seed),
        ]
    }
}

/// Parameter names in a fixed order (initialization, optimizer and checkpoint
/// all use it).
pub fn param_names(n_layers: usize) -> Vec<String> {
    let mut names = vec!["emb".to_string()];
    for l in 0..n_layers {
        names.push(format!("l{l}_norm1"));
        for w in ["wq", "wk", "wv", "wo"] {
            names.push(format!("l{l}_{w}"));
        }
        names.push(format!("l{l}_norm2"));
        for w in ["w_gate", "w_up", "w_down"] {
            names.push(format!("l{l}_{w}"));
        }
    }
    names.push("norm_f".into());
    names.push("head".into());
    names
}

fn param_shape(cfg: &LmConfig, name: &str) -> Vec<usize> {
    let (d, h) = (cfg.d_model, cfg.hidden);
    let w = name.rsplit_once('_').map(|(_, w)| w).unwrap_or(name);
    match name {
        "emb" => vec![cfg.vocab, d],
        "head" => vec![d, cfg.vocab],
        "norm_f" => vec![d],
        _ if name.ends_with("norm1") || name.ends_with("norm2") => vec![d],
        _ if name.ends_with("w_gate") || name.ends_with("w_up") => vec![d, h],
        _ if name.ends_with("w_down") => vec![h, d],
        _ if matches!(w, "wq" | "wk" | "wv" | "wo") => vec![d, d],
        _ => unreachable!("unknown parameter {name}"),
    }
}

/// Standard normal from two uniforms (Box-Muller, cosine branch only).
pub fn normal(rng: &mut SplitMix64) -> f64 {
    let u1 = rng.next_f64();
    let u2 = rng.next_f64();
    (-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Seeded initial parameters: norm weights 1; every other weight N(0, 0.02),
/// with the residual projections (`wo`, `w_down`) scaled by `1/sqrt(2 n_layers)`.
/// Values are drawn in `param_names` order, row-major, from one SplitMix64.
pub fn init_params(cfg: &LmConfig) -> Result<BTreeMap<String, Tensor>> {
    let mut rng = SplitMix64::new(cfg.init_seed);
    let mut out = BTreeMap::new();
    for name in param_names(cfg.n_layers) {
        let shape = param_shape(cfg, &name);
        let n: usize = shape.iter().product();
        let values: Vec<f32> = if name.contains("norm") {
            vec![1.0; n]
        } else {
            let std = if name.ends_with("wo") || name.ends_with("w_down") {
                INIT_STD / ((2 * cfg.n_layers) as f64).sqrt()
            } else {
                INIT_STD
            };
            (0..n).map(|_| (normal(&mut rng) * std) as f32).collect()
        };
        out.insert(name, Tensor::from_slice(&values, shape, Device::Cpu)?.with_requires_grad(true));
    }
    Ok(out)
}

struct Block {
    norm1: RMSNorm,
    attn: CausalSelfAttention,
    norm2: RMSNorm,
    mlp: SwiGLU,
}

pub struct TinyLm {
    params: Vec<(String, Tensor)>,
    emb: Embedding,
    blocks: Vec<Block>,
    norm_f: RMSNorm,
    head: Linear,
}

impl TinyLm {
    /// Wires the given tensors (shared, not copied) into the model. Each must
    /// have the shape the config implies.
    pub fn from_params(cfg: &LmConfig, p: &BTreeMap<String, Tensor>) -> Result<Self> {
        let names = param_names(cfg.n_layers);
        for n in &names {
            let want = param_shape(cfg, n);
            let got = p.get(n).ok_or_else(|| FerrumError::InvalidShape { message: format!("missing parameter {n}") })?;
            if got.shape() != want.as_slice() {
                return Err(FerrumError::InvalidShape {
                    message: format!("parameter {n}: shape {:?}, config needs {want:?}", got.shape()),
                });
            }
        }
        let device = parameters_device("TinyLm", &names.iter().map(|n| p[n].clone()).collect::<Vec<_>>())?
            .unwrap_or(Device::Cpu);
        let lin = |name: &str| Linear::from_weights(p[name].clone(), None);
        let blocks = (0..cfg.n_layers)
            .map(|l| -> Result<Block> {
                let n = |w: &str| format!("l{l}_{w}");
                let mut attn = CausalSelfAttention::from_linears(
                    lin(&n("wq"))?,
                    lin(&n("wk"))?,
                    lin(&n("wv"))?,
                    lin(&n("wo"))?,
                    cfg.n_heads,
                )?;
                // The projections already are on `device` (no-op); this moves
                // the RoPE rotation buffer, which is otherwise uploaded on
                // every forward.
                attn.to_device(device)?;
                Ok(Block {
                    norm1: RMSNorm::from_weight(p[&n("norm1")].clone(), NORM_EPS),
                    attn,
                    norm2: RMSNorm::from_weight(p[&n("norm2")].clone(), NORM_EPS),
                    mlp: SwiGLU { w_gate: lin(&n("w_gate"))?, w_up: lin(&n("w_up"))?, w_down: lin(&n("w_down"))? },
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            params: names.iter().map(|n| (n.clone(), p[n].clone())).collect(),
            emb: Embedding::from_pretrained(p["emb"].clone(), false)?,
            blocks,
            norm_f: RMSNorm::from_weight(p["norm_f"].clone(), NORM_EPS),
            head: lin("head")?,
        })
    }

    /// tokens `[batch, seq]` (I64) -> logits `[batch, seq, vocab]`.
    ///
    /// Each part runs in a `gpu::layer_scope` named after its layer type, so
    /// `gpu_profile` can attribute GPU calls to it (forward and backward).
    pub fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        let scoped = |layer: &'static str, f: &dyn Fn() -> Result<Tensor>| {
            let _s = gpu::layer_scope(layer);
            f()
        };
        let mut x = scoped("embedding", &|| self.emb.forward(tokens))?;
        for b in &self.blocks {
            let h = scoped("rmsnorm", &|| b.norm1.forward(&x))?;
            let h = scoped("attention", &|| b.attn.forward(&h))?;
            x = scoped("residual", &|| x.add(&h))?;
            let h = scoped("rmsnorm", &|| b.norm2.forward(&x))?;
            let h = scoped("swiglu", &|| b.mlp.forward(&h))?;
            x = scoped("residual", &|| x.add(&h))?;
        }
        let h = scoped("rmsnorm", &|| self.norm_f.forward(&x))?;
        scoped("lm_head", &|| self.head.forward(&h))
    }

    /// Parameters in `param_names` order.
    pub fn parameters(&self) -> Vec<Tensor> {
        self.params.iter().map(|(_, t)| t.clone()).collect()
    }

    pub fn named_parameters(&self) -> &[(String, Tensor)] {
        &self.params
    }

    pub fn num_params(&self) -> usize {
        self.params.iter().map(|(_, t)| t.numel()).sum()
    }

    /// The device every parameter is on (an error if they are split).
    pub fn device(&self) -> Result<Device> {
        Ok(parameters_device("TinyLm", &self.parameters())?.unwrap_or(Device::Cpu))
    }
}

/// Mean cross-entropy of `logits [b, t, v]` against `targets [b, t]` (I64).
pub fn lm_loss(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let _s = gpu::layer_scope("cross_entropy");
    let s = logits.shape().to_vec();
    let (rows, v) = (s[0] * s[1], s[2]);
    let mut onehot = vec![0.0f32; rows * v];
    for (r, &t) in targets.to_vec::<i64>()?.iter().enumerate() {
        onehot[r * v + t as usize] = 1.0;
    }
    let onehot = Tensor::from_slice(&onehot, vec![rows, v], logits.device())?;
    loss::cross_entropy_loss(&activation::log_softmax(&logits.reshape(vec![rows, v])?, -1)?, &onehot)
}

#[derive(Debug, Clone, Copy)]
pub struct StepStats {
    /// 1-based number of the step just taken.
    pub step: usize,
    pub loss: f64,
    pub lr: f64,
    /// Global gradient norm before clipping.
    pub grad_norm: f64,
    /// `batch * grad_accum * seq_len` divided by the wall time of forward, backward, clip
    /// and update (data sampling included, logging excluded).
    pub tokens_per_sec: f64,
}

/// `x` as a JSON number with `fmt`, or `null` when it is NaN or infinite
/// (Rust would write `NaN` / `inf`, which are not JSON).
fn json_num(x: f64, fmt: impl Fn(f64) -> String) -> String {
    if x.is_finite() {
        fmt(x)
    } else {
        "null".to_string()
    }
}

/// One `metrics.jsonl` line (no newline) for a training step:
/// `{"step","loss","lr","grad_norm","tokens_per_sec","elapsed_s"}`.
pub fn metrics_step_line(s: &StepStats, elapsed_s: f64) -> String {
    format!(
        r#"{{"step":{},"loss":{},"lr":{},"grad_norm":{},"tokens_per_sec":{},"elapsed_s":{}}}"#,
        s.step,
        json_num(s.loss, |x| format!("{x:.6}")),
        json_num(s.lr, |x| format!("{x:.6e}")),
        json_num(s.grad_norm, |x| format!("{x:.4}")),
        json_num(s.tokens_per_sec, |x| format!("{x:.1}")),
        json_num(elapsed_s, |x| format!("{x:.2}")),
    )
}

/// One `metrics.jsonl` line (no newline) for an evaluation after `step`
/// steps: `{"step","val_loss","train_eval_loss"}`.
pub fn metrics_eval_line(step: usize, val_loss: f64, train_eval_loss: f64) -> String {
    format!(
        r#"{{"step":{step},"val_loss":{},"train_eval_loss":{}}}"#,
        json_num(val_loss, |x| format!("{x:.6}")),
        json_num(train_eval_loss, |x| format!("{x:.6}")),
    )
}

pub struct Trainer {
    pub cfg: LmConfig,
    pub model: TinyLm,
    opt: AdamW,
    sched: WarmupCosineLR,
    sampler: WindowSampler,
    /// Steps taken so far.
    pub step: usize,
}

impl Trainer {
    /// Fresh run on the CPU: parameters from `cfg.init_seed`, windows from
    /// `cfg.data_seed`.
    pub fn new(cfg: LmConfig, train_tokens: &[u32]) -> Result<Self> {
        Self::new_on(cfg, train_tokens, Device::Cpu)
    }

    /// Fresh run on `device`. The parameters are drawn on the host (so a CPU
    /// and a GPU run start from the same weights) and then moved.
    pub fn new_on(cfg: LmConfig, train_tokens: &[u32], device: Device) -> Result<Self> {
        let params = init_params(&cfg)?;
        Self::assemble(cfg, train_tokens, &params, device)
    }

    fn assemble(
        cfg: LmConfig,
        train_tokens: &[u32],
        params: &BTreeMap<String, Tensor>,
        device: Device,
    ) -> Result<Self> {
        if cfg.grad_accum == 0 {
            return Err(FerrumError::InvalidShape { message: "grad_accum must be at least 1".into() });
        }
        let params = params
            .iter()
            .map(|(n, t)| Ok((n.clone(), move_tensor(t, device)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let model = TinyLm::from_params(&cfg, &params)?;
        let opt = AdamW::new(
            model.parameters(),
            AdamConfig::new(cfg.lr).with_betas(cfg.beta1, cfg.beta2).with_eps(1e-8).with_weight_decay(cfg.weight_decay),
        );
        let sched = WarmupCosineLR::new(cfg.lr, cfg.warmup_steps, cfg.total_steps, cfg.min_lr);
        let sampler = WindowSampler::new(train_tokens, cfg.batch, cfg.seq_len, cfg.data_seed)?;
        Ok(Self { cfg, model, opt, sched, sampler, step: 0 })
    }

    /// The device the model trains on.
    pub fn device(&self) -> Result<Device> {
        self.model.device()
    }

    pub fn train_step(&mut self) -> Result<StepStats> {
        let start = Instant::now();
        let lr = self.sched.lr_at(self.step);
        // Token ids stay on the host: the embedding checks and uploads them,
        // and the loss builds its one-hot targets from them.
        let accum = self.cfg.grad_accum;
        // Phases and layers for gpu_profile's per-op attribution; the
        // backward pass takes each op's layer from the autograd graph.
        {
            let _p = gpu::phase_scope("optimizer");
            let _l = gpu::layer_scope("adamw");
            self.opt.zero_grad();
        }
        // Each micro-batch frees its graph before the next one's forward; the
        // gradients add up in the parameters' `.grad()`.
        let mut loss = 0.0;
        for _ in 0..accum {
            let (x, y) = self.sampler.next_batch()?;
            let model = &self.model;
            loss += GradientTape::with_tape(|_| -> Result<f64> {
                let l = {
                    let _p = gpu::phase_scope("forward");
                    lm_loss(&model.forward(&x)?, &y)?
                };
                let _p = gpu::phase_scope("backward");
                // The seed gradient of the loss; every node sets its own layer.
                let _l = gpu::layer_scope("cross_entropy");
                if accum == 1 {
                    l.backward()?;
                } else {
                    l.mul_scalar(1.0 / accum as f64)?.backward()?;
                }
                l.item()
            })?;
        }
        let loss = loss / accum as f64;
        let _p = gpu::phase_scope("optimizer");
        // Diagnostic (FERRUM_DUMP_GRADS=file): the first step's gradients,
        // before clipping, as raw f32 in parameter order.
        if self.step == 0 {
            if let Ok(path) = std::env::var("FERRUM_DUMP_GRADS") {
                let mut f = std::io::BufWriter::new(std::fs::File::create(path).expect("dump"));
                for (n, p) in self.model.named_parameters() {
                    let v = p.grad().expect("gradient").to_vec::<f32>()?;
                    eprintln!("GRADDUMP {n} {}", v.len());
                    for x in v {
                        std::io::Write::write_all(&mut f, &x.to_le_bytes()).expect("dump");
                    }
                }
            }
        }
        let grad_norm = {
            let _l = gpu::layer_scope("clip_grad");
            self.opt.clip_grad_norm_(self.cfg.grad_clip)?
        };
        let _l = gpu::layer_scope("adamw");
        self.opt.set_learning_rate(lr);
        self.opt.step()?;
        self.step += 1;
        self.sched.set_step(self.step);
        let secs = start.elapsed().as_secs_f64();
        Ok(StepStats {
            step: self.step,
            loss,
            lr,
            grad_norm,
            tokens_per_sec: (self.cfg.batch * accum * self.cfg.seq_len) as f64 / secs,
        })
    }

    /// Mean loss over `n_batches` windows of `tokens`, drawn from a sampler
    /// seeded with `seed` (the same windows every call).
    pub fn evaluate(&self, tokens: &[u32], n_batches: usize, seed: u64) -> Result<f64> {
        let mut sampler = WindowSampler::new(tokens, self.cfg.batch, self.cfg.seq_len, seed)?;
        no_grad(|| {
            let mut total = 0.0;
            for _ in 0..n_batches {
                let (x, y) = sampler.next_batch()?;
                total += lm_loss(&self.model.forward(&x)?, &y)?.item()?;
            }
            Ok(total / n_batches as f64)
        })
    }

    /// Everything needed to continue: weights, AdamW moments and step count,
    /// the run's step, the sampler's generator state, the config, and the
    /// tokenizer's vocabulary.
    pub fn checkpoint(&self, tokenizer: &CharTokenizer) -> Result<Checkpoint> {
        let mut ck = Checkpoint::new();
        let state = self.opt.state();
        for (i, (name, t)) in self.model.named_parameters().iter().enumerate() {
            ck.tensors.insert(format!("param.{name}"), t.clone());
            if let Some(m) = &state.m[i] {
                ck.tensors.insert(format!("adam_m.{name}"), m.clone());
            }
            if let Some(v) = &state.v[i] {
                ck.tensors.insert(format!("adam_v.{name}"), v.clone());
            }
        }
        let chars: Vec<i64> = tokenizer.chars().iter().map(|&c| c as i64).collect();
        ck.tensors.insert("tokenizer.chars".into(), Tensor::from_slice(&chars, vec![chars.len()], Device::Cpu)?);
        ck.scalars.insert("step".into(), self.step as u64);
        ck.scalars.insert("adam_step".into(), state.step);
        ck.scalars.insert("data_rng".into(), self.sampler.rng_state());
        for (k, v) in self.cfg.to_scalars() {
            ck.scalars.insert(k.into(), v);
        }
        Ok(ck)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P, tokenizer: &CharTokenizer) -> Result<()> {
        save_checkpoint(&self.checkpoint(tokenizer)?, path)
    }

    /// Continue a run from `path` on the CPU. `cfg` must equal the saved
    /// config and `tokenizer` the saved vocabulary, so the data and schedule
    /// are the same as in the run that wrote it.
    pub fn resume<P: AsRef<Path>>(cfg: LmConfig, train_tokens: &[u32], tokenizer: &CharTokenizer, path: P) -> Result<Self> {
        Self::resume_on(cfg, train_tokens, tokenizer, path, Device::Cpu)
    }

    /// [`Trainer::resume`] on `device`. The checkpoint may come from a run on
    /// any device: parameters are moved to `device`, and `AdamW::load_state`
    /// moves the moments next to them.
    pub fn resume_on<P: AsRef<Path>>(
        cfg: LmConfig,
        train_tokens: &[u32],
        tokenizer: &CharTokenizer,
        path: P,
        device: Device,
    ) -> Result<Self> {
        let ck = load_checkpoint(path)?;
        for (k, v) in cfg.to_scalars() {
            // Checkpoints from before gradient accumulation do not name it.
            let saved = if k == "cfg.grad_accum" { ck.scalars.get(k).copied().unwrap_or(1) } else { ck.scalar(k)? };
            if saved != v {
                return Err(FerrumError::SerializationError {
                    message: format!("checkpoint {k} = {saved}, this run has {v}"),
                });
            }
        }
        let chars: Vec<i64> = ck.tensor("tokenizer.chars")?.to_vec::<i64>()?;
        let mine: Vec<i64> = tokenizer.chars().iter().map(|&c| c as i64).collect();
        if chars != mine {
            return Err(FerrumError::SerializationError { message: "checkpoint tokenizer vocabulary differs".into() });
        }
        let names = param_names(cfg.n_layers);
        let mut params = BTreeMap::new();
        for n in &names {
            params.insert(n.clone(), ck.tensor(&format!("param.{n}"))?.clone().with_requires_grad(true));
        }
        let mut t = Self::assemble(cfg, train_tokens, &params, device)?;
        let moment = |kind: &str, n: &str| ck.tensors.get(&format!("{kind}.{n}")).cloned();
        t.opt.load_state(AdamState {
            step: ck.scalar("adam_step")?,
            m: names.iter().map(|n| moment("adam_m", n)).collect(),
            v: names.iter().map(|n| moment("adam_v", n)).collect(),
        })?;
        t.step = ck.scalar("step")? as usize;
        t.sched.set_step(t.step);
        t.sampler.set_rng_state(ck.scalar("data_rng")?);
        Ok(t)
    }
}

/// Generate `n` tokens after `prompt`, sampling from `softmax(logits / temperature)`
/// with a SplitMix64 seeded by `seed`. The context is cut to the last
/// `seq_len` tokens.
pub fn sample(
    model: &TinyLm,
    tokenizer: &dyn Tokenizer,
    seq_len: usize,
    prompt: &str,
    n: usize,
    temperature: f64,
    seed: u64,
) -> Result<String> {
    let mut rng = SplitMix64::new(seed);
    let mut ids = tokenizer.encode(prompt)?;
    let start = ids.len();
    no_grad(|| -> Result<()> {
        for _ in 0..n {
            let ctx = &ids[ids.len().saturating_sub(seq_len)..];
            let x: Vec<i64> = ctx.iter().map(|&t| t as i64).collect();
            let x = Tensor::from_slice(&x, vec![1, ctx.len()], Device::Cpu)?;
            let logits = model.forward(&x)?.to_vec::<f32>()?;
            let v = tokenizer.vocab_size();
            let last = &logits[logits.len() - v..];
            let max = last.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
            let weights: Vec<f64> = last.iter().map(|&l| ((l as f64 - max) / temperature).exp()).collect();
            let mut r = rng.next_f64() * weights.iter().sum::<f64>();
            let mut pick = v - 1;
            for (i, w) in weights.iter().enumerate() {
                if r < *w {
                    pick = i;
                    break;
                }
                r -= w;
            }
            ids.push(pick as u32);
        }
        Ok(())
    })?;
    tokenizer.decode(&ids[start..])
}
