//! CPU matmul throughput, for comparison with `matmul_bench.py` (PyTorch).
//!
//! ```bash
//! RAYON_NUM_THREADS=4 cargo run --release -p ferrum-examples --example matmul_bench
//! ```
//!
//! For each shape, prints the median GFLOP/s (2·M·N·K flops per product) of
//! `Tensor::matmul`, which `Linear` and attention call, and of
//! `ferrum_ops::matmul_parallel`. Each timing repeats until it has run for at
//! least 0.5 s (at least 3 runs) after one warm-up run.

use std::time::{Duration, Instant};

use ferrum::prelude::*;

/// (batch, m, k, n): A is [batch, m, k] (no batch dim when batch == 0), B is [k, n].
const SHAPES: [(usize, usize, usize, usize); 7] = [
    (0, 64, 64, 64),
    (0, 256, 256, 256),
    (0, 512, 512, 512),
    (0, 1024, 1024, 1024),
    // Transformer feed-forward: [batch·seq, d_model] @ [d_model, 4·d_model].
    (0, 512, 256, 1024),
    // Batched, broadcasting B over the batch (Linear on [batch, seq, d]).
    (8, 128, 256, 256),
    // Attention scores: [batch·heads, seq, d_head] @ [batch·heads, d_head, seq].
    (32, 128, 64, 128),
];

fn median_gflops(flops: f64, mut f: impl FnMut()) -> f64 {
    f();
    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < 3 || start.elapsed() < Duration::from_millis(500) {
        let t = Instant::now();
        f();
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    flops / times[times.len() / 2] / 1e9
}

fn main() {
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".into());
    println!("RAYON_NUM_THREADS={threads}");
    println!("{:<26} {:>14} {:>16}", "shape", "Tensor::matmul", "matmul_parallel");
    for (batch, m, k, n) in SHAPES {
        let (a, label) = if batch == 0 {
            (Tensor::randn([m, k], DType::F32, Device::Cpu), format!("{m}x{k} @ {k}x{n}"))
        } else {
            (Tensor::randn([batch, m, k], DType::F32, Device::Cpu), format!("{batch}x{m}x{k} @ {k}x{n}"))
        };
        let b = if batch == 0 || (m, k, n) != (128, 64, 128) {
            Tensor::randn([k, n], DType::F32, Device::Cpu)
        } else {
            Tensor::randn([batch, k, n], DType::F32, Device::Cpu)
        };
        let label = if b.ndim() == 3 { format!("{batch}x{m}x{k} @ {batch}x{k}x{n}") } else { label };
        let flops = 2.0 * (batch.max(1) * m * n * k) as f64;
        let tensor = match a.matmul(&b) {
            Ok(_) => format!("{:.2}", median_gflops(flops, || { a.matmul(&b).unwrap(); })),
            Err(_) => "unsupported".to_string(),
        };
        let parallel = if batch == 0 {
            format!("{:.2}", median_gflops(flops, || { ferrum::ops::matmul::matmul_parallel(&a, &b).unwrap(); }))
        } else {
            "-".to_string()
        };
        println!("{label:<26} {tensor:>14} {parallel:>16}");
    }
}
