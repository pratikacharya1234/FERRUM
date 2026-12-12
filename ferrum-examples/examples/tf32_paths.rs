//! Diagnostic: every GEMM path of the GPU backend, TF32 off and on in one
//! process (off on on off per path). Prints seconds per call, the unix times
//! of each measurement, and the error against an f64 product.
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ferrum::core::gpu::{GemmOperand, GpuBackend};
use ferrum_cuda::{backend::CudaComputeBackend, CudaBuffer, CudaDevice};

fn fill(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// One operand: transposed or not, its leading dimension, its batch step.
#[derive(Clone, Copy)]
struct Op(bool, usize, usize);

impl Op {
    fn at(self, b: usize, r: usize, c: usize) -> usize {
        b * self.2 + if self.0 { c * self.1 + r } else { r * self.1 + c }
    }
}

enum Call {
    Plain,
    Batched,
    Strided,
}

fn main() {
    let dev = std::sync::Arc::new(CudaDevice::new(0).expect("cuda"));
    ferrum_cuda::backend::register_gpu_backend();
    let be = CudaComputeBackend;
    let max = 2 * 2560 * 2560 + 1;
    let up = |v: &[f32]| {
        let mut b = CudaBuffer::new(dev.clone(), v.len() * 4).unwrap();
        b.copy_from_host(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
        b
    };
    let (av, bv) = (fill(max, 1), fill(max, 2));
    let (a, b) = (up(&av), up(&bv));
    let c = CudaBuffer::new(dev.clone(), max * 4).unwrap();
    const N: usize = 2048;
    let sq = N * N;
    let (n, t) = (Op(false, N, sq), Op(true, N, sq));
    let (pn, pt) = (Op(false, 2560, 2560 * N), Op(true, 2560, 2560 * N));
    // name, call, a, b, batch, m, k, n
    let paths: Vec<(&str, Call, Op, Op, usize, usize, usize, usize)> = vec![
        ("matmul_f32 NN", Call::Plain, n, n, 1, N, N, N),
        ("gemm NN", Call::Strided, n, n, 1, N, N, N),
        ("gemm NT", Call::Strided, n, t, 1, N, N, N),
        ("gemm TN", Call::Strided, t, n, 1, N, N, N),
        ("gemm TT", Call::Strided, t, t, 1, N, N, N),
        ("gemm strided ld=2560 NN", Call::Strided, pn, pn, 1, N, N, N),
        ("gemm strided ld=2560 NT", Call::Strided, pn, pt, 1, N, N, N),
        ("matmul_batched_f32 x2 NN", Call::Batched, n, n, 2, N, N, N),
        ("strided_batched x2 NN", Call::Strided, n, n, 2, N, N, N),
        ("strided_batched x2 NT", Call::Strided, n, t, 2, N, N, N),
        ("strided_batched x2 TN", Call::Strided, t, n, 2, N, N, N),
        ("strided_batched x2 TT", Call::Strided, t, t, 2, N, N, N),
        // The shapes of the 100M model at batch 16, seq 256.
        ("train attn scores x192 256x64x256 NT", Call::Strided, Op(false, 64, 256 * 64), Op(true, 64, 256 * 64), 192, 256, 64, 256),
        ("train attn values x192 256x256x64 NN", Call::Strided, Op(false, 256, 65536), Op(false, 64, 256 * 64), 192, 256, 256, 64),
        ("train mlp 4096x768x2560 NN", Call::Strided, Op(false, 768, 0), Op(false, 2560, 0), 1, 4096, 768, 2560),
    ];
    let now = || SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
    for (name, call, oa, ob, nb, m, k, nn) in &paths {
        let (nb, m, k, nn) = (*nb, *m, *k, *nn);
        for (rep, tf32) in [false, true, true, false].into_iter().enumerate() {
            ferrum_cuda::set_allow_tf32(tf32);
            let run = || {
                let g = |p: u64, o: &Op| GemmOperand { ptr: p, trans: o.0, ld: o.1, batch_stride: o.2 };
                match call {
                    Call::Plain => be.matmul_f32(a.ptr(), b.ptr(), c.ptr(), m, k, nn),
                    Call::Batched => be.matmul_batched_f32(a.ptr(), b.ptr(), c.ptr(), nb, m, k, nn),
                    Call::Strided => be.gemm_strided_f32(g(a.ptr(), oa), g(b.ptr(), ob), c.ptr(), m * nn, nb, m, k, nn),
                }
                .unwrap()
            };
            let sync = || dev.synchronize().unwrap();
            // Warm up, then size the timed loop to about 0.8 s.
            for _ in 0..5 {
                run();
            }
            sync();
            let t = Instant::now();
            for _ in 0..10 {
                run();
            }
            sync();
            let reps = ((0.8 / (t.elapsed().as_secs_f64() / 10.0)) as usize).clamp(10, 20_000);
            let t0 = now();
            let t = Instant::now();
            for _ in 0..reps {
                run();
            }
            sync();
            let (secs, t1) = (t.elapsed().as_secs_f64() / reps as f64, now());
            let mut out = vec![0f32; nb * m * nn];
            c.copy_to_host(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) }).unwrap();
            let (mut d2, mut r2) = (0f64, 0f64);
            for s in 0..256usize {
                let (bi, i, j) = (s % nb, (s * 7919) % m, (s * 104_729) % nn);
                let e: f64 = (0..k).map(|p| av[oa.at(bi, i, p)] as f64 * bv[ob.at(bi, p, j)] as f64).sum();
                d2 += (out[bi * m * nn + i * nn + j] as f64 - e).powi(2);
                r2 += e * e;
            }
            println!("PATH|{name}|{rep}|{}|{secs:.9}|{:.3e}|{t0:.3}|{t1:.3}|{reps}", if tf32 { "tf32" } else { "fp32" }, (d2 / r2).sqrt());
        }
    }
}
