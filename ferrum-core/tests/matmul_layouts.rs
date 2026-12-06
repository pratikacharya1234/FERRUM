//! `Tensor::matmul` against a plain f64 triple loop, over the layouts the
//! strided kernel reads directly: transposed and permuted views, broadcast
//! (stride-0) batches, views that start past the beginning of their storage,
//! sizes above the multithreading threshold, f64, and empty dimensions.

use ferrum_core::{DType, Device, Tensor};

/// Deterministic values in [-1, 1).
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn tensor(shape: &[usize], seed: u64) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_slice(&values(n, seed), shape.to_vec(), Device::Cpu).unwrap()
}

/// Reference `[.., m, k] @ [.., k, n]` on contiguous copies, batch dims already equal.
fn reference(a: &Tensor, b: &Tensor) -> Vec<f64> {
    let (a_s, b_s) = (a.shape().to_vec(), b.shape().to_vec());
    let (m, k, n) = (a_s[a_s.len() - 2], a_s[a_s.len() - 1], b_s[b_s.len() - 1]);
    let batch: usize = a_s[..a_s.len() - 2].iter().product();
    let av = a.contiguous().unwrap().to_vec::<f32>().unwrap();
    let bv = b.contiguous().unwrap().to_vec::<f32>().unwrap();
    let mut out = vec![0.0f64; batch * m * n];
    for z in 0..batch {
        for i in 0..m {
            for j in 0..n {
                out[z * m * n + i * n + j] =
                    (0..k).map(|p| av[z * m * k + i * k + p] as f64 * bv[z * k * n + p * n + j] as f64).sum();
            }
        }
    }
    out
}

fn assert_close(got: &Tensor, want: &[f64], k: usize, what: &str) {
    let got = got.contiguous().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: length");
    // f32 accumulation over k terms of size <= 1.
    let tol = 1e-6 * k as f64 + 1e-6;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g as f64 - w).abs() <= tol, "{what}[{i}]: got {g}, want {w}");
    }
}

#[test]
fn odd_and_large_sizes() {
    for (m, k, n) in [(1, 1, 1), (37, 53, 29), (5, 300, 7), (300, 200, 250)] {
        let (a, b) = (tensor(&[m, k], 1), tensor(&[k, n], 2));
        assert_close(&a.matmul(&b).unwrap(), &reference(&a, &b), k, &format!("{m}x{k}x{n}"));
    }
}

#[test]
fn transposed_and_permuted_views() {
    // a^T @ b^T, both read through swapped strides.
    let (a, b) = (tensor(&[40, 33], 3), tensor(&[21, 40], 4));
    let (at, bt) = (a.t().unwrap(), b.t().unwrap());
    assert_close(&at.matmul(&bt).unwrap(), &reference(&at, &bt), 40, "transposed");

    // Attention layout: [b, t, h, d] permuted to [b, h, t, d], times its own transpose.
    let q = tensor(&[2, 7, 3, 8], 5).permute(&[0, 2, 1, 3]).unwrap();
    let kt = tensor(&[2, 7, 3, 8], 6).permute(&[0, 2, 3, 1]).unwrap();
    assert_close(&q.matmul(&kt).unwrap(), &reference(&q, &kt), 8, "permuted 4-D");
}

#[test]
fn broadcast_batches_read_the_same_matrix() {
    let a = tensor(&[3, 1, 4, 5], 7);
    let b = tensor(&[2, 5, 6], 8);
    let got = a.matmul(&b).unwrap();
    assert_eq!(got.shape(), &[3, 2, 4, 6]);
    let (ae, be) = (a.expand(vec![3, 2, 4, 5]).unwrap(), b.expand(vec![3, 2, 5, 6]).unwrap());
    assert_close(&got, &reference(&ae, &be), 5, "broadcast");
    // An explicitly expanded (stride-0) operand gives the same answer.
    assert_close(&ae.matmul(&b).unwrap(), &reference(&ae, &be), 5, "stride-0 batch");
}

#[test]
fn views_with_a_storage_offset() {
    // Rows 3..9 of a contiguous matrix: contiguous strides, non-zero offset.
    let a = tensor(&[12, 10], 9).narrow(0, 3, 6).unwrap();
    let b = tensor(&[14, 4], 10).narrow(0, 2, 10).unwrap();
    assert_close(&a.matmul(&b).unwrap(), &reference(&a, &b), 10, "offset views");
}

#[test]
fn f64_and_empty_dimensions() {
    let a = tensor(&[9, 11], 11).to_dtype(DType::F64).unwrap();
    let b = tensor(&[11, 6], 12).to_dtype(DType::F64).unwrap();
    let got = a.matmul(&b).unwrap().to_vec::<f64>().unwrap();
    let (af, bf) = (a.to_dtype(DType::F32).unwrap(), b.to_dtype(DType::F32).unwrap());
    for (g, w) in got.iter().zip(reference(&af, &bf)) {
        assert!((g - w).abs() < 1e-12, "f64: got {g}, want {w}");
    }

    // k = 0 gives zeros; m = 0 gives an empty result.
    let z = Tensor::zeros([3, 0], DType::F32, Device::Cpu).matmul(&Tensor::zeros([0, 4], DType::F32, Device::Cpu));
    assert_eq!(z.unwrap().to_vec::<f32>().unwrap(), vec![0.0; 12]);
    let e = Tensor::zeros([0, 5], DType::F32, Device::Cpu).matmul(&tensor(&[5, 2], 13)).unwrap();
    assert_eq!(e.shape(), &[0, 2]);
}
