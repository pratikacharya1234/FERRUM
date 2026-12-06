//! CPU matrix-multiply kernel: batched, strided operands, through the `gemm`
//! crate (packed SIMD microkernels; multithreaded on rayon's global pool, so
//! `RAYON_NUM_THREADS` sets the thread count).

use rayon::prelude::*;

/// Element types the kernel supports.
pub trait GemmScalar: Copy + Send + Sync + 'static {
    const ZERO: Self;
    const ONE: Self;
}

impl GemmScalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
}

impl GemmScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
}

/// One operand: a stack of matrices inside `data`. Matrix `i` starts at
/// `offsets[i]`; element `(r, c)` is at `start + r * row_stride + c * col_stride`.
pub struct Operand<'a, T> {
    pub data: &'a [T],
    pub offsets: &'a [usize],
    pub row_stride: usize,
    pub col_stride: usize,
}

impl<T> Operand<'_, T> {
    /// Panics unless every element of every `rows × cols` matrix lies in `data`,
    /// which is what makes the pointer reads in [`batched_gemm`] sound.
    fn check(&self, rows: usize, cols: usize, what: &str) {
        if rows == 0 || cols == 0 {
            return;
        }
        let span = (rows - 1) * self.row_stride + (cols - 1) * self.col_stride;
        for &o in self.offsets {
            assert!(
                o + span < self.data.len(),
                "matmul {what}: matrix at offset {o} spans {span} past a buffer of {}",
                self.data.len()
            );
        }
    }
}

/// Work (m·n·k) below which threads cost more than they save.
const PARALLEL_WORK: usize = 64 * 64 * 64;

/// `c[i] = a[i] · b[i]` for each matrix `i`: `a[i]` is `m × k`, `b[i]` is
/// `k × n`, and `c` holds the products back to back, row-major (`m × n` each).
/// `c` is overwritten.
pub fn batched_gemm<T: GemmScalar>(
    m: usize,
    k: usize,
    n: usize,
    a: &Operand<'_, T>,
    b: &Operand<'_, T>,
    c: &mut [T],
) {
    let batches = a.offsets.len();
    assert_eq!(batches, b.offsets.len(), "matmul: operand batch counts differ");
    assert_eq!(c.len(), batches * m * n, "matmul: output has the wrong size");
    if c.is_empty() {
        return;
    }
    if k == 0 {
        c.fill(T::ZERO);
        return;
    }
    a.check(m, k, "lhs");
    b.check(k, n, "rhs");

    let threads = rayon::current_num_threads();
    let work = m * n * k;
    let one = |i: usize, ci: &mut [T], parallelism: gemm::Parallelism| {
        // SAFETY: `check` proved every read lies inside `a.data` / `b.data`,
        // and `ci` is exactly the `m × n` row-major destination.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                ci.as_mut_ptr(),
                1,
                n as isize,
                false,
                a.data.as_ptr().add(a.offsets[i]),
                a.col_stride as isize,
                a.row_stride as isize,
                b.data.as_ptr().add(b.offsets[i]),
                b.col_stride as isize,
                b.row_stride as isize,
                T::ZERO,
                T::ONE,
                false,
                false,
                false,
                parallelism,
            )
        }
    };

    if threads > 1 && (batches >= threads || (batches > 1 && work < PARALLEL_WORK)) {
        // Enough products to keep every thread busy (or too small to split):
        // one product per task, each single-threaded.
        c.par_chunks_mut(m * n)
            .enumerate()
            .for_each(|(i, ci)| one(i, ci, gemm::Parallelism::None));
    } else {
        let parallelism = if threads > 1 && work >= PARALLEL_WORK {
            gemm::Parallelism::Rayon(threads)
        } else {
            gemm::Parallelism::None
        };
        for (i, ci) in c.chunks_mut(m * n).enumerate() {
            one(i, ci, parallelism);
        }
    }
}
