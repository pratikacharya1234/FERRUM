//! In-place ops must not deadlock when `self` and `other` share one buffer.
//! Each case runs on a worker thread; if it does not finish within 10 s the test
//! fails with a deadlock message instead of hanging the whole run.

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use ferrum_core::{Device, Tensor};

const TIMEOUT: Duration = Duration::from_secs(10);

fn cpu(v: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(v, shape.to_vec(), Device::Cpu).unwrap()
}

/// Run `op` on a worker thread and return its result, or fail on timeout.
fn finish_within_timeout<F>(name: &str, op: F) -> Vec<f32>
where
    F: FnOnce() -> Vec<f32> + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(op());
    });
    match rx.recv_timeout(TIMEOUT) {
        Ok(v) => v,
        Err(_) => panic!("{name}: deadlock, did not finish within {TIMEOUT:?}"),
    }
}

#[test]
fn sub_inplace_with_itself_gives_zero() {
    let got = finish_within_timeout("sub_self", || {
        let x = cpu(&[1.0, -2.0, 3.5, 4.0], &[2, 2]);
        x.sub_inplace(&x).unwrap();
        x.to_vec::<f32>().unwrap()
    });
    assert_eq!(got, vec![0.0; 4]);
}

#[test]
fn add_inplace_with_itself_doubles() {
    let got = finish_within_timeout("add_self", || {
        let x = cpu(&[1.0, -2.0, 3.5, 4.0], &[2, 2]);
        x.add_inplace(&x).unwrap();
        x.to_vec::<f32>().unwrap()
    });
    assert_eq!(got, vec![2.0, -4.0, 7.0, 8.0]);
}

#[test]
fn sub_inplace_with_overlapping_views_uses_original_values() {
    // a = base[0..4], b = base[2..6]; a[i] -= b[i] must use the values before the op.
    let base_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let got = finish_within_timeout("sub_overlap", move || {
        let base = cpu(&base_vals, &[6]);
        let a = base.narrow(0, 0, 4).unwrap();
        let b = base.narrow(0, 2, 4).unwrap();
        a.sub_inplace(&b).unwrap();
        base.to_vec::<f32>().unwrap()
    });
    // a[i] = v[i] - v[i+2] for i in 0..4; base[4], base[5] unchanged.
    assert_eq!(got, vec![1.0 - 3.0, 2.0 - 4.0, 3.0 - 5.0, 4.0 - 6.0, 5.0, 6.0]);
}

#[test]
fn sub_inplace_with_transposed_alias_uses_original_values() {
    let got = finish_within_timeout("sub_transpose", || {
        let x = cpu(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let xt = x.transpose(0, 1).unwrap();
        x.sub_inplace(&xt).unwrap();
        x.to_vec::<f32>().unwrap()
    });
    // x - x^T with the original x = [[1,2],[3,4]]: [[0, 2-3], [3-2, 0]]
    assert_eq!(got, vec![0.0, -1.0, 1.0, 0.0]);
}

#[test]
fn non_aliased_sub_and_add_still_work() {
    let got = finish_within_timeout("plain", || {
        let x = cpu(&[5.0, 6.0], &[2]);
        let y = cpu(&[1.0, 2.0], &[2]);
        x.sub_inplace(&y).unwrap();
        x.add_inplace(&y).unwrap();
        x.to_vec::<f32>().unwrap()
    });
    assert_eq!(got, vec![5.0, 6.0]);
}

// ---------------------------------------------------------------------------
// Views as targets/sources, other dtypes, and multi-threaded lock order.
// ---------------------------------------------------------------------------

use ferrum_core::storage::Storage;
use std::sync::{Arc, Barrier};

/// Like `finish_within_timeout`, for any result type.
fn within<R, F>(name: &str, op: F) -> R
where
    R: Send + 'static,
    F: FnOnce() -> R + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(op());
    });
    match rx.recv_timeout(TIMEOUT) {
        Ok(v) => v,
        Err(_) => panic!("{name}: deadlock, did not finish within {TIMEOUT:?}"),
    }
}

#[test]
fn inplace_on_offset_view_writes_only_that_view() {
    // Before 0.3.0 the CPU path wrote from index 0 of the buffer, ignoring the offset.
    let got = finish_within_timeout("offset_target", || {
        let base = cpu(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);
        let a = base.narrow(0, 2, 4).unwrap();
        a.sub_inplace(&cpu(&[1.0; 4], &[4])).unwrap();
        a.add_inplace(&cpu(&[10.0; 4], &[4])).unwrap();
        a.mul_scalar_inplace(2.0).unwrap();
        base.to_vec::<f32>().unwrap()
    });
    assert_eq!(got, vec![1.0, 2.0, 24.0, 26.0, 28.0, 30.0]);
}

#[test]
fn inplace_reads_offset_view_source_from_its_offset() {
    let got = finish_within_timeout("offset_source", || {
        let x = cpu(&[0.0; 3], &[3]);
        let other = cpu(&[100.0, 200.0, 1.0, 2.0, 3.0], &[5]).narrow(0, 2, 3).unwrap();
        x.add_inplace(&other).unwrap();
        x.to_vec::<f32>().unwrap()
    });
    assert_eq!(got, vec![1.0, 2.0, 3.0]);
}

#[test]
fn inplace_on_transposed_target_follows_strides() {
    let got = finish_within_timeout("transposed_target", || {
        let x = cpu(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let xt = x.transpose(0, 1).unwrap(); // logical [[1,3],[2,4]]
        xt.add_inplace(&cpu(&[10.0, 20.0, 30.0, 40.0], &[2, 2])).unwrap();
        xt.mul_scalar_inplace(-1.0).unwrap();
        xt.to_vec::<f32>().unwrap()
    });
    assert_eq!(got, vec![-11.0, -23.0, -32.0, -44.0]);
}

#[test]
fn transposed_target_with_its_own_base_as_source() {
    // xt -= x where xt is x transposed: both alias, and the target is strided.
    let got = finish_within_timeout("transposed_self_alias", || {
        let x = cpu(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let xt = x.transpose(0, 1).unwrap();
        xt.sub_inplace(&x).unwrap();
        x.to_vec::<f32>().unwrap()
    });
    // xt - x = [[0, 1], [-1, 0]] in xt's layout, i.e. x = [[0, -1], [1, 0]].
    assert_eq!(got, vec![0.0, -1.0, 1.0, 0.0]);
}

#[test]
fn inplace_on_expanded_target_is_rejected() {
    let err = within("expanded_target", || {
        let x = cpu(&[1.0, 2.0], &[1, 2]).expand([3, 2]).unwrap();
        x.add_inplace(&cpu(&[1.0; 6], &[3, 2])).is_err()
    });
    assert!(err, "in-place write to an expanded (stride 0) view must error");
}

#[test]
fn f64_inplace_with_itself() {
    let got = within("f64_self", || {
        let x = Tensor::from_slice(&[1.5f64, -2.0], vec![2], Device::Cpu).unwrap();
        x.add_inplace(&x).unwrap();
        x.sub_inplace(&x.narrow(0, 0, 2).unwrap()).unwrap();
        x.to_vec::<f64>().unwrap()
    });
    assert_eq!(got, vec![0.0, 0.0]);
}

#[test]
fn ops_reading_one_buffer_twice_finish() {
    let (sq, mm) = within("double_read", || {
        let x = cpu(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        (
            x.mul(&x).unwrap().to_vec::<f32>().unwrap(),
            x.matmul(&x).unwrap().to_vec::<f32>().unwrap(),
        )
    });
    assert_eq!(sq, vec![1.0, 4.0, 9.0, 16.0]);
    assert_eq!(mm, vec![7.0, 10.0, 15.0, 22.0]);
}

#[test]
fn opposite_order_inplace_on_two_threads_does_not_deadlock() {
    // Thread 1: a += b; thread 2: b += a. Without a global lock order each thread
    // holds one write lock and waits for the other's buffer.
    let done = within("abba", || {
        let n = 1 << 14;
        let a = cpu(&vec![1.0; n], &[n]);
        let b = cpu(&vec![1.0; n], &[n]);
        let start = Arc::new(Barrier::new(2));
        let (a2, b2, s2) = (a.clone(), b.clone(), start.clone());
        let t = thread::spawn(move || {
            s2.wait();
            for _ in 0..500 {
                b2.add_inplace(&a2).unwrap();
                b2.mul_scalar_inplace(0.5).unwrap();
            }
        });
        start.wait();
        for _ in 0..500 {
            a.add_inplace(&b).unwrap();
            a.mul_scalar_inplace(0.5).unwrap();
        }
        t.join().unwrap();
        true
    });
    assert!(done);
}

#[test]
fn second_read_lock_is_not_blocked_by_a_queued_writer() {
    // Holds a read lock, lets another thread queue a write, then takes a second
    // read on the same buffer (what `x.mul(&x)` does). A fair read would wait
    // behind the writer, which waits for the first read: deadlock.
    let ok = within("queued_writer", || {
        let s = Arc::new(Storage::from_slice(&[1.0f32, 2.0], Device::Cpu).unwrap());
        let first = s.read_as::<f32>();
        let s2 = s.clone();
        let writer = thread::spawn(move || {
            s2.write_as::<f32>()[0] = 9.0;
        });
        thread::sleep(Duration::from_millis(100)); // let the writer queue up
        let second = s.read_as::<f32>();
        let seen = (first[0], second[0]);
        drop(second);
        drop(first);
        writer.join().unwrap();
        let after = s.read_as::<f32>()[0];
        (seen, after)
    });
    assert_eq!(ok, ((1.0, 1.0), 9.0));
}

#[test]
#[should_panic(expected = "share a buffer")]
fn lock_write_read_refuses_one_buffer() {
    let s = Storage::from_slice(&[1.0f32], Device::Cpu).unwrap();
    let _ = Storage::lock_write_read::<f32>(&s, &s.clone());
}
