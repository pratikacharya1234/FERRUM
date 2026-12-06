//! CUDA Graphs for Static Inference.
//!
//! CUDA Graphs capture a sequence of operations and replay them
//! with minimal CPU overhead. This is ideal for inference where
//! the computation graph is static.
//!
//! # Usage
//!
//! ```text
//! // One-time capture:
//! let graph = CudaGraph::capture(&stream, || {
//!     model.forward(&input);
//! });
//!
//! // Every inference:
//! graph.launch(&stream);
//! ```

use std::ffi::c_void;
use std::sync::Arc;

use crate::cuda_device::CudaDevice;
use crate::error::{CudaError, CudaResult};
use crate::stream::CudaStream;

// ── CUDA Graph Function Types ─────────────────────────────────────────

type CuStreamBeginCaptureFn = unsafe extern "C" fn(u64, u32) -> i32;
type CuStreamEndCaptureFn = unsafe extern "C" fn(u64, *mut *mut c_void) -> i32;
/// `cuGraphInstantiateWithFlags(exec, graph, flags)` (CUDA 11.4+). The
/// `cuGraphInstantiate_v2` signature (error node, log buffer) exists only in
/// CUDA 11 headers.
type CuGraphInstantiateFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32;
type CuGraphLaunchFn = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type CuGraphDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuGraphExecDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;

// ── Constants ─────────────────────────────────────────────────────────

/// Capture mode: only this thread's unsafe API calls invalidate the
/// capture. With `GLOBAL` (0) any other thread allocating memory while a
/// capture is open (parallel tests, a data loader) breaks it.
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

// ── CUDA Graph ────────────────────────────────────────────────────────

/// A captured CUDA graph ready for replay.
#[derive(Debug)]
pub struct CudaGraph {
    /// The captured graph.
    graph: *mut c_void,
    /// The instantiated executable graph.
    exec: *mut c_void,
    /// Device this graph was captured on.
    device: Arc<CudaDevice>,
}

// SAFETY: CudaGraph is used within a single CUDA context.
unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    /// Capture a sequence of operations as a CUDA graph.
    ///
    /// The closure `f` should execute all operations that should
    /// be captured (forward pass of a model, etc.).
    ///
    /// # Example
    /// ```rust,ignore
    /// let graph = CudaGraph::capture(&stream, || {
    ///     let output = model.forward(&input);
    /// })?;
    /// ```
    pub fn capture<F: FnOnce()>(
        device: &Arc<CudaDevice>,
        stream: &CudaStream,
        f: F,
    ) -> Result<Self, CudaError> {
        device.set_current()?;

        // Exported driver symbol names: BeginCapture has a `_v2`, EndCapture
        // does not. Looking up "cuStreamEndCapture_v2" failed on every
        // driver, so capture never started.
        let begin_fn: CuStreamBeginCaptureFn =
            resolve_graph_symbol("cuStreamBeginCapture_v2")?;
        let end_fn: CuStreamEndCaptureFn = resolve_graph_symbol("cuStreamEndCapture")?;
        let instantiate_fn: CuGraphInstantiateFn =
            resolve_graph_symbol("cuGraphInstantiateWithFlags")?;

        // Begin capture
        let result = unsafe { (begin_fn)(stream.handle(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cuStreamBeginCapture failed: {result}"),
            });
        }

        // Execute the closure (operations are recorded, not executed)
        f();

        // End capture
        let mut graph: *mut c_void = std::ptr::null_mut();
        let result = unsafe { (end_fn)(stream.handle(), &mut graph) };
        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cuStreamEndCapture failed: {result}"),
            });
        }

        // Instantiate the graph
        let mut exec: *mut c_void = std::ptr::null_mut();
        let result = unsafe { (instantiate_fn)(&mut exec, graph, 0) };
        if result != 0 {
            unsafe {
                let destroy_fn: CuGraphDestroyFn = resolve_graph_symbol("cuGraphDestroy")?;
                (destroy_fn)(graph);
            }
            return Err(CudaError::DriverError {
                message: format!("cuGraphInstantiate failed: {result}"),
            });
        }

        Ok(Self {
            graph,
            exec,
            device: device.clone(),
        })
    }

    /// Launch the captured graph on a stream.
    pub fn launch(&self, stream: &CudaStream) -> CudaResult<()> {
        let launch_fn: CuGraphLaunchFn = resolve_graph_symbol("cuGraphLaunch")?;

        let result = unsafe { (launch_fn)(self.exec, stream.handle()) };

        if result != 0 {
            return Err(CudaError::DriverError {
                message: format!("cuGraphLaunch failed: {result}"),
            });
        }
        Ok(())
    }

    /// Synchronize after launching the graph (blocks until complete).
    pub fn launch_and_sync(&self, stream: &CudaStream) -> CudaResult<()> {
        self.launch(stream)?;
        stream.synchronize()
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            if self.device.set_current().is_ok() {
                if let Ok(destroy_fn) =
                    resolve_graph_symbol::<CuGraphExecDestroyFn>("cuGraphExecDestroy")
                {
                    unsafe { (destroy_fn)(self.exec); };
                }
            }
        }
        if !self.graph.is_null() {
            if self.device.set_current().is_ok() {
                if let Ok(destroy_fn) =
                    resolve_graph_symbol::<CuGraphDestroyFn>("cuGraphDestroy")
                {
                    unsafe { (destroy_fn)(self.graph); };
                }
            }
        }
    }
}

// ── Graph Runner (High-Level API) ─────────────────────────────────────

/// High-level inference runner using CUDA Graphs.
///
/// Captures a model's forward pass and replays it with minimal
/// CPU overhead.
pub struct GraphRunner {
    graph: CudaGraph,
    stream: CudaStream,
}

impl GraphRunner {
    /// Create a graph runner by capturing a forward pass.
    ///
    /// # Arguments
    /// * `device` - CUDA device
    /// * `capture_fn` - Closure that executes the forward pass
    ///
    /// # Example
    /// ```rust,ignore
    /// let runner = GraphRunner::capture(&device, || {
    ///     let _ = model.forward(&example_input);
    /// })?;
    ///
    /// // Every inference:
    /// runner.launch()?;
    /// ```
    pub fn capture<F: FnOnce()>(
        device: &Arc<CudaDevice>,
        capture_fn: F,
    ) -> Result<Self, CudaError> {
        let stream = CudaStream::new(device.clone())?;
        let graph = CudaGraph::capture(device, &stream, capture_fn)?;

        Ok(Self { graph, stream })
    }

    /// Launch the captured graph.
    pub fn launch(&self) -> CudaResult<()> {
        self.graph.launch(&self.stream)
    }

    /// Launch and synchronize (blocks until complete).
    pub fn launch_and_sync(&self) -> CudaResult<()> {
        self.graph.launch_and_sync(&self.stream)
    }

    /// Get the stream used for execution.
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }
}

// ── Helpers ───────────────────────────────────────────────────────────

/// Resolve a CUDA graph symbol.
fn resolve_graph_symbol<T>(name: &str) -> CudaResult<T> {
    let c_name = std::ffi::CString::new(name).unwrap();
    let c_lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();

    unsafe {
        let lib = libc::dlopen(c_lib_name.as_ptr(), libc::RTLD_NOW);
        if lib.is_null() {
            return Err(CudaError::NotAvailable);
        }
        let ptr = libc::dlsym(lib, c_name.as_ptr());
        libc::dlclose(lib);
        if ptr.is_null() {
            return Err(CudaError::DriverError {
                message: format!("libcuda.so.1 has no symbol {name}"),
            });
        }
        Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
    }
}

// ── Tests ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_capture_and_launch() {
        use crate::cuda_memory::CudaBuffer;

        let Some(device) = crate::cuda_device::test_gpu::device() else { return };
        let device = Arc::new(device);
        let stream = CudaStream::new(device.clone()).unwrap();

        // Capture an async memset on the capturing stream. (The old test
        // captured a synchronous cuMemcpyHtoD, which runs on the legacy
        // stream; that is illegal during capture and invalidates it.)
        type MemsetD32AsyncFn = unsafe extern "C" fn(u64, u32, usize, u64) -> i32;
        let memset: MemsetD32AsyncFn = resolve_graph_symbol("cuMemsetD32Async").unwrap();
        let buf = CudaBuffer::new(device.clone(), 1024).unwrap();
        let pattern = 1.5f32.to_bits();
        let mut captured = -1;
        let graph = CudaGraph::capture(&device, &stream, || {
            captured = unsafe { memset(buf.ptr(), pattern, 256, stream.handle()) };
        });
        let Some(graph) = crate::cuda_device::test_gpu::ok_or_skip(graph, "CudaGraph::capture") else {
            return;
        };
        assert_eq!(captured, 0, "cuMemsetD32Async during capture");
        graph.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let mut out = vec![0u8; 1024];
        buf.copy_to_host(&mut out).unwrap();
        assert!(out.chunks_exact(4).all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 1.5));
    }

    #[test]
    fn test_graph_runner() {
        use crate::cuda_memory::CudaBuffer;

        let Some(device) = crate::cuda_device::test_gpu::device() else { return };
        let device = Arc::new(device);

        let runner = GraphRunner::capture(&device, || {
            // Empty capture
        });

        let Some(runner) = crate::cuda_device::test_gpu::ok_or_skip(runner, "GraphRunner::capture") else {
            return;
        };
        runner.launch_and_sync().unwrap();
    }
}
