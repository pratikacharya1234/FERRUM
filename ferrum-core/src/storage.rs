//! Reference-counted storage for tensor data.
//!
//! Storage provides the underlying memory management for tensors:
//!
//! - **Reference counting**: Multiple tensors can share the same storage (views)
//! - **Device-aware**: Storage knows which device its data lives on
//! - **Type-erased**: Raw bytes, interpreted by tensors based on dtype
//!
//! ## Memory Model
//!
//! ```text
//! Tensor A ─────┐
//!               │
//! Tensor B ─────┼───► Storage (Arc) ───► [data bytes...]
//!               │      │
//! Tensor C ─────┘      └─► Device, size, capacity
//! ```
//!
//! When a tensor needs to modify shared storage, it must first call
//! [`Storage::make_unique`] to ensure exclusive ownership (copy-on-write).

use std::ptr::NonNull;
use std::sync::Arc;

use parking_lot::RwLock;

use crate::device::{CpuAllocator, Device, DeviceAllocator};
use crate::error::{FerrumError, Result};

/// Track whether CUDA has been initialized (cuInit called).
#[cfg(feature = "cuda")]
static CUDA_INIT: std::sync::Once = std::sync::Once::new();

/// Cached CUDA function pointers (loaded once via dlopen).
#[cfg(feature = "cuda")]
struct CudaFns {
    /// dlopen handle of libcuda, held (never closed) so the resolved
    /// function pointers stay valid.
    _lib: *mut std::ffi::c_void,
    cu_init: unsafe extern "C" fn(u32) -> i32,
    cu_device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    cu_ctx_create: unsafe extern "C" fn(*mut *mut std::ffi::c_void, u32, i32) -> i32,
    cu_ctx_get_current: unsafe extern "C" fn(*mut *mut std::ffi::c_void) -> i32,
    cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    cu_ctx_synchronize: unsafe extern "C" fn() -> i32,
    cu_mem_free: unsafe extern "C" fn(u64) -> i32,
    /// Only for the out-of-memory message, so it may be missing.
    cu_mem_get_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> i32>,
}

// SAFETY: CUDA function pointers are process-wide constants after dlopen.
#[cfg(feature = "cuda")]
unsafe impl Send for CudaFns {}
#[cfg(feature = "cuda")]
unsafe impl Sync for CudaFns {}

#[cfg(feature = "cuda")]
static CUDA_FNS: std::sync::OnceLock<CudaFns> = std::sync::OnceLock::new();

#[cfg(feature = "cuda")]
fn init_cuda_fns() -> Option<&'static CudaFns> {
    CUDA_FNS.get_or_init(|| {
        unsafe {
            let lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();
            let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);

            macro_rules! resolve {
                ($name:expr) => {{
                    let p = libc::dlsym(lib, $name.as_ptr() as *const _);
                    std::mem::transmute(p)
                }};
            }

            CudaFns {
                _lib: lib,
                cu_init: resolve!(b"cuInit\0"),
                cu_device_get: resolve!(b"cuDeviceGet\0"),
                cu_ctx_create: resolve!(b"cuCtxCreate_v2\0"),
                cu_ctx_get_current: resolve!(b"cuCtxGetCurrent\0"),
                cu_mem_alloc: resolve!(b"cuMemAlloc_v2\0"),
                cu_ctx_synchronize: resolve!(b"cuCtxSynchronize\0"),
                cu_mem_free: resolve!(b"cuMemFree_v2\0"),
                cu_mem_get_info: resolve!(b"cuMemGetInfo_v2\0"),
            }
        }
    }).into()
}

/// Wait for all queued work on the current context (the profiling mode of
/// [`crate::gpu::record`] calls this around each timed call). Does nothing
/// before CUDA has been initialized.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_synchronize() {
    if let Some(fns) = CUDA_FNS.get() {
        if CUDA_INIT.is_completed() && !fns._lib.is_null() {
            unsafe {
                (fns.cu_ctx_synchronize)();
            }
        }
    }
}

/// Caching allocator for CUDA tensor storage.
///
/// A training step allocates and frees the same buffers every step (1,701
/// `cuMemAlloc` + `cuMemFree` per step in `train_shakespeare`, counted with
/// `gpu_profile`). `cuMemFree` can synchronize the device, and both are
/// driver calls. Instead, a dropped buffer goes on a free list keyed by
/// device and rounded size, and the next allocation of that size reuses it.
///
/// Reuse in host order is safe because all tensor work is issued to the
/// legacy default stream (kernels are launched on stream 0, the shared
/// cuBLAS handle has no stream set, copies are synchronous): work that read
/// or wrote a buffer before it was freed runs before any work queued after
/// it is handed out again. Set `FERRUM_CUDA_CACHE=0` to call
/// `cuMemAlloc`/`cuMemFree` directly instead.
#[cfg(feature = "cuda")]
pub(crate) mod cuda_cache {
    use parking_lot::Mutex;
    use std::collections::HashMap;
    use std::sync::OnceLock;

    type FreeLists = HashMap<(usize, usize), Vec<u64>>;
    static FREE: Mutex<Option<FreeLists>> = Mutex::new(None);
    static CACHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    /// Bytes held by live buffers, and the most there have been; the same for
    /// live plus cached. Rounded sizes, so they are what the driver handed out.
    static LIVE: AtomicU64 = AtomicU64::new(0);
    static PEAK_LIVE: AtomicU64 = AtomicU64::new(0);
    static RESERVED: AtomicU64 = AtomicU64::new(0);
    static PEAK_RESERVED: AtomicU64 = AtomicU64::new(0);

    /// A buffer of `bytes` came into use; `fresh` when the driver allocated it.
    pub(crate) fn count_alloc(bytes: usize, fresh: bool) {
        let b = bytes as u64;
        PEAK_LIVE.fetch_max(LIVE.fetch_add(b, Relaxed) + b, Relaxed);
        if fresh {
            PEAK_RESERVED.fetch_max(RESERVED.fetch_add(b, Relaxed) + b, Relaxed);
        }
    }

    /// A buffer went out of use.
    pub(crate) fn count_release(bytes: usize) {
        LIVE.fetch_sub(bytes as u64, Relaxed);
    }

    /// The driver got `bytes` back.
    pub(crate) fn count_free(bytes: usize) {
        RESERVED.fetch_sub(bytes as u64, Relaxed);
    }

    pub(crate) fn memory_stats() -> crate::gpu::MemoryStats {
        crate::gpu::MemoryStats {
            allocated: LIVE.load(Relaxed),
            peak_allocated: PEAK_LIVE.load(Relaxed),
            reserved: RESERVED.load(Relaxed),
            peak_reserved: PEAK_RESERVED.load(Relaxed),
        }
    }

    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("FERRUM_CUDA_CACHE").as_deref() != Ok("0"))
    }

    /// Bytes actually allocated for a request of `size`: a multiple of 512 B
    /// up to 1 MiB, of 1 MiB above, so near sizes share a free list.
    pub(crate) fn round(size: usize) -> usize {
        const SMALL: usize = 512;
        const LARGE: usize = 1 << 20;
        if size <= LARGE {
            size.div_ceil(SMALL) * SMALL
        } else {
            size.div_ceil(LARGE) * LARGE
        }
    }

    pub(crate) fn take(device: usize, bytes: usize) -> Option<u64> {
        let mut free = FREE.lock();
        let ptr = free.as_mut()?.get_mut(&(device, bytes))?.pop()?;
        CACHED_BYTES.fetch_sub(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        Some(ptr)
    }

    pub(crate) fn put(device: usize, bytes: usize, ptr: u64) {
        FREE.lock().get_or_insert_with(HashMap::new).entry((device, bytes)).or_default().push(ptr);
        CACHED_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Remove every cached block, returning `(bytes, pointer)` pairs to free.
    pub(crate) fn drain() -> Vec<(usize, u64)> {
        let lists = FREE.lock().take().unwrap_or_default();
        CACHED_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
        lists.into_iter().flat_map(|((_, b), v)| v.into_iter().map(move |p| (b, p))).collect()
    }

    pub(crate) fn cached_bytes() -> u64 {
        CACHED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Free every block held by the CUDA caching allocator; returns the bytes
/// released. Buffers still in use are not affected.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_empty_cache() -> u64 {
    let Some(fns) = CUDA_FNS.get() else { return 0 };
    let mut total = 0u64;
    for (bytes, ptr) in cuda_cache::drain() {
        crate::gpu::record(crate::gpu::GpuEvent::Free, bytes, || unsafe { (fns.cu_mem_free)(ptr) });
        cuda_cache::count_free(bytes);
        total += bytes as u64;
    }
    total
}

/// Raw storage buffer for tensor data.
///
/// This is the inner type wrapped by `Arc` in [`Storage`].
struct StorageInner {
    /// Pointer to allocated memory.
    ptr: NonNull<u8>,
    /// Size in bytes.
    size: usize,
    /// Capacity in bytes (may be larger than size for growth).
    capacity: usize,
    /// Device where data resides.
    device: Device,
}

// SAFETY: StorageInner manages raw memory that is valid and properly aligned.
// The pointer is not accessed without proper synchronization (via RwLock in Storage).
unsafe impl Send for StorageInner {}
unsafe impl Sync for StorageInner {}

impl StorageInner {
    /// Allocate new storage on the given device.
    fn new(size: usize, device: Device) -> Result<Self> {
        if size == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                size: 0,
                capacity: 0,
                device,
            });
        }

        let ptr = match device {
            Device::Cpu => {
                let allocator = CpuAllocator;
                // SAFETY: We're requesting a valid size with proper alignment
                unsafe { allocator.allocate(size) }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(device_id) => {
                let fns = match init_cuda_fns() {
                    Some(f) => f,
                    None => return Err(FerrumError::NotImplemented {
                        feature: "CUDA libcuda.so.1 not found".to_string(),
                    }),
                };

                unsafe {
                    // cuInit once
                    CUDA_INIT.call_once(|| {
                        (fns.cu_init)(0);
                    });

                    // Check if context already exists
                    let mut current_ctx: *mut std::ffi::c_void = std::ptr::null_mut();
                    (fns.cu_ctx_get_current)(&mut current_ctx);

                    if current_ctx.is_null() {
                        let mut dev: i32 = 0;
                        (fns.cu_device_get)(&mut dev, device_id as i32);
                        let mut ctx: *mut std::ffi::c_void = std::ptr::null_mut();
                        (fns.cu_ctx_create)(&mut ctx, 0, dev);
                    }

                    let cache = cuda_cache::enabled();
                    let bytes = if cache { cuda_cache::round(size) } else { size };
                    if let Some(p) = cache.then(|| cuda_cache::take(device_id, bytes)).flatten() {
                        crate::gpu::note(crate::gpu::GpuEvent::CachedAlloc, bytes);
                        cuda_cache::count_alloc(bytes, false);
                        return Ok(Self { ptr: NonNull::new(p as *mut u8).unwrap(), size, capacity: bytes, device });
                    }
                    let alloc = |out: &mut u64| {
                        crate::gpu::record(crate::gpu::GpuEvent::Alloc, bytes, || (fns.cu_mem_alloc)(out, bytes))
                    };
                    let mut device_ptr: u64 = 0;
                    let mut result = alloc(&mut device_ptr);
                    if (result != 0 || device_ptr == 0) && cache && cuda_cache::cached_bytes() > 0 {
                        // Out of memory with blocks parked in the cache: give
                        // them back to the driver and try once more.
                        cuda_empty_cache();
                        device_ptr = 0;
                        result = alloc(&mut device_ptr);
                    }
                    if result != 0 || device_ptr == 0 {
                        let (mut free, mut total) = (0usize, 0usize);
                        if fns.cu_mem_get_info.is_none_or(|info| info(&mut free, &mut total) != 0) {
                            (free, total) = (0, 0);
                        }
                        return Err(FerrumError::OutOfMemory { device, requested: size, free, total });
                    }
                    cuda_cache::count_alloc(bytes, true);
                    return Ok(Self {
                        ptr: NonNull::new(device_ptr as *mut u8).unwrap(),
                        size,
                        capacity: bytes,
                        device,
                    });
                }
            }
            #[cfg(feature = "metal")]
            Device::Metal(_) => {
                // Metal allocation not implemented
                return Err(FerrumError::NotImplemented {
                    feature: "Metal allocation".to_string(),
                });
            }
            _ => {
                return Err(FerrumError::NotImplemented {
                    feature: format!("Storage allocation on {:?}", device),
                })
            }
        };

        let ptr = NonNull::new(ptr).ok_or(FerrumError::AllocationError {
            bytes: size,
            device,
        })?;

        Ok(Self {
            ptr,
            size,
            capacity: size,
            device,
        })
    }

    /// Create storage from existing data (takes ownership).
    ///
    /// # Safety
    ///
    /// - `data` must be a valid allocation of at least `size` bytes
    /// - `data` must have been allocated by the appropriate allocator for `device`
    /// - Caller transfers ownership of the memory to this storage
    #[allow(dead_code)]
    unsafe fn from_raw(data: *mut u8, size: usize, device: Device) -> Self {
        Self {
            ptr: NonNull::new(data).unwrap_or(NonNull::dangling()),
            size,
            capacity: size,
            device,
        }
    }

    /// Get a raw pointer to the data.
    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Get a mutable raw pointer to the data.
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Zero-fill the storage.
    fn zero_fill(&mut self) {
        if self.size == 0 {
            return;
        }

        match self.device {
            Device::Cpu => {
                // SAFETY: We own this memory and it's valid for self.size bytes
                unsafe {
                    std::ptr::write_bytes(self.as_mut_ptr(), 0, self.size);
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                // CUDA zero fill via cuMemset
                use std::ffi::c_void;
                type CuMemsetFn = unsafe extern "C" fn(*mut c_void, i32, usize) -> i32;
                let memset_fn: CuMemsetFn = unsafe {
                    let lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();
                    let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);
                    if lib.is_null() {
                        return;
                    }
                    let ptr = libc::dlsym(lib, std::ffi::CString::new("cuMemsetD8_v2").unwrap().as_ptr());
                    if ptr.is_null() {
                        return;
                    }
                    std::mem::transmute(ptr)
                };
                crate::gpu::note(crate::gpu::GpuEvent::SymbolLookup, 0);
                crate::gpu::record(crate::gpu::GpuEvent::Memset, self.size, || unsafe {
                    (memset_fn)(self.ptr.as_ptr() as *mut c_void, 0, self.size);
                });
            }
            #[cfg(feature = "metal")]
            Device::Metal(_) => {
                // Metal zero fill via mtBufferZeroContents (if available)
                // For now, just do a CPU fallback if possible
            }
            _ => {}
        }
    }

    /// Copy data from a slice.
    fn copy_from_slice(&mut self, data: &[u8]) -> Result<()> {
        if data.len() != self.size {
            return Err(FerrumError::InternalError {
                message: format!(
                    "Copy size mismatch: expected {} bytes, got {}",
                    self.size,
                    data.len()
                ),
            });
        }

        match self.device {
            Device::Cpu => {
                // SAFETY: We've verified the sizes match
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), self.as_mut_ptr(), self.size);
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                // CUDA copy via cuMemcpyHtoD
                use std::ffi::c_void;
                type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
                let copy_fn: CuMemcpyHtoDFn = unsafe {
                    let lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();
                    let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);
                    if lib.is_null() {
                        return Err(FerrumError::NotImplemented {
                            feature: "CUDA copy".to_string(),
                        });
                    }
                    let ptr = libc::dlsym(lib, std::ffi::CString::new("cuMemcpyHtoD_v2").unwrap().as_ptr());
                    if ptr.is_null() {
                        return Err(FerrumError::NotImplemented {
                            feature: "CUDA copy".to_string(),
                        });
                    }
                    std::mem::transmute(ptr)
                };
                crate::gpu::note(crate::gpu::GpuEvent::SymbolLookup, 0);
                crate::gpu::record(crate::gpu::GpuEvent::HostToDevice, self.size, || unsafe {
                    (copy_fn)(self.ptr.as_ptr() as u64, data.as_ptr() as *const c_void, self.size);
                });
            }
            #[cfg(feature = "metal")]
            Device::Metal(_) => {
                // Metal copy via mtBufferContents + memcpy
                // For now, this is not implemented
            }
            _ => {}
        }

        Ok(())
    }

    /// Clone the storage data.
    fn clone_data(&self) -> Result<Self> {
        let mut new_storage = Self::new(self.size, self.device)?;

        if self.size > 0 {
            match self.device {
                Device::Cpu => {
                    // SAFETY: Both storages have the same size
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            self.as_ptr(),
                            new_storage.as_mut_ptr(),
                            self.size,
                        );
                    }
                }
                #[cfg(feature = "cuda")]
                Device::Cuda(_) => {
                    // CUDA clone via cuMemcpyDtoD

                    type CuMemcpyDtoDFn = unsafe extern "C" fn(u64, u64, usize) -> i32;
                    let copy_fn: CuMemcpyDtoDFn = unsafe {
                        let lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();
                        let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);
                        if lib.is_null() {
                            return Err(FerrumError::NotImplemented {
                                feature: "CUDA clone".to_string(),
                            });
                        }
                    let ptr = libc::dlsym(lib, std::ffi::CString::new("cuMemcpyDtoD_v2").unwrap().as_ptr());
                        if ptr.is_null() {
                            return Err(FerrumError::NotImplemented {
                                feature: "CUDA clone".to_string(),
                            });
                        }
                        std::mem::transmute(ptr)
                    };
                    crate::gpu::note(crate::gpu::GpuEvent::SymbolLookup, 0);
                    crate::gpu::record(crate::gpu::GpuEvent::DeviceToDevice, self.size, || unsafe {
                        (copy_fn)(new_storage.ptr.as_ptr() as u64, self.ptr.as_ptr() as u64, self.size);
                    });
                }
                #[cfg(feature = "metal")]
                Device::Metal(_) => {
                    // Metal clone not implemented
                    return Err(FerrumError::NotImplemented {
                        feature: "Metal clone".to_string(),
                    });
                }
                _ => {}
            }
        }

        Ok(new_storage)
    }
}

impl Drop for StorageInner {
    fn drop(&mut self) {
        if self.capacity == 0 {
            return;
        }

        match self.device {
            Device::Cpu => {
                let allocator = CpuAllocator;
                // SAFETY: This memory was allocated by CpuAllocator with the same capacity
                unsafe {
                    allocator.deallocate(self.ptr.as_ptr(), self.capacity);
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(device_id) => {
                let ptr = self.ptr.as_ptr() as u64;
                cuda_cache::count_release(self.capacity);
                if cuda_cache::enabled() {
                    // Back to the free list for the next buffer of this size.
                    cuda_cache::put(device_id, self.capacity, ptr);
                } else if let Some(fns) = CUDA_FNS.get() {
                    crate::gpu::record(crate::gpu::GpuEvent::Free, self.capacity, || unsafe {
                        (fns.cu_mem_free)(ptr)
                    });
                    cuda_cache::count_free(self.capacity);
                }
            }
            #[cfg(feature = "metal")]
            Device::Metal(_) => {
                // Metal memory deallocation via MTLBuffer release
                // For now, this would leak memory on Metal,
                // but we prevent allocation on Metal anyway.
            }
            _ => {}
        }
    }
}

/// Reference-counted tensor storage.
///
/// Storage is the backing memory for one or more tensors. It provides:
/// - Thread-safe reference counting (via Arc)
/// - Read/write locking for safe concurrent access
/// - Copy-on-write semantics via `make_unique`
///
/// ## Example
///
/// ```rust
/// use ferrum_core::storage::Storage;
/// use ferrum_core::device::Device;
///
/// let storage = Storage::zeros(1024, Device::Cpu).unwrap();
/// assert_eq!(storage.size(), 1024);
/// ```
#[derive(Clone)]
pub struct Storage {
    inner: Arc<RwLock<StorageInner>>,
}

impl Storage {
    /// True if both handles point at the same buffer. Locking one buffer twice
    /// (read and write) from the same thread deadlocks, so callers check this first.
    pub fn same_buffer(&self, other: &Storage) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Lock `dst` for writing and `src` for reading, always in the same global
    /// order (by lock address), so two threads running `a op= b` and `b op= a`
    /// cannot each hold one lock while waiting for the other.
    ///
    /// # Panics
    ///
    /// Panics if both handles share one buffer: that would lock one `RwLock`
    /// twice and deadlock. Callers copy the source first (see `same_buffer`).
    pub fn lock_write_read<'a, T: bytemuck::Pod>(
        dst: &'a Storage,
        src: &'a Storage,
    ) -> (StorageWriteGuard<'a, T>, StorageReadGuard<'a, T>) {
        assert!(
            !dst.same_buffer(src),
            "lock_write_read: source and destination share a buffer"
        );
        if Arc::as_ptr(&dst.inner) < Arc::as_ptr(&src.inner) {
            let w = dst.write_as::<T>();
            let r = src.read_as::<T>();
            (w, r)
        } else {
            let r = src.read_as::<T>();
            let w = dst.write_as::<T>();
            (w, r)
        }
    }

    /// Create uninitialized storage of the given size.
    ///
    /// # Warning
    ///
    /// The contents are uninitialized and must be written before reading.
    pub fn uninit(size: usize, device: Device) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(RwLock::new(StorageInner::new(size, device)?)),
        })
    }

    /// Create zero-filled storage.
    pub fn zeros(size: usize, device: Device) -> Result<Self> {
        let storage = Self::uninit(size, device)?;
        storage.inner.write().zero_fill();
        Ok(storage)
    }

    /// Create storage from a byte slice.
    pub fn from_bytes(data: &[u8], device: Device) -> Result<Self> {
        let storage = Self::uninit(data.len(), device)?;
        storage.inner.write().copy_from_slice(data)?;
        Ok(storage)
    }

    /// Create storage from typed data.
    pub fn from_slice<T: bytemuck::Pod>(data: &[T], device: Device) -> Result<Self> {
        let bytes = bytemuck::cast_slice(data);
        Self::from_bytes(bytes, device)
    }

    /// Get the size in bytes.
    #[inline]
    pub fn size(&self) -> usize {
        self.inner.read_recursive().size
    }

    /// Get the device.
    #[inline]
    pub fn device(&self) -> Device {
        self.inner.read_recursive().device
    }

    /// Check if this storage has a unique reference (not shared).
    #[inline]
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }

    /// Get the reference count.
    #[inline]
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Ensure this storage has a unique reference.
    ///
    /// If shared, creates a copy of the data.
    /// Returns `true` if a copy was made.
    pub fn make_unique(&mut self) -> Result<bool> {
        if self.is_unique() {
            return Ok(false);
        }

        let new_inner = self.inner.read_recursive().clone_data()?;
        self.inner = Arc::new(RwLock::new(new_inner));
        Ok(true)
    }

    /// Raw device/host address of the buffer, as u64.
    ///
    /// For `Device::Cuda` storage this is a CUDA device pointer suitable
    /// for kernel launches; it must never be dereferenced on the host.
    #[inline]
    pub fn device_ptr(&self) -> u64 {
        self.inner.read_recursive().ptr.as_ptr() as u64
    }

    /// Copy `dst.len()` bytes starting at `byte_offset` into host memory.
    ///
    /// Works for both CPU storage (memcpy) and CUDA storage
    /// (`cuMemcpyDtoH`). This is the only sanctioned way to read CUDA
    /// storage contents from the host.
    pub fn copy_to_host(&self, dst: &mut [u8], byte_offset: usize) -> Result<()> {
        let inner = self.inner.read_recursive();
        if byte_offset + dst.len() > inner.size {
            return Err(FerrumError::InternalError {
                message: format!(
                    "copy_to_host out of range: offset {} + len {} > size {}",
                    byte_offset,
                    dst.len(),
                    inner.size
                ),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }

        match inner.device {
            Device::Cpu => {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        inner.as_ptr().add(byte_offset),
                        dst.as_mut_ptr(),
                        dst.len(),
                    );
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                type CuMemcpyDtoHFn =
                    unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> i32;
                let copy_fn: CuMemcpyDtoHFn = unsafe {
                    let lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();
                    let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);
                    if lib.is_null() {
                        return Err(FerrumError::NotImplemented {
                            feature: "CUDA copy_to_host: libcuda.so.1 not found".to_string(),
                        });
                    }
                    let ptr = libc::dlsym(
                        lib,
                        std::ffi::CString::new("cuMemcpyDtoH_v2").unwrap().as_ptr(),
                    );
                    if ptr.is_null() {
                        return Err(FerrumError::NotImplemented {
                            feature: "CUDA copy_to_host: cuMemcpyDtoH_v2 not found".to_string(),
                        });
                    }
                    std::mem::transmute(ptr)
                };
                let src = inner.ptr.as_ptr() as u64 + byte_offset as u64;
                crate::gpu::note(crate::gpu::GpuEvent::SymbolLookup, 0);
                let len = dst.len();
                let result = crate::gpu::record(crate::gpu::GpuEvent::DeviceToHost, len, || unsafe {
                    (copy_fn)(dst.as_mut_ptr() as *mut std::ffi::c_void, src, len)
                });
                if result != 0 {
                    return Err(FerrumError::InternalError {
                        message: format!("cuMemcpyDtoH failed: {result}"),
                    });
                }
                Ok(())
            }
            other => Err(FerrumError::NotImplemented {
                feature: format!("copy_to_host on {:?}", other),
            }),
        }
    }

    /// Copy `src.len()` bytes from host memory into the buffer at
    /// `byte_offset`. Works for CPU (memcpy) and CUDA (`cuMemcpyHtoD`).
    pub fn copy_from_host(&self, src: &[u8], byte_offset: usize) -> Result<()> {
        let inner = self.inner.write();
        if byte_offset + src.len() > inner.size {
            return Err(FerrumError::InternalError {
                message: format!(
                    "copy_from_host out of range: offset {} + len {} > size {}",
                    byte_offset,
                    src.len(),
                    inner.size
                ),
            });
        }
        if src.is_empty() {
            return Ok(());
        }

        match inner.device {
            Device::Cpu => {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        inner.ptr.as_ptr().add(byte_offset),
                        src.len(),
                    );
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                type CuMemcpyHtoDFn =
                    unsafe extern "C" fn(u64, *const std::ffi::c_void, usize) -> i32;
                let copy_fn: CuMemcpyHtoDFn = unsafe {
                    let lib_name = std::ffi::CString::new("libcuda.so.1").unwrap();
                    let lib = libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW);
                    if lib.is_null() {
                        return Err(FerrumError::NotImplemented {
                            feature: "CUDA copy_from_host: libcuda.so.1 not found".to_string(),
                        });
                    }
                    let ptr = libc::dlsym(
                        lib,
                        std::ffi::CString::new("cuMemcpyHtoD_v2").unwrap().as_ptr(),
                    );
                    if ptr.is_null() {
                        return Err(FerrumError::NotImplemented {
                            feature: "CUDA copy_from_host: cuMemcpyHtoD_v2 not found".to_string(),
                        });
                    }
                    std::mem::transmute(ptr)
                };
                let dst = inner.ptr.as_ptr() as u64 + byte_offset as u64;
                crate::gpu::note(crate::gpu::GpuEvent::SymbolLookup, 0);
                let result = crate::gpu::record(crate::gpu::GpuEvent::HostToDevice, src.len(), || unsafe {
                    (copy_fn)(dst, src.as_ptr() as *const std::ffi::c_void, src.len())
                });
                if result != 0 {
                    return Err(FerrumError::InternalError {
                        message: format!("cuMemcpyHtoD failed: {result}"),
                    });
                }
                Ok(())
            }
            other => Err(FerrumError::NotImplemented {
                feature: format!("copy_from_host on {:?}", other),
            }),
        }
    }

    /// Read data as a typed slice.
    ///
    /// Read locks are recursive: a thread that already holds a read lock on this
    /// buffer (for example `x.mul(&x)`) gets a second one even while a writer on
    /// another thread is queued. A fair read would wait behind that writer, and the
    /// writer waits for the first read, so the two threads would deadlock.
    ///
    /// # Panics
    ///
    /// Panics if the size is not aligned to `T`.
    pub fn read_as<T: bytemuck::Pod>(&self) -> StorageReadGuard<'_, T> {
        StorageReadGuard {
            guard: self.inner.read_recursive(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Write data as a typed slice.
    ///
    /// # Panics
    ///
    /// Panics if the size is not aligned to `T`.
    pub fn write_as<T: bytemuck::Pod>(&self) -> StorageWriteGuard<'_, T> {
        StorageWriteGuard {
            guard: self.inner.write(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Get raw pointer for read access (use with caution).
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - The storage is not modified while this pointer is in use
    /// - The pointer is not used after the storage is dropped
    #[inline]
    pub unsafe fn as_ptr(&self) -> *const u8 {
        self.inner.read_recursive().as_ptr()
    }

    /// Get raw pointer for write access (use with caution).
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - The storage is uniquely owned (call `make_unique` first)
    /// - No other references to the data exist
    /// - The pointer is not used after the storage is dropped
    #[inline]
    pub unsafe fn as_mut_ptr(&self) -> *mut u8 {
        self.inner.write().as_mut_ptr()
    }
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.read_recursive();
        f.debug_struct("Storage")
            .field("size", &inner.size)
            .field("device", &inner.device)
            .field("ref_count", &Arc::strong_count(&self.inner))
            .finish()
    }
}

/// RAII guard for reading storage as typed data.
pub struct StorageReadGuard<'a, T: bytemuck::Pod> {
    guard: parking_lot::RwLockReadGuard<'a, StorageInner>,
    _marker: std::marker::PhantomData<T>,
}

impl<'a, T: bytemuck::Pod> StorageReadGuard<'a, T> {
    /// Get the data as a slice.
    pub fn as_slice(&self) -> &[T] {
        if self.guard.size == 0 {
            return &[];
        }
        // SAFETY: Storage ensures proper alignment and the lock ensures exclusive access
        unsafe {
            let ptr = self.guard.as_ptr() as *const T;
            let len = self.guard.size / std::mem::size_of::<T>();
            std::slice::from_raw_parts(ptr, len)
        }
    }
}

impl<'a, T: bytemuck::Pod> std::ops::Deref for StorageReadGuard<'a, T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// RAII guard for writing storage as typed data.
pub struct StorageWriteGuard<'a, T: bytemuck::Pod> {
    guard: parking_lot::RwLockWriteGuard<'a, StorageInner>,
    _marker: std::marker::PhantomData<T>,
}

impl<'a, T: bytemuck::Pod> StorageWriteGuard<'a, T> {
    /// Get the data as a slice.
    pub fn as_slice(&self) -> &[T] {
        if self.guard.size == 0 {
            return &[];
        }
        // SAFETY: Storage ensures proper alignment and the lock ensures exclusive access
        unsafe {
            let ptr = self.guard.as_ptr() as *const T;
            let len = self.guard.size / std::mem::size_of::<T>();
            std::slice::from_raw_parts(ptr, len)
        }
    }

    /// Get the data as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.guard.size == 0 {
            return &mut [];
        }
        // SAFETY: Storage ensures proper alignment and we have exclusive write access
        unsafe {
            let ptr = self.guard.as_mut_ptr() as *mut T;
            let len = self.guard.size / std::mem::size_of::<T>();
            std::slice::from_raw_parts_mut(ptr, len)
        }
    }
}

impl<'a, T: bytemuck::Pod> std::ops::Deref for StorageWriteGuard<'a, T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a, T: bytemuck::Pod> std::ops::DerefMut for StorageWriteGuard<'a, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

#[cfg(test)]
#[allow(clippy::approx_constant)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_cache_rounds_sizes_into_shared_free_lists() {
        use super::cuda_cache::round;
        assert_eq!(round(1), 512);
        assert_eq!(round(512), 512);
        assert_eq!(round(513), 1024);
        assert_eq!(round(1 << 20), 1 << 20);
        assert_eq!(round((1 << 20) + 1), 2 << 20);
        for size in [1usize, 4, 1000, 65_536, 532_480, 3_000_000] {
            assert!(round(size) >= size);
            assert_eq!(round(round(size)), round(size), "rounding is idempotent");
        }
    }

    #[test]
    fn gpu_stats_subtract_per_event() {
        use crate::gpu::{note, stats, GpuEvent};
        let before = stats();
        note(GpuEvent::HostToDevice, 100);
        note(GpuEvent::HostToDevice, 28);
        let d = stats() - before;
        // Other tests may run concurrently and add their own events.
        assert!(d.count(GpuEvent::HostToDevice) >= 2);
        assert!(d.bytes(GpuEvent::HostToDevice) >= 128);
    }

    #[test]
    fn test_storage_creation() {
        let storage = Storage::zeros(1024, Device::Cpu).unwrap();
        assert_eq!(storage.size(), 1024);
        assert!(storage.device().is_cpu());
    }

    #[test]
    fn test_storage_from_slice() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let storage = Storage::from_slice(&data, Device::Cpu).unwrap();

        let read = storage.read_as::<f32>();
        assert_eq!(read.as_slice(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_storage_write() {
        let storage = Storage::zeros(16, Device::Cpu).unwrap();

        {
            let mut write = storage.write_as::<f32>();
            write[0] = 42.0;
            write[1] = 3.14;
        }

        let read = storage.read_as::<f32>();
        assert_eq!(read[0], 42.0);
        assert_eq!(read[1], 3.14);
    }

    #[test]
    fn test_storage_sharing() {
        let storage1 = Storage::zeros(1024, Device::Cpu).unwrap();
        let storage2 = storage1.clone();

        assert_eq!(storage1.ref_count(), 2);
        assert_eq!(storage2.ref_count(), 2);
        assert!(!storage1.is_unique());
    }

    #[test]
    fn test_storage_make_unique() {
        let storage1 = Storage::zeros(16, Device::Cpu).unwrap();
        let mut storage2 = storage1.clone();

        // Write to storage1
        storage1.write_as::<f32>()[0] = 42.0;

        // Make storage2 unique (creates a copy)
        let copied = storage2.make_unique().unwrap();
        assert!(copied);
        assert!(storage2.is_unique());

        // storage2 should have the copied data
        assert_eq!(storage2.read_as::<f32>()[0], 42.0);

        // Modifying storage2 shouldn't affect storage1
        storage2.write_as::<f32>()[0] = 100.0;
        assert_eq!(storage1.read_as::<f32>()[0], 42.0);
        assert_eq!(storage2.read_as::<f32>()[0], 100.0);
    }

    #[test]
    fn test_empty_storage() {
        let storage = Storage::zeros(0, Device::Cpu).unwrap();
        assert_eq!(storage.size(), 0);
        assert_eq!(storage.read_as::<f32>().as_slice().len(), 0);
    }
}
