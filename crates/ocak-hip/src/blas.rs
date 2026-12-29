//! Optional in-process rocBLAS FFI for benchmarking/comparison.
//! Loaded dynamically from `librocblas.so*`; no build-time ROCm dependency.
use libloading::Library;
use std::ffi::c_void;

pub const ROCBLAS_STATUS_SUCCESS: i32 = 0;
pub const ROCBLAS_OPERATION_NONE: i32 = 111;
pub const ROCBLAS_OPERATION_TRANSPOSE: i32 = 112;
pub const ROCBLAS_DATATYPE_F16_R: i32 = 150;
pub const ROCBLAS_DATATYPE_F32_R: i32 = 151;
pub const ROCBLAS_DATATYPE_BF16_R: i32 = 168;
pub const ROCBLAS_GEMM_ALGO_STANDARD: i32 = 0;

type CreateHandleFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type DestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> i32;
type SetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type GemmExFn = unsafe extern "C" fn(
    *mut c_void,   // handle
    i32,           // transA
    i32,           // transB
    i32,           // m
    i32,           // n
    i32,           // k
    *const c_void, // alpha
    *const c_void, // a
    i32,           // a_type
    i32,           // lda
    *const c_void, // b
    i32,           // b_type
    i32,           // ldb
    *const c_void, // beta
    *const c_void, // c
    i32,           // c_type
    i32,           // ldc
    *mut c_void,   // d
    i32,           // d_type
    i32,           // ldd
    i32,           // compute_type
    i32,           // algo
    i32,           // solution_index
    u32,           // flags
) -> i32;

pub struct RocBlas {
    _lib: Library,
    create_handle: CreateHandleFn,
    destroy_handle: DestroyHandleFn,
    set_stream: SetStreamFn,
    gemm_ex: GemmExFn,
}

impl RocBlas {
    pub fn load() -> Result<Self, String> {
        let lib = unsafe { Library::new("librocblas.so.5").or_else(|_| Library::new("librocblas.so")) }
            .map_err(|e| format!("librocblas load failed: {e}"))?;
        unsafe {
            let create_handle = *lib
                .get::<CreateHandleFn>(b"rocblas_create_handle")
                .map_err(|e| format!("rocblas_create_handle: {e}"))?;
            let destroy_handle = *lib
                .get::<DestroyHandleFn>(b"rocblas_destroy_handle")
                .map_err(|e| format!("rocblas_destroy_handle: {e}"))?;
            let set_stream = *lib
                .get::<SetStreamFn>(b"rocblas_set_stream")
                .map_err(|e| format!("rocblas_set_stream: {e}"))?;
            let gemm_ex = *lib
                .get::<GemmExFn>(b"rocblas_gemm_ex")
                .map_err(|e| format!("rocblas_gemm_ex: {e}"))?;
            Ok(Self {
                _lib: lib,
                create_handle,
                destroy_handle,
                set_stream,
                gemm_ex,
            })
        }
    }

    pub fn create_handle(&self) -> Result<*mut c_void, i32> {
        let mut h: *mut c_void = std::ptr::null_mut();
        let st = unsafe { (self.create_handle)(&mut h) };
        if st != ROCBLAS_STATUS_SUCCESS {
            Err(st)
        } else {
            Ok(h)
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn set_stream(&self, handle: *mut c_void, stream: *mut c_void) -> i32 {
        unsafe { (self.set_stream)(handle, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn gemm_ex(
        &self,
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        a_type: i32,
        lda: i32,
        b: *const c_void,
        b_type: i32,
        ldb: i32,
        beta: *const c_void,
        c: *mut c_void,
        c_type: i32,
        ldc: i32,
        d: *mut c_void,
        d_type: i32,
        ldd: i32,
        compute_type: i32,
    ) -> i32 {
        unsafe {
            (self.gemm_ex)(
                handle,
                transa,
                transb,
                m,
                n,
                k,
                alpha,
                a,
                a_type,
                lda,
                b,
                b_type,
                ldb,
                beta,
                c,
                c_type,
                ldc,
                d,
                d_type,
                ldd,
                compute_type,
                ROCBLAS_GEMM_ALGO_STANDARD,
                0,
                0,
            )
        }
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn destroy_handle(&self, handle: *mut c_void) {
        unsafe {
            let _ = (self.destroy_handle)(handle);
        }
    }
}
