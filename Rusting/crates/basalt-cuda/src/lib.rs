//! Dynamic CUDA driver + NVRTC runtime for the Rusting engine (Phase R5).
//!
//! Nothing here links against the CUDA import libraries at build time. `nvcuda.dll` and the
//! toolkit's `nvrtc64_*.dll` are loaded at runtime, NVRTC compiles kernel source to PTX for SM86
//! (cached on disk by source hash + architecture), and the CUDA driver loads the PTX into a
//! module. This keeps the Rust binary buildable on a machine without CUDA and lets the engine
//! choose the toolkit's NVRTC at run time (`BASALT_NVRTC_DLL`, else `CUDA_PATH`, else the default
//! NVIDIA toolkit directory).

#![allow(non_snake_case)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::rc::Rc;

pub type CudaResult<T> = Result<T, String>;

// ---------------------------------------------------------------------------------------------
// Windows dynamic library loading

#[cfg(windows)]
mod sys {
    use std::ffi::{c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    pub type HMODULE = *mut c_void;
    pub type FARPROC = *const c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn LoadLibraryW(name: *const u16) -> HMODULE;
        pub fn GetProcAddress(module: HMODULE, name: *const c_char) -> FARPROC;
        pub fn FreeLibrary(module: HMODULE) -> i32;
    }

    pub struct SharedLib {
        pub handle: HMODULE,
        pub path: String,
    }

    impl SharedLib {
        pub fn load(path: &Path) -> Result<Self, String> {
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if handle.is_null() {
                return Err(format!("cannot load DLL {}", path.display()));
            }
            Ok(Self { handle, path: path.display().to_string() })
        }

        /// # Safety
        /// The caller must pick the right function pointer type for `name`.
        pub unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
            let cname = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
            let proc = unsafe { GetProcAddress(self.handle, cname.as_ptr()) };
            if proc.is_null() {
                return Err(format!("{} has no export {name}", self.path));
            }
            if std::mem::size_of::<T>() != std::mem::size_of::<usize>() {
                return Err(format!("symbol {name}: invalid function pointer size"));
            }
            Ok(unsafe { std::mem::transmute_copy(&proc) })
        }
    }

    impl Drop for SharedLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    FreeLibrary(self.handle);
                }
            }
        }
    }
}

#[cfg(not(windows))]
mod sys {
    use std::path::Path;

    pub struct SharedLib {
        pub path: String,
    }

    impl SharedLib {
        pub fn load(path: &Path) -> Result<Self, String> {
            Err(format!("dynamic CUDA loading is implemented for Windows only (asked for {})", path.display()))
        }
        pub unsafe fn symbol<T: Copy>(&self, _name: &str) -> Result<T, String> {
            Err(format!("dynamic CUDA loading is implemented for Windows only ({})", self.path))
        }
    }
}

use sys::SharedLib;

// ---------------------------------------------------------------------------------------------
// CUDA driver API

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUdeviceptr = u64;

#[derive(Clone, Copy)]
struct CuDriver {
    cuInit: unsafe extern "system" fn(u32) -> CUresult,
    cuDeviceGet: unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetName: unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDeviceTotalMem_v2: unsafe extern "system" fn(*mut usize, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRetain: unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRelease_v2: unsafe extern "system" fn(CUdevice) -> CUresult,
    cuCtxSetCurrent: unsafe extern "system" fn(CUcontext) -> CUresult,
    cuMemAlloc_v2: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemcpyDtoD_v2: unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    cuMemsetD8_v2: unsafe extern "system" fn(CUdeviceptr, u8, usize) -> CUresult,
    cuModuleLoadDataEx:
        unsafe extern "system" fn(*mut CUmodule, *const c_void, u32, *mut c_int, *mut *const c_void) -> CUresult,
    cuModuleUnload: unsafe extern "system" fn(CUmodule) -> CUresult,
    cuModuleGetFunction: unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuLaunchKernel: unsafe extern "system" fn(
        CUfunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    cuCtxSynchronize: unsafe extern "system" fn() -> CUresult,
    cuMemHostAlloc: unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> CUresult,
    cuMemFreeHost: unsafe extern "system" fn(*mut c_void) -> CUresult,
    cuMemGetInfo_v2: unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
    cuGetErrorString: unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult,
}

impl CuDriver {
    unsafe fn load(lib: &SharedLib) -> Result<Self, String> {
        Ok(Self {
            cuInit: unsafe { lib.symbol("cuInit")? },
            cuDeviceGet: unsafe { lib.symbol("cuDeviceGet")? },
            cuDeviceGetName: unsafe { lib.symbol("cuDeviceGetName")? },
            cuDeviceTotalMem_v2: unsafe { lib.symbol("cuDeviceTotalMem_v2")? },
            cuDevicePrimaryCtxRetain: unsafe { lib.symbol("cuDevicePrimaryCtxRetain")? },
            cuDevicePrimaryCtxRelease_v2: unsafe { lib.symbol("cuDevicePrimaryCtxRelease_v2")? },
            cuCtxSetCurrent: unsafe { lib.symbol("cuCtxSetCurrent")? },
            cuMemAlloc_v2: unsafe { lib.symbol("cuMemAlloc_v2")? },
            cuMemFree_v2: unsafe { lib.symbol("cuMemFree_v2")? },
            cuMemcpyHtoD_v2: unsafe { lib.symbol("cuMemcpyHtoD_v2")? },
            cuMemcpyDtoH_v2: unsafe { lib.symbol("cuMemcpyDtoH_v2")? },
            cuMemcpyDtoD_v2: unsafe { lib.symbol("cuMemcpyDtoD_v2")? },
            cuMemsetD8_v2: unsafe { lib.symbol("cuMemsetD8_v2")? },
            cuModuleLoadDataEx: unsafe { lib.symbol("cuModuleLoadDataEx")? },
            cuModuleUnload: unsafe { lib.symbol("cuModuleUnload")? },
            cuModuleGetFunction: unsafe { lib.symbol("cuModuleGetFunction")? },
            cuLaunchKernel: unsafe { lib.symbol("cuLaunchKernel")? },
            cuCtxSynchronize: unsafe { lib.symbol("cuCtxSynchronize")? },
            cuMemHostAlloc: unsafe { lib.symbol("cuMemHostAlloc")? },
            cuMemFreeHost: unsafe { lib.symbol("cuMemFreeHost")? },
            cuMemGetInfo_v2: unsafe { lib.symbol("cuMemGetInfo_v2")? },
            cuGetErrorString: unsafe { lib.symbol("cuGetErrorString")? },
        })
    }

    fn error_string(&self, code: CUresult) -> String {
        let mut p: *const c_char = std::ptr::null();
        unsafe {
            (self.cuGetErrorString)(code, &mut p);
        }
        if p.is_null() {
            format!("CUDA driver error {code}")
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    fn check(&self, code: CUresult, what: &str) -> CudaResult<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("{what}: {} (driver code {code})", self.error_string(code)))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// NVRTC

type NvrtcResult = c_int;

#[derive(Clone, Copy)]
struct Nvrtc {
    nvrtcCreateProgram: unsafe extern "system" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    nvrtcCompileProgram: unsafe extern "system" fn(*mut c_void, c_int, *const *const c_char) -> NvrtcResult,
    nvrtcGetProgramLogSize: unsafe extern "system" fn(*mut c_void, *mut usize) -> NvrtcResult,
    nvrtcGetProgramLog: unsafe extern "system" fn(*mut c_void, *mut c_char) -> NvrtcResult,
    nvrtcGetPTXSize: unsafe extern "system" fn(*mut c_void, *mut usize) -> NvrtcResult,
    nvrtcGetPTX: unsafe extern "system" fn(*mut c_void, *mut c_char) -> NvrtcResult,
    nvrtcDestroyProgram: unsafe extern "system" fn(*mut *mut c_void) -> NvrtcResult,
    nvrtcVersion: unsafe extern "system" fn(*mut c_int, *mut c_int) -> NvrtcResult,
}

impl Nvrtc {
    unsafe fn load(lib: &SharedLib) -> Result<Self, String> {
        Ok(Self {
            nvrtcCreateProgram: unsafe { lib.symbol("nvrtcCreateProgram")? },
            nvrtcCompileProgram: unsafe { lib.symbol("nvrtcCompileProgram")? },
            nvrtcGetProgramLogSize: unsafe { lib.symbol("nvrtcGetProgramLogSize")? },
            nvrtcGetProgramLog: unsafe { lib.symbol("nvrtcGetProgramLog")? },
            nvrtcGetPTXSize: unsafe { lib.symbol("nvrtcGetPTXSize")? },
            nvrtcGetPTX: unsafe { lib.symbol("nvrtcGetPTX")? },
            nvrtcDestroyProgram: unsafe { lib.symbol("nvrtcDestroyProgram")? },
            nvrtcVersion: unsafe { lib.symbol("nvrtcVersion")? },
        })
    }

    fn version(&self) -> (i32, i32) {
        let (mut a, mut b) = (0, 0);
        unsafe {
            (self.nvrtcVersion)(&mut a, &mut b);
        }
        (a, b)
    }
}

fn find_nvrtc_dll() -> CudaResult<PathBuf> {
    if let Some(p) = std::env::var_os("BASALT_NVRTC_DLL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    // Prefer the NVRTC DLLs bundled beside this executable (build.bat copies them there).
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for e in entries.flatten() {
                    let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                    if name.starts_with("nvrtc64") && name.ends_with(".dll") {
                        return Ok(e.path());
                    }
                }
            }
        }
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("CUDA_PATH") {
        roots.push(PathBuf::from(p));
    }
    let default = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(entries) = std::fs::read_dir(&default) {
        for e in entries.flatten() {
            roots.push(e.path());
        }
    }
    for root in roots {
        for sub in ["bin\\x64", "bin"] {
            let dir = root.join(sub);
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("nvrtc64") && name.ends_with(".dll") {
                    return Ok(e.path());
                }
            }
        }
    }
    Err("cannot find nvrtc64*.dll (set BASALT_NVRTC_DLL or CUDA_PATH)".into())
}

// ---------------------------------------------------------------------------------------------
// Device, buffers, programs, launch

struct DeviceInner {
    driver: CuDriver,
    nvrtc: Nvrtc,
    _context: CUcontext,
    device: CUdevice,
    name: String,
    total_mem: usize,
    _driver_lib: SharedLib,
    _nvrtc_libs: Vec<SharedLib>,
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.driver.cuDevicePrimaryCtxRelease_v2)(self.device);
        }
    }
}

#[derive(Clone)]
pub struct Device {
    inner: Rc<DeviceInner>,
}

impl Device {
    /// Opens `nvcuda.dll` + NVRTC, initialises CUDA and makes device `BASALT_CUDA_DEVICE` (default
    /// 0) current. The driver's primary context is used so nothing else in the process is
    /// disturbed.
    pub fn new() -> CudaResult<Self> {
        #[cfg(not(windows))]
        {
            return Err("CUDA dynamic loader is implemented for Windows only".into());
        }
        #[cfg(windows)]
        {
            let driver_path = PathBuf::from("nvcuda.dll");
            let driver_lib = SharedLib::load(&driver_path)?;
            let driver = unsafe { CuDriver::load(&driver_lib)? };
            let nvrtc_path = find_nvrtc_dll()?;
            let mut nvrtc_libs = Vec::new();
            // NVRTC loads its builtins DLL by bare name; preload the siblings from the toolkit
            // directory so the Windows loader finds them without modifying PATH.
            if let Some(dir) = nvrtc_path.parent() {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    let mut siblings: Vec<PathBuf> = entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            let n = p.file_name().map(|x| x.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                            n.starts_with("nvrtc-builtins") && n.ends_with(".dll")
                                || n.starts_with("nvjitlink") && n.ends_with(".dll")
                        })
                        .collect();
                    siblings.sort();
                    for p in siblings {
                        if let Ok(lib) = SharedLib::load(&p) {
                            nvrtc_libs.push(lib);
                        }
                    }
                }
            }
            let nvrtc_lib = SharedLib::load(&nvrtc_path)?;
            let nvrtc = unsafe { Nvrtc::load(&nvrtc_lib)? };
            nvrtc_libs.push(nvrtc_lib);
            unsafe {
                driver.check((driver.cuInit)(0), "cuInit")?;
            }
            let ordinal = std::env::var("BASALT_CUDA_DEVICE")
                .ok()
                .and_then(|v| v.parse::<c_int>().ok())
                .unwrap_or(0);
            let mut device: CUdevice = 0;
            unsafe {
                driver.check((driver.cuDeviceGet)(&mut device, ordinal), "cuDeviceGet")?;
            }
            let mut name_buf = [0i8; 256];
            unsafe {
                driver.check((driver.cuDeviceGetName)(name_buf.as_mut_ptr(), 256, device), "cuDeviceGetName")?;
            }
            let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }.to_string_lossy().into_owned();
            let mut total_mem = 0usize;
            unsafe {
                driver.check((driver.cuDeviceTotalMem_v2)(&mut total_mem, device), "cuDeviceTotalMem")?;
            }
            let mut context: CUcontext = std::ptr::null_mut();
            unsafe {
                driver.check((driver.cuDevicePrimaryCtxRetain)(&mut context, device), "cuDevicePrimaryCtxRetain")?;
                driver.check((driver.cuCtxSetCurrent)(context), "cuCtxSetCurrent")?;
            }
            Ok(Self {
                inner: Rc::new(DeviceInner {
                    driver,
                    nvrtc,
                    _context: context,
                    device,
                    name,
                    total_mem,
                    _driver_lib: driver_lib,
                    _nvrtc_libs: nvrtc_libs,
                }),
            })
        }
    }

    pub fn name(&self) -> &str {
        &self.inner.name
    }

    pub fn total_memory(&self) -> usize {
        self.inner.total_mem
    }

    pub fn nvrtc_version(&self) -> (i32, i32) {
        self.inner.nvrtc.version()
    }

    /// `(free, total)` bytes on the current device.
    pub fn mem_info(&self) -> CudaResult<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            self.inner
                .driver
                .check((self.inner.driver.cuMemGetInfo_v2)(&mut free, &mut total), "cuMemGetInfo")?;
        }
        Ok((free, total))
    }

    pub fn alloc(&self, bytes: usize) -> CudaResult<DeviceBuffer> {
        DeviceBuffer::new(self, bytes)
    }

    /// Page-locked host memory (CU_MEMHOSTALLOC_PORTABLE) for fast host-to-device copies.
    pub fn alloc_pinned(&self, bytes: usize) -> CudaResult<PinnedBuffer> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let want = bytes.max(16);
        unsafe {
            self.inner.driver.check((self.inner.driver.cuMemHostAlloc)(&mut ptr, want, 0x01), "cuMemHostAlloc")?;
        }
        Ok(PinnedBuffer { device: self.inner.clone(), ptr: ptr as *mut u8, bytes: want })
    }

    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> CudaResult<DeviceBuffer> {
        let b = self.alloc(bytes.len().max(1))?;
        b.copy_from_bytes(bytes)?;
        Ok(b)
    }

    pub fn buffer_from_f32(&self, values: &[f32]) -> CudaResult<DeviceBuffer> {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values))
        };
        self.buffer_from_bytes(bytes)
    }

    pub fn buffer_from_u32(&self, values: &[u32]) -> CudaResult<DeviceBuffer> {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values))
        };
        self.buffer_from_bytes(bytes)
    }

    pub fn sync(&self) -> CudaResult<()> {
        unsafe { self.inner.driver.check((self.inner.driver.cuCtxSynchronize)(), "cuCtxSynchronize") }
    }

    /// Compiles `source` with NVRTC to PTX for `compute_<arch>` (default 86), using the on-disk
    /// cache under the session temp directory and loading the result as a module.
    pub fn compile(&self, source: &str, arch: &str) -> CudaResult<Program> {
        self.compile_with_options(source, arch, &[])
    }

    pub fn compile_with_options(&self, source: &str, arch: &str, extra: &[String]) -> CudaResult<Program> {
        let ptx = self.nvrtc_ptx(source, arch, extra)?;
        let mut module: CUmodule = std::ptr::null_mut();
        let mut image = ptx;
        if image.last().copied() != Some(0) {
            image.push(0);
        }
        unsafe {
            let res = (self.inner.driver.cuModuleLoadDataEx)(&mut module, image.as_ptr() as *const c_void, 0, std::ptr::null_mut(), std::ptr::null_mut());
            self.inner.driver.check(res, "cuModuleLoadDataEx")?;
        }
        Ok(Program {
            device: self.inner.clone(),
            module,
            functions: RefCell::new(HashMap::new()),
        })
    }

    fn nvrtc_ptx(&self, source: &str, arch: &str, extra: &[String]) -> CudaResult<Vec<u8>> {
        use std::hash::{Hash, Hasher};
        let arch_flag = format!("--gpu-architecture=compute_{arch}");
        let mut opts: Vec<String> = vec![arch_flag.clone(), "--std=c++17".into()];
        opts.extend(extra.iter().cloned());
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut hasher);
        arch.hash(&mut hasher);
        opts.hash(&mut hasher);
        let key = format!("{:016x}", hasher.finish());
        let cache_dir = std::env::temp_dir().join("granite-ampere-rusting").join("nvrtc");
        let cache_path = cache_dir.join(format!("{key}.ptx"));
        if let Ok(bytes) = std::fs::read(&cache_path) {
            if !bytes.is_empty() {
                return Ok(bytes);
            }
        }

        let c_source = CString::new(source).map_err(|_| "kernel source contains NUL".to_string())?;
        let c_name = CString::new("basalt_kernels.cu").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        unsafe {
            let res = (self.inner.nvrtc.nvrtcCreateProgram)(&mut prog, c_source.as_ptr(), c_name.as_ptr(), 0, std::ptr::null(), std::ptr::null());
            if res != 0 {
                return Err(format!("nvrtcCreateProgram failed ({res})"));
            }
        }
        let c_opts: Vec<CString> = opts.iter().map(|s| CString::new(s.as_str()).unwrap()).collect();
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();
        let compile_res = unsafe { (self.inner.nvrtc.nvrtcCompileProgram)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr()) };
        let log = unsafe {
            let mut n = 0usize;
            (self.inner.nvrtc.nvrtcGetProgramLogSize)(prog, &mut n);
            if n > 0 {
                let mut buf = vec![0i8; n];
                (self.inner.nvrtc.nvrtcGetProgramLog)(prog, buf.as_mut_ptr());
                let c = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
                c
            } else {
                String::new()
            }
        };
        if compile_res != 0 {
            unsafe {
                let mut p = prog;
                (self.inner.nvrtc.nvrtcDestroyProgram)(&mut p);
            }
            return Err(format!("NVRTC compilation failed ({compile_res}):\n{log}"));
        }
        let mut ptx = Vec::new();
        let get_res = unsafe {
            let mut n = 0usize;
            let r = (self.inner.nvrtc.nvrtcGetPTXSize)(prog, &mut n);
            if r == 0 && n > 0 {
                ptx.resize(n, 0u8);
                let r2 = (self.inner.nvrtc.nvrtcGetPTX)(prog, ptx.as_mut_ptr() as *mut c_char);
                if r2 != 0 {
                    r2
                } else {
                    0
                }
            } else {
                r
            }
        };
        unsafe {
            let mut p = prog;
            (self.inner.nvrtc.nvrtcDestroyProgram)(&mut p);
        }
        if get_res != 0 {
            return Err(format!("NVRTC PTX extraction failed ({get_res}):\n{log}"));
        }
        if !ptx.is_empty() && *ptx.last().unwrap() != 0 {
            ptx.push(0);
        }
        let _ = std::fs::create_dir_all(&cache_dir);
        let _ = std::fs::write(&cache_path, &ptx);
        Ok(ptx)
    }

    pub fn launch(&self, function: Function, grid: (u32, u32, u32), block: (u32, u32, u32), args: &[Arg]) -> CudaResult<()> {
        let mut slots: Vec<[u8; 8]> = args.iter().map(|a| a.slot()).collect();
        let mut params: Vec<*mut c_void> = slots.iter_mut().map(|s| s.as_mut_ptr() as *mut c_void).collect();
        let res = unsafe {
            (self.inner.driver.cuLaunchKernel)(
                function.0 as CUfunction,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                std::ptr::null_mut(),
                if params.is_empty() { std::ptr::null_mut() } else { params.as_mut_ptr() },
                std::ptr::null_mut(),
            )
        };
        self.inner.driver.check(res, "cuLaunchKernel")
    }
}

/// One kernel argument. All scalar types are passed in an 8-byte slot; the driver reads the
/// size the kernel signature declares.
#[derive(Debug, Clone, Copy)]
pub enum Arg {
    Ptr(u64),
    U64(u64),
    I32(i32),
    U32(u32),
    F32(f32),
    F64(f64),
}

impl Arg {
    fn slot(self) -> [u8; 8] {
        let mut b = [0u8; 8];
        match self {
            Arg::Ptr(v) | Arg::U64(v) => b.copy_from_slice(&v.to_ne_bytes()),
            Arg::I32(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
            Arg::U32(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
            Arg::F32(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
            Arg::F64(v) => b.copy_from_slice(&v.to_ne_bytes()),
        }
        b
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Function(u64);

pub struct Program {
    device: Rc<DeviceInner>,
    module: CUmodule,
    functions: RefCell<HashMap<String, Function>>,
}

impl Program {
    pub fn function(&self, name: &str) -> CudaResult<Function> {
        if let Some(f) = self.functions.borrow().get(name) {
            return Ok(*f);
        }
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut f: CUfunction = std::ptr::null_mut();
        unsafe {
            let res = (self.device.driver.cuModuleGetFunction)(&mut f, self.module, cname.as_ptr());
            self.device.driver.check(res, &format!("cuModuleGetFunction({name})"))?;
        }
        let func = Function(f as u64);
        self.functions.borrow_mut().insert(name.to_string(), func);
        Ok(func)
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.device.driver.cuModuleUnload)(self.module);
            }
        }
    }
}

pub struct PinnedBuffer {
    device: Rc<DeviceInner>,
    ptr: *mut u8,
    bytes: usize,
}

impl PinnedBuffer {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
    pub fn len_bytes(&self) -> usize { self.bytes }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.device.driver.cuMemFreeHost)(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct DeviceBuffer {
    device: Rc<DeviceInner>,
    ptr: CUdeviceptr,
    bytes: usize,
}

impl DeviceBuffer {
    fn new(device: &Device, bytes: usize) -> CudaResult<Self> {
        let mut ptr: CUdeviceptr = 0;
        let want = bytes.max(1);
        unsafe {
            device.inner.driver.check((device.inner.driver.cuMemAlloc_v2)(&mut ptr, want), "cuMemAlloc")?;
        }
        Ok(Self { device: device.inner.clone(), ptr, bytes: want })
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    pub fn copy_from_bytes(&self, bytes: &[u8]) -> CudaResult<()> {
        if bytes.len() > self.bytes {
            return Err(format!("device buffer is {} B, cannot copy {} B", self.bytes, bytes.len()));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        unsafe {
            self.device.driver.check(
                (self.device.driver.cuMemcpyHtoD_v2)(self.ptr, bytes.as_ptr() as *const c_void, bytes.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    pub fn copy_from_bytes_at(&self, offset: usize, bytes: &[u8]) -> CudaResult<()> {
        let end = offset.checked_add(bytes.len()).ok_or_else(|| "device buffer offset overflow".to_string())?;
        if end > self.bytes {
            return Err(format!("device buffer is {} B, cannot copy {} B at {offset}", self.bytes, bytes.len()));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        unsafe {
            self.device.driver.check(
                (self.device.driver.cuMemcpyHtoD_v2)(self.ptr + offset as u64, bytes.as_ptr() as *const c_void, bytes.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    pub fn copy_from_f32_at(&self, offset: usize, values: &[f32]) -> CudaResult<()> {
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) };
        self.copy_from_bytes_at(offset, bytes)
    }

    pub fn copy_to_f32_at(&self, offset: usize, out: &mut [f32]) -> CudaResult<()> {
        let end = offset.checked_add(out.len() * 4).ok_or_else(|| "device buffer offset overflow".to_string())?;
        if end > self.bytes {
            return Err(format!("device buffer is {} B, cannot read {} B at {offset}", self.bytes, out.len() * 4));
        }
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        unsafe {
            self.device.driver.check(
                (self.device.driver.cuMemcpyDtoH_v2)(bytes.as_mut_ptr() as *mut c_void, self.ptr + offset as u64, bytes.len()),
                "cuMemcpyDtoH",
            )
        }
    }

    pub fn copy_from_f32(&self, values: &[f32]) -> CudaResult<()> {
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) };
        self.copy_from_bytes(bytes)
    }

    pub fn copy_to_bytes(&self, out: &mut [u8]) -> CudaResult<()> {
        if out.len() > self.bytes {
            return Err(format!("device buffer is {} B, cannot copy out {} B", self.bytes, out.len()));
        }
        if out.is_empty() {
            return Ok(());
        }
        unsafe {
            self.device.driver.check(
                (self.device.driver.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, out.len()),
                "cuMemcpyDtoH",
            )
        }
    }

    pub fn to_vec_f32(&self, count: usize) -> CudaResult<Vec<f32>> {
        if count * 4 > self.bytes {
            return Err(format!("device buffer is {} B, cannot read {count} f32", self.bytes));
        }
        let mut out = vec![0f32; count];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4) };
        self.copy_to_bytes(bytes)?;
        Ok(out)
    }

    pub fn to_vec_u32(&self, count: usize) -> CudaResult<Vec<u32>> {
        if count * 4 > self.bytes {
            return Err(format!("device buffer is {} B, cannot read {count} u32", self.bytes));
        }
        let mut out = vec![0u32; count];
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, count * 4) };
        self.copy_to_bytes(bytes)?;
        Ok(out)
    }

    pub fn copy_from_buffer(&self, src: &DeviceBuffer) -> CudaResult<()> {
        let n = src.bytes.min(self.bytes);
        unsafe {
            self.device.driver.check(
                (self.device.driver.cuMemcpyDtoD_v2)(self.ptr, src.ptr, n),
                "cuMemcpyDtoD",
            )
        }
    }

    pub fn zero(&self) -> CudaResult<()> {
        unsafe {
            self.device.driver.check((self.device.driver.cuMemsetD8_v2)(self.ptr, 0, self.bytes), "cuMemsetD8")
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.device.driver.cuMemFree_v2)(self.ptr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD_KERNEL: &str = r#"
extern "C" __global__ void scale_add(const float* a, const float* b, float* out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * scale + b[i];
}
"#;

    #[test]
    fn nvrtc_compiles_launches_and_caches_ptx() {
        let Ok(dev) = Device::new() else {
            eprintln!("skipping CUDA test: no CUDA device/driver");
            return;
        };
        assert!(dev.name().len() > 0);
        let prog = dev.compile(ADD_KERNEL, "86").expect("compile kernel");
        let f = prog.function("scale_add").expect("function");
        let a = dev.buffer_from_f32(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = dev.buffer_from_f32(&[10.0, 20.0, 30.0, 40.0]).unwrap();
        let out = dev.alloc(4 * 4).unwrap();
        dev.launch(
            f,
            (1, 1, 1),
            (32, 1, 1),
            &[Arg::Ptr(a.ptr()), Arg::Ptr(b.ptr()), Arg::Ptr(out.ptr()), Arg::I32(4), Arg::F32(2.0)],
        )
        .unwrap();
        dev.sync().unwrap();
        assert_eq!(out.to_vec_f32(4).unwrap(), vec![12.0, 24.0, 36.0, 48.0]);
        // Second compile of the same source hits the PTX cache and still launches.
        let prog2 = dev.compile(ADD_KERNEL, "86").unwrap();
        let f2 = prog2.function("scale_add").unwrap();
        dev.launch(
            f2,
            (1, 1, 1),
            (32, 1, 1),
            &[Arg::Ptr(a.ptr()), Arg::Ptr(b.ptr()), Arg::Ptr(out.ptr()), Arg::I32(4), Arg::F32(3.0)],
        )
        .unwrap();
        dev.sync().unwrap();
        assert_eq!(out.to_vec_f32(4).unwrap(), vec![13.0, 26.0, 39.0, 52.0]);
    }

    #[test]
    fn unknown_function_is_an_error() {
        let Ok(dev) = Device::new() else { return };
        let prog = dev.compile(ADD_KERNEL, "86").unwrap();
        assert!(prog.function("not_a_kernel").is_err());
    }
}







