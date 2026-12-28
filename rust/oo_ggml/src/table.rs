//! The functions of ggml 1.x used here, as its headers declare them, and the one structure read.
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;

use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};

use crate::{fault, Fault};

#[repr(C)]
pub struct Context(c_void);
#[repr(C)]
pub struct Plan(c_void);
#[repr(C)]
pub struct Pool(c_void);
#[repr(C)]
pub struct Backend(c_void);
#[repr(C)]
pub struct Sched(c_void);
#[repr(C)]
pub struct Device(c_void);
#[repr(C)]
pub struct Registry(c_void);
#[repr(C)]
pub struct PoolKind(c_void);

#[repr(C)]
pub struct Crew(c_void);

/// `ggml_threadpool_params`: ggml fills it, and what it wrote is checked before it is used.
#[repr(C)]
pub struct CrewOf {
    pub cores: [bool; 512],
    pub count: c_int,
    pub first: c_int,
    pub watch: u32,
    pub strict: bool,
    pub paused: bool,
}

/// `ggml_init_params`.
#[repr(C)]
pub struct Room {
    pub size: usize,
    pub at: *mut c_void,
    pub no_alloc: bool,
}

/// `ggml_tensor`. Its layout is checked against the library's as it is loaded.
#[repr(C)]
pub struct Tensor {
    pub kind: c_int,
    pub buffer: *mut Pool,
    pub ne: [i64; 4],
    pub nb: [usize; 4],
    pub op: c_int,
    pub params: [i32; 16],
    pub flags: i32,
    pub src: [*mut Tensor; 10],
    pub view_src: *mut Tensor,
    pub view_offs: usize,
    pub data: *mut c_void,
    pub name: [c_char; 64],
    pub extra: *mut c_void,
    pub padding: [c_char; 8],
}

macro_rules! table {
    ($($from:literal $name:ident($($arg:ty),*) $(-> $out:ty)?;)*) => {
        #[allow(clippy::type_complexity)]
        pub struct Table { $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $out)?,)* _held: [Library; 2] }

        impl Table {
            /// # Safety
            /// The two files are the ggml libraries of one build: opening a library runs its code.
            pub unsafe fn open(base: &Path, all: &Path) -> Result<Table, Fault> {
                // SAFETY: as the caller says; each name is one of ggml's headers, taken with the type they give it.
                unsafe {
                    let open = |path: &Path| Library::open(Some(path), RTLD_NOW | RTLD_LOCAL).map_err(|why| Fault(format!("{}: {why}", path.display())));
                    let held = [open(base)?, open(all)?];
                    Ok(Table {
                        $($name: *held[$from].get(concat!(stringify!($name), "\0").as_bytes())
                            .map_err(|_| Fault(concat!("this ggml has no ", stringify!($name)).into()))?,)*
                        _held: held,
                    })
                }
            }
        }
    };
}

table! {
    0 ggml_version() -> *const c_char;
    0 ggml_blck_size(c_int) -> i64;
    0 ggml_type_size(c_int) -> usize;
    0 ggml_tensor_overhead() -> usize;
    0 ggml_graph_overhead_custom(usize, bool) -> usize;
    0 ggml_nbytes(*const Tensor) -> usize;
    0 ggml_init(Room) -> *mut Context;
    0 ggml_free(*mut Context);
    0 ggml_new_tensor(*mut Context, c_int, c_int, *const i64) -> *mut Tensor;
    0 ggml_set_name(*mut Tensor, *const c_char) -> *mut Tensor;
    0 ggml_set_input(*mut Tensor);
    0 ggml_set_output(*mut Tensor);
    0 ggml_mul_mat(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_mul(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_add(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_get_rows(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_set_rows(*mut Context, *mut Tensor, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_rms_norm(*mut Context, *mut Tensor, f32) -> *mut Tensor;
    0 ggml_norm(*mut Context, *mut Tensor, f32) -> *mut Tensor;
    0 ggml_scale(*mut Context, *mut Tensor, f32) -> *mut Tensor;
    0 ggml_silu(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_swiglu_split(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_geglu_split(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_transpose(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_tanh(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_sigmoid(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_softplus(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_soft_max(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_top_k(*mut Context, *mut Tensor, c_int) -> *mut Tensor;
    0 ggml_mul_mat_id(*mut Context, *mut Tensor, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_cont(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_concat(*mut Context, *mut Tensor, *mut Tensor, c_int) -> *mut Tensor;
    0 ggml_ssm_conv(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_gated_delta_net_ext(*mut Context, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, bool) -> *mut Tensor;
    0 ggml_view_4d(*mut Context, *mut Tensor, i64, i64, i64, i64, usize, usize, usize, usize) -> *mut Tensor;
    0 ggml_gelu(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_gelu_erf(*mut Context, *mut Tensor) -> *mut Tensor;
    0 ggml_reshape_4d(*mut Context, *mut Tensor, i64, i64, i64, i64) -> *mut Tensor;
    0 ggml_permute(*mut Context, *mut Tensor, c_int, c_int, c_int, c_int) -> *mut Tensor;
    0 ggml_view_2d(*mut Context, *mut Tensor, i64, i64, usize, usize) -> *mut Tensor;
    0 ggml_cpy(*mut Context, *mut Tensor, *mut Tensor) -> *mut Tensor;
    0 ggml_rope_multi(*mut Context, *mut Tensor, *mut Tensor, *mut Tensor, c_int, *mut c_int, c_int, c_int, f32, f32, f32, f32, f32, f32) -> *mut Tensor;
    0 ggml_rope_ext(*mut Context, *mut Tensor, *mut Tensor, *mut Tensor, c_int, c_int, c_int, f32, f32, f32, f32, f32, f32) -> *mut Tensor;
    0 ggml_flash_attn_ext(*mut Context, *mut Tensor, *mut Tensor, *mut Tensor, *mut Tensor, f32, f32, f32) -> *mut Tensor;
    0 ggml_new_graph_custom(*mut Context, usize, bool) -> *mut Plan;
    0 ggml_build_forward_expand(*mut Plan, *mut Tensor);
    0 ggml_graph_n_nodes(*mut Plan) -> c_int;
    0 ggml_graph_node(*mut Plan, c_int) -> *mut Tensor;
    0 ggml_backend_dev_init(*mut Device, *const c_char) -> *mut Backend;
    0 ggml_backend_dev_backend_reg(*mut Device) -> *mut Registry;
    0 ggml_backend_dev_name(*mut Device) -> *const c_char;
    0 ggml_backend_dev_description(*mut Device) -> *const c_char;
    0 ggml_backend_dev_type(*mut Device) -> c_int;
    0 ggml_backend_dev_memory(*mut Device, *mut usize, *mut usize);
    0 ggml_backend_dev_buffer_type(*mut Device) -> *mut PoolKind;
    0 ggml_backend_dev_host_buffer_type(*mut Device) -> *mut PoolKind;
    0 ggml_threadpool_params_init(*mut CrewOf, c_int);
    0 ggml_backend_dev_buffer_from_host_ptr(*mut Device, *mut c_void, usize, usize) -> *mut Pool;
    0 ggml_backend_reg_get_proc_address(*mut Registry, *const c_char) -> *mut c_void;
    0 ggml_backend_free(*mut Backend);
    0 ggml_backend_buffer_free(*mut Pool);
    0 ggml_backend_buffer_clear(*mut Pool, u8);
    0 ggml_backend_buffer_set_usage(*mut Pool, c_int);
    0 ggml_backend_alloc_ctx_tensors_from_buft(*mut Context, *mut PoolKind) -> *mut Pool;
    0 ggml_backend_tensor_alloc(*mut Pool, *mut Tensor, *mut c_void) -> c_int;
    0 ggml_backend_tensor_set(*mut Tensor, *const c_void, usize, usize);
    0 ggml_backend_tensor_get(*const Tensor, *mut c_void, usize, usize);
    0 ggml_backend_sched_new(*mut *mut Backend, *mut *mut PoolKind, c_int, usize, bool, bool) -> *mut Sched;
    0 ggml_backend_sched_free(*mut Sched);
    0 ggml_backend_sched_reset(*mut Sched);
    0 ggml_backend_sched_reserve_size(*mut Sched, *mut Plan, *mut usize);
    0 ggml_backend_sched_reserve(*mut Sched, *mut Plan) -> bool;
    0 ggml_backend_sched_alloc_graph(*mut Sched, *mut Plan) -> bool;
    0 ggml_backend_sched_graph_compute(*mut Sched, *mut Plan) -> c_int;
    1 ggml_backend_load(*const c_char) -> *mut Registry;
    1 ggml_backend_dev_by_type(c_int) -> *mut Device;
    1 ggml_backend_dev_count() -> usize;
    1 ggml_backend_dev_get(usize) -> *mut Device;
}

impl Table {
    /// That this is a ggml of the series known here, and that it lays a tensor out as `Tensor` does.
    pub fn check(&self) -> Result<String, Fault> {
        // SAFETY: a static text; then a context of our own, its one tensor read while it lives.
        unsafe {
            let version = CStr::from_ptr((self.ggml_version)()).to_string_lossy().into_owned();
            if !version.starts_with("1.") {
                return fault(format!("ggml {version} is not of the series 1"));
            }
            // The size of an object's header, then the tensor's own.
            if (self.ggml_tensor_overhead)() != 32 + size_of::<Tensor>() {
                return fault(format!("ggml {version} lays its tensors out in another way"));
            }
            let context = (self.ggml_init)(Room { size: 4096, at: std::ptr::null_mut(), no_alloc: true });
            if context.is_null() {
                return fault("no memory for ggml");
            }
            let tensor = (self.ggml_new_tensor)(context, 1, 3, [3, 5, 7].as_ptr());
            (self.ggml_set_name)(tensor, c"probe".as_ptr());
            let seen = &*tensor;
            let same = (seen.kind, seen.ne, seen.nb) == (1, [3, 5, 7, 1], [2, 6, 30, 210])
                && seen.data.is_null() && seen.buffer.is_null() && seen.view_src.is_null() && seen.extra.is_null()
                && CStr::from_ptr(seen.name.as_ptr()) == c"probe";
            (self.ggml_free)(context);
            if !same {
                return fault(format!("ggml {version} lays its tensors out in another way"));
            }
            Ok(version)
        }
    }
}
