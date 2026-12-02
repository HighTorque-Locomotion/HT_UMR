//! Versioned native solver ABI. Callers own input buffers; the handle owns all
//! solver state and result buffers. No Python callbacks or subprocesses.
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SupportedConeT};
use std::ffi::{c_char, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{mem, ptr, slice};

#[repr(C)]
pub struct CscView {
    pub rows: usize, pub cols: usize, pub nnz: usize,
    pub colptr: *const usize, pub rowval: *const usize, pub values: *const f64,
}
#[repr(C)]
pub struct ConeView { pub kind: u32, pub dim: usize, pub parameter: f64 }
#[repr(C)]
pub struct SolutionView {
    pub n: usize, pub m: usize,
    pub x: *const f64, pub s: *const f64, pub z: *const f64,
    pub status: *const c_char, pub iterations: u32,
    pub objective: f64, pub dual_objective: f64, pub primal_residual: f64, pub dual_residual: f64,
}
struct Handle { solver: DefaultSolver<f64>, status: CString }
unsafe fn input<'a,T>(p:*const T,n:usize)->Result<&'a [T],String>{
    if n==0{return Ok(&[])}
    if p.is_null()||(p as usize)%mem::align_of::<T>()!=0||n>isize::MAX as usize/mem::size_of::<T>() {
        return Err("invalid null, alignment or size in solver buffer".into())
    }
    Ok(slice::from_raw_parts(p,n))
}
unsafe fn matrix(v:&CscView)->Result<CscMatrix<f64>,String>{
    let count=v.cols.checked_add(1).ok_or("CSC column count overflow")?;
    let p=input(v.colptr,count)?;let rows=input(v.rowval,v.nnz)?;let values=input(v.values,v.nnz)?;
    if p[0]!=0||p[v.cols]!=v.nnz||p.windows(2).any(|x|x[0]>x[1])||rows.iter().any(|&x|x>=v.rows){return Err("invalid CSC indices".into())}
    Ok(CscMatrix::new(v.rows,v.cols,p.to_vec(),rows.to_vec(),values.to_vec()))
}
unsafe fn error(out:*mut c_char,capacity:usize,message:&str){
    if out.is_null()||capacity==0{return}
    let bytes=message.as_bytes();let n=bytes.len().min(capacity-1);ptr::copy_nonoverlapping(bytes.as_ptr(),out.cast(),n);*out.add(n)=0;
}
fn guard<F:FnOnce()->Result<(),String>>(out:*mut c_char,capacity:usize,f:F)->i32{
    match catch_unwind(AssertUnwindSafe(f)){
        Ok(Ok(()))=>{unsafe{error(out,capacity,"")};0},
        Ok(Err(message))=>{unsafe{error(out,capacity,&message)};-1},
        Err(_)=>{unsafe{error(out,capacity,"panic inside native Clarabel")};-2}
    }
}
#[no_mangle]
pub extern "C" fn umr_solver_abi_version()->u32{1}
#[no_mangle]
pub unsafe extern "C" fn umr_solver_create(
    p:*const CscView,q:*const f64,a:*const CscView,b:*const f64,
    cones:*const ConeView,cone_count:usize,settings_json:*const u8,settings_len:usize,
    output:*mut *mut c_void,message:*mut c_char,message_capacity:usize,
)->i32{
    if !output.is_null(){*output=ptr::null_mut()}
    guard(message,message_capacity,||{
        if p.is_null()||a.is_null()||output.is_null(){return Err("null solver argument".into())}
        let p=matrix(&*p)?;let a=matrix(&*a)?;
        if p.m!=p.n||a.n!=p.n{return Err("QP matrix dimensions do not agree".into())}
        let q=input(q,p.n)?;let b=input(b,a.m)?;
        let mut parsed=Vec::with_capacity(cone_count);let mut total=0usize;
        for c in input(cones,cone_count)?{
            let cone=match c.kind{
                0=>SupportedConeT::ZeroConeT(c.dim),
                1=>SupportedConeT::NonnegativeConeT(c.dim),
                2=>SupportedConeT::SecondOrderConeT(c.dim),
                3 if c.dim==3=>SupportedConeT::ExponentialConeT(),
                4 if c.dim==3=>SupportedConeT::PowerConeT(c.parameter),
                _=>return Err("unsupported cone kind/dimension in native ABI".into()),
            };
            total=total.checked_add(c.dim).ok_or("cone dimension overflow")?;parsed.push(cone);
        }
        if total!=a.m{return Err("cone dimensions do not match constraint rows".into())}
        let mut settings=if settings_len==0{DefaultSettings::<f64>::default()}else{
            serde_json::from_slice::<DefaultSettings<f64>>(input(settings_json,settings_len)?).map_err(|e|e.to_string())?
        };
        if settings.time_limit==f64::MAX{settings.time_limit=f64::INFINITY}
        let solver=DefaultSolver::new(&p,q,&a,b,&parsed,settings).map_err(|e|e.to_string())?;
        *output=Box::into_raw(Box::new(Handle{solver,status:CString::new("Unsolved").unwrap()})).cast();Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn umr_solver_solve(handle:*mut c_void,output:*mut SolutionView,message:*mut c_char,message_capacity:usize)->i32{
    guard(message,message_capacity,||{
        if handle.is_null()||output.is_null(){return Err("null solver handle/result".into())}
        let h=&mut *handle.cast::<Handle>();h.solver.solve();let s=&h.solver.solution;
        h.status=CString::new(format!("{:?}",s.status)).map_err(|e|e.to_string())?;
        *output=SolutionView{n:s.x.len(),m:s.s.len(),x:s.x.as_ptr(),s:s.s.as_ptr(),z:s.z.as_ptr(),status:h.status.as_ptr(),iterations:s.iterations,objective:s.obj_val,dual_objective:s.obj_val_dual,primal_residual:s.r_prim,dual_residual:s.r_dual};Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn umr_solver_destroy(handle:*mut c_void){if !handle.is_null(){drop(Box::from_raw(handle.cast::<Handle>()))}}
