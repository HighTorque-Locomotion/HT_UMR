use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSolver,DefaultSettings,SupportedConeT,IPSolver};
use std::{slice,panic::{catch_unwind,AssertUnwindSafe}};
struct Handle { solver: DefaultSolver<f64> }
unsafe fn matrix(nr:usize,nc:usize,p:*const usize,i:*const usize,v:*const f64)->CscMatrix<f64>{
 let ptr=slice::from_raw_parts(p,nc+1).to_vec();let nnz=ptr[nc];
 CscMatrix::new(nr,nc,ptr,slice::from_raw_parts(i,nnz).to_vec(),slice::from_raw_parts(v,nnz).to_vec())
}
#[no_mangle]
pub unsafe extern "C" fn hpx_new(n:usize,m:usize,pp:*const usize,pi:*const usize,pv:*const f64,q:*const f64,ap:*const usize,ai:*const usize,av:*const f64,b:*const f64,nc:usize,types:*const i32,dims:*const usize)->*mut std::ffi::c_void {
 catch_unwind(||{
 let p=matrix(n,n,pp,pi,pv);let a=matrix(m,n,ap,ai,av);
 let cones:Vec<SupportedConeT<f64>>=slice::from_raw_parts(types,nc).iter().zip(slice::from_raw_parts(dims,nc)).map(|(&t,&d)|match t {0=>SupportedConeT::NonnegativeConeT(d),1=>SupportedConeT::SecondOrderConeT(d),_=>panic!("unsupported cone")}).collect();
 let mut settings=DefaultSettings::<f64>::default();settings.verbose=false;
 let solver=DefaultSolver::new(&p,slice::from_raw_parts(q,n),&a,slice::from_raw_parts(b,m),&cones,settings.clone()).unwrap();
 Box::into_raw(Box::new(Handle{solver})) as *mut std::ffi::c_void
 }).unwrap_or(std::ptr::null_mut())
}
#[no_mangle]
pub unsafe extern "C" fn hpx_solve(ptr:*mut std::ffi::c_void,out:*mut f64,iterations:*mut u32)->i32 {
 catch_unwind(AssertUnwindSafe(||{
 let h=&mut *(ptr as *mut Handle);h.solver.solve();
 slice::from_raw_parts_mut(out,h.solver.solution.x.len()).copy_from_slice(&h.solver.solution.x);*iterations=h.solver.solution.iterations;
 match format!("{:?}",h.solver.solution.status).as_str(){"Solved"=>0,"AlmostSolved"=>1,_=>-2}
 })).unwrap_or(-1)
}
#[no_mangle]
pub unsafe extern "C" fn hpx_free(ptr:*mut std::ffi::c_void){if !ptr.is_null(){drop(Box::from_raw(ptr as *mut Handle));}}
