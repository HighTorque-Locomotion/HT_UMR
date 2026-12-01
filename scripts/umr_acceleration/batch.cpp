#include <mujoco/mujoco.h>
#include <cstdint>
extern "C" void batch_jac(uintptr_t mp, uintptr_t dp, int count,const int* bodies,const double* points,const double* normals,double* jp,double* jr,double* jn) {
 const mjModel* m=reinterpret_cast<const mjModel*>(mp);const mjData* d=reinterpret_cast<const mjData*>(dp);int nv=m->nv;
 for(int i=0;i<count;++i){
  double* p=jp+i*3*nv;double* r=jr+i*3*nv;double* n=jn ? jn+i*3*nv : nullptr;
  mj_jac(m,d,p,r,points+i*3,bodies[i]);
  if(!n) continue;
  const double x=normals[3*i],y=normals[3*i+1],z=normals[3*i+2];
  // Same -skew(normal) @ angular-J as the native implementation; no fast math.
  const double a[9]={0,z,-y,-z,0,x,y,-x,0};
  for(int row=0;row<3;++row)for(int k=0;k<nv;++k){double v=0;for(int j=0;j<3;++j)v+=a[row*3+j]*r[j*nv+k];n[row*nv+k]=v;}
 }
}
extern "C" void geometry(int count,const int* ids,const int* geoms,const double* local,const double* rotations,const double* positions,int translate,double* out){
 for(int i=0;i<count;++i){int s=ids[i],g=geoms[s];const double* r=rotations+9*g;const double* p=local+3*s;
  for(int k=0;k<3;++k){double v=p[0]*r[3*k]+p[1]*r[3*k+1]+p[2]*r[3*k+2];out[3*i+k]=v+(translate?positions[3*g+k]:0.);}
 }
}
#include <cmath>
extern "C" void pair_distance(int count,const float* points,const int* ii,const int* jj,float* out){
 for(int k=0;k<count;++k){const float* a=points+3*ii[k];const float* b=points+3*jj[k];
  float x=a[0]-b[0],y=a[1]-b[1],z=a[2]-b[2];float v=(x*x+y*y)+z*z;out[k]=std::sqrt(v);
 }
}
