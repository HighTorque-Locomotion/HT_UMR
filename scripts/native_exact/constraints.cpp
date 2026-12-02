// Same CSC row/column order as pinned SciPy assembly. No reductions or solver changes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" int pack_constraints(int n,int m,int ng,const double* lo,const double* up,
 const double* a,const double* rhs,const uint8_t* soft,const int32_t* offsets,
 const int32_t* ids,const double* radii,int rows,int nnz,
 int32_t* indptr,int32_t* indices,double* values,double* b) noexcept {
 try {
  std::vector<int> ur(n,-1),lr(n,-1),sl(m,-1);
  int cursor=0,ns=0;
  for(int j=0;j<n;++j)if(std::isfinite(up[j]))ur[j]=cursor++;
  for(int j=0;j<n;++j)if(std::isfinite(lo[j]))lr[j]=cursor++;
  const int slack_base=cursor;
  for(int i=0;i<m;++i)if(soft[i])sl[i]=ns++;
  const int ineq_base=slack_base+ns;
  const int linear=ineq_base+m;
  int expected=linear;
  for(int g=0;g<ng;++g)expected+=1+offsets[g+1]-offsets[g];
  if(expected!=rows)return 1;
  std::fill(b,b+rows,0.0);
  for(int j=0;j<n;++j){if(ur[j]>=0)b[ur[j]]=up[j];if(lr[j]>=0)b[lr[j]]=-lo[j];}
  for(int i=0;i<m;++i)b[ineq_base+i]=rhs[i];
  cursor=linear;
  for(int g=0;g<ng;++g){b[cursor]=radii[g];cursor+=1+offsets[g+1]-offsets[g];}
  int k=0;
  auto put=[&](int row,double value){if(k>=nnz)return false;indices[k]=row;values[k]=value;++k;return true;};
  for(int j=0;j<n+ns;++j){
   indptr[j]=k;
   if(j<n){
    if(ur[j]>=0 && !put(ur[j],1.0))return 2;
    if(lr[j]>=0 && !put(lr[j],-1.0))return 2;
   }else if(!put(slack_base+j-n,-1.0))return 2;
   for(int i=0;i<m;++i){
    if(j<n){const double v=a[static_cast<size_t>(i)*n+j];if(v!=0.0 && !put(ineq_base+i,v))return 2;}
    else if(sl[i]==j-n && !put(ineq_base+i,-1.0))return 2;
   }
   cursor=linear;
   for(int g=0;g<ng;++g){
    for(int t=offsets[g];t<offsets[g+1];++t){if(j<n && ids[t]==j && !put(cursor+1+t-offsets[g],-1.0))return 2;}
    cursor+=1+offsets[g+1]-offsets[g];
   }
  }
  indptr[n+ns]=k;
  return k==nnz?0:3;
 }catch(...){return 4;}
}
