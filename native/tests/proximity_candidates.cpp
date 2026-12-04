// Host-only control-flow tests. Real numerical/oracle tests use umr-test-proximity.
#include "umr/proximity.hpp"
#include "umr/numerics.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
namespace {
int mode=0, vector_calls=0, scalar_calls=0, scalar_allocations=0, frees=0;
int properties=0, trees=0;
std::vector<int64_t> batches;
void require(bool v, const char* message) { if(!v) throw std::runtime_error(message); }
void reset(int selected=0) { mode=selected;vector_calls=scalar_calls=scalar_allocations=frees=0;batches.clear(); }
}
extern "C" {
char* Error_GetLastErrorMsg(){return nullptr;}
void Index_Free(void* p){if(p){++frees;std::free(p);}}
void* IndexProperty_Create(){++properties;return std::malloc(1);}
void IndexProperty_Destroy(void*p){--properties;std::free(p);}
int IndexProperty_SetDimension(void*,uint32_t){return 0;}
int IndexProperty_SetIndexStorage(void*,int){return 0;}
void* Index_CreateWithStream(void*,int(*)(int64_t*,double**,double**,uint32_t*,unsigned char**,size_t*)){++trees;return std::malloc(1);}
void Index_Destroy(void*p){--trees;std::free(p);}
int Index_Intersects_id_v(void*,int64_t n,uint32_t,uint64_t,uint64_t,uint64_t,void*,void*,void* ids,void* counts,int64_t*nr){
 ++vector_calls;batches.push_back(n);
 if(mode==1||mode==4){*nr=0;return 1;}
 if(mode==2)throw std::bad_alloc();
 if(mode==3){*nr=0;static_cast<uint64_t*>(counts)[0]=std::numeric_limits<uint64_t>::max();return 0;}
 for(int64_t i=0;i<n;++i){static_cast<int64_t*>(ids)[i]=0;static_cast<uint64_t*>(counts)[i]=1;}
 *nr=n;return 0;
}
int Index_Intersects_id(void*,double*,double*,uint32_t,int64_t**ids,uint64_t*count){
 ++scalar_calls;
 *ids=static_cast<int64_t*>(std::malloc(sizeof(int64_t)));++scalar_allocations;
 **ids=0;*count=1;
 return mode==4?1:0;
}
}
namespace umr {
struct KDTree::Impl {};
KDTree::KDTree(const std::vector<Vec3>&):impl_(std::make_unique<Impl>()){}
KDTree::~KDTree()=default;
std::vector<intptr_t>KDTree::query(const std::vector<Vec3>&q,size_t)const{return std::vector<intptr_t>(q.size(),0);}
std::vector<double>matmul(MatrixView a,MatrixView b){std::vector<double>o(a.rows*b.cols);for(size_t i=0;i<a.rows;++i)for(size_t j=0;j<b.cols;++j)for(size_t k=0;k<a.cols;++k)o[i*b.cols+j]+=a.data[i*a.row_stride+k*a.col_stride]*b.data[k*b.row_stride+j*b.col_stride];return o;}
double norm3(const double*p){return std::sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]);}
std::vector<Vec3>closest_triangle_points(const std::vector<std::array<Vec3,3>>&,const std::vector<Vec3>&p){return p;}
std::vector<size_t>argsort(const std::vector<double>&v){std::vector<size_t>o(v.size());std::iota(o.begin(),o.end(),0);std::stable_sort(o.begin(),o.end(),[&](size_t a,size_t b){return v[a]<v[b];});return o;}
}
int main(){try{
 const std::vector<umr::Vec3>v{{-1.,-1.,0.},{1.,-1.,0.},{0.,1.,0.}};
 const std::vector<umr::Face>f(512,{0,1,2});
 const std::vector<umr::Vec3>q(17,{.1,.2,.3});
 for(int failure:{0,1,2,3}){reset(failure);auto p=umr::project_surface(v,f,q);require(p.faces.size()==17&&p.candidate_ids.size()==17,"lost candidates");require(vector_calls==1,"unexpected vector retries");require(scalar_calls==(failure?17:0),"wrong fallback calls");require(scalar_allocations==frees,"scalar allocation leak");require(!properties&&!trees,"index lifetime leak");}
 reset();auto chunked=umr::project_surface(v,f,q,{24576});require(batches==std::vector<int64_t>({3,3,3,3,3,2}),"wrong chunks or tail");require(chunked.points.size()==17,"chunk lost queries");
 reset();umr::project_surface(v,f,q,{6800});require(vector_calls==17,"exact budget boundary");
 reset();bool rejected=false;try{umr::project_surface(v,f,q,{6799});}catch(const umr::Error&e){rejected=e.category=="MemoryError"&&std::string(e.what()).find("17 candidate faces")!=std::string::npos;}require(rejected,"cumulative memory budget not rejected");require(!properties&&!trees,"budget exception leaked index");
 reset();umr::project_surface(v,f,q,{std::numeric_limits<uint64_t>::max()});require(vector_calls==1,"limit multiplication overflow");
 reset(4);rejected=false;try{umr::project_surface(v,f,q);}catch(const std::runtime_error&e){rejected=std::string(e.what()).find("scalar")!=std::string::npos;}require(rejected&&vector_calls==1&&scalar_calls==1,"scalar failure retried");require(scalar_allocations==frees&&!properties&&!trees,"failure leaked Rtree allocation");
 reset();auto empty=umr::project_surface({}, {}, {});require(empty.points.empty()&&!vector_calls&&!properties&&!trees,"empty queries must return before surface setup");
 rejected=false;try{umr::project_surface({}, {}, q);}catch(const std::invalid_argument&){rejected=true;}require(rejected,"nonempty queries on empty surface must reject");
 std::cout<<"proximity fallback/chunk/tail/budget/overflow/RAII host tests passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
