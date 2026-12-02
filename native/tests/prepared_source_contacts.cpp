#include "umr/source_contacts.hpp"
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
template<class T> void same(const std::vector<T>& a,const std::vector<T>& b) {
  if(a.size()!=b.size() || (!a.empty() && std::memcmp(a.data(),b.data(),a.size()*sizeof(T))))
    throw std::runtime_error("prepared contact bytes differ");
}
void same(const umr::SourceContact&a,const umr::SourceContact&b) {
  same(a.pairs,b.pairs);same(a.distances,b.distances);same(a.weights,b.weights);
}
int main() {
  using namespace umr;
  std::vector<Float3> points{{0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,0,0},{2,0,0}};
  std::vector<int> parts{3,1,9,7,3,1},other{1,7,3,9,1,7};
  std::vector<std::array<int,2>> pairs{{0,1},{1,0},{0,2},{2,0},{0,1},{3,4},{4,5},{1,3},{2,5}};
  const auto base_pairs = pairs;
  for (int repeat=0;repeat<4;++repeat)
    pairs.insert(pairs.end(),base_pairs.begin(),base_pairs.end());
  PreparedSourceContacts first(parts,pairs),second(other,pairs);
  size_t cases=0;
  for(int frame=0;frame<4;++frame) {
    auto input=points;
    if(frame==1) input[1][0]=std::numeric_limits<float>::quiet_NaN();
    if(frame==2) input[5][0]=std::numeric_limits<float>::infinity();
    if(frame==3) for(auto &v:input)v={0,0,0};
    for(int cap:{-1,0,1,3,99}) for(int top:{-1,0,1,3}) {
      SourceContactOptions options;options.threshold=1.;options.max_pairs=cap;
      options.default_topk=top;options.topk={{1,2},{3,0},{9,4}};
      for(int which:{0,1,0}) {
        auto old=source_self_contacts(input,which?other:parts,pairs,options);
        auto fresh=(which?second:first).evaluate(input,options);
        same(old.first,fresh.first);same(old.second,fresh.second);++cases;
      }
    }
  }
  PreparedSourceContacts empty({},{});
  auto old=source_self_contacts({}, {}, {}, {}),fresh=empty.evaluate({},{});
  same(old.first,fresh.first);same(old.second,fresh.second);
  // Old public API still accesses frame before parts for each pair.
  auto failure=[](auto f){try{f();}catch(const std::out_of_range&e){return std::string(e.what());}throw std::runtime_error("expected bounds failure");};
  auto expected=failure([&]{(void)points.at(99);});
  auto actual=failure([&]{source_self_contacts(points,{},{{99,0}},{});});
  if(expected!=actual)throw std::runtime_error("old validation order changed");
  std::cout<<"{\"exact\":true,\"cases\":"<<cases+1<<"}\n";
}
