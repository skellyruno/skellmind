#include "../src/packed_kv.h"
#include <chrono>
#include <iostream>
#include <random>
#include <limits>
using namespace skell::mind;
using Rows=std::vector<std::vector<double>>;
static Rows data(std::size_t n,std::size_t d,std::mt19937& rng){Rows a(n,std::vector<double>(d));for(auto& r:a)for(auto& x:r)x=double(int(rng()%2001)-1000)/1000.;return a;}
int main(int argc,char**){std::mt19937 rng(12003);std::size_t checks=0;double err=0;
    for(std::size_t h:{1,2,4,8})for(std::size_t w:{1,7,16,32,64,128}){constexpr std::size_t n=64;auto q=data(n,h*w,rng),k=data(n,h*w,rng),v=data(n,h*w,rng);KVCache a(h,w,n);PackedKV b(h,w,n);std::vector<double> x(h*w),y(h*w);
        for(std::size_t i=0;i<n;++i){a.append(q[i],k[i],v[i],x);b.append(q[i],k[i],v[i],y);for(std::size_t j=0;j<x.size();++j){err=std::max(err,std::abs(x[j]-y[j]));++checks;}}
        try{b.append(q[0],k[0],v[0],y);return 1;}catch(const std::invalid_argument&){}b.reset();auto bad=k[0];bad[0]=std::numeric_limits<double>::quiet_NaN();try{b.append(q[0],bad,v[0],y);return 2;}catch(const std::invalid_argument&){}if(b.size())return 3;b.append(q[0],k[0],v[0],y);if(y!=v[0])return 4;
    }
    if(err>1e-11)return 5;
    std::cout<<"PASS "<<checks<<" native packed-cache coordinates, max error "<<err<<'\n';
    if(argc==1)return 0;
    constexpr std::size_t h=8,w=64,n=256;auto q=data(n,h*w,rng),k=data(n,h*w,rng),v=data(n,h*w,rng);KVCache a(h,w,n);PackedKV b(h,w,n);std::vector<double> out(h*w),ta,tb;volatile double checksum=0.;
    auto run=[&](auto& cache){auto start=std::chrono::steady_clock::now();for(int rep=0;rep<5;++rep){cache.reset();for(std::size_t i=0;i<n;++i){cache.append(q[i],k[i],v[i],out);checksum+=out[i%out.size()];}}return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();};
    for(int i=0;i<8;++i){double x,y;if(i%2){y=run(b);x=run(a);}else{x=run(a);y=run(b);}if(i){ta.push_back(x);tb.push_back(y);}}
    std::sort(ta.begin(),ta.end());std::sort(tb.begin(),tb.end());std::cout<<"baseline_ms="<<ta[3]<<" packed_ms="<<tb[3]<<" ratio="<<ta[3]/tb[3]<<" checksum="<<checksum<<'\n';
}
