#include "../src/kv_cache.h"
#include <iostream>
#include <random>
#include <limits>
#include <chrono>
using namespace skell::mind;
int main(){std::mt19937 rng(4402);std::size_t checks=0;
    for(std::size_t heads:{1,2,4,8})for(std::size_t width:{1,8,32}){constexpr std::size_t tokens=64;const auto d=heads*width;std::vector<double> q(tokens*d),k(q.size()),v(q.size()),out(d);for(auto* a:{&q,&k,&v})for(auto& x:*a)x=double(int(rng()%33)-16)/16.;
        KVCache cache(heads,width,tokens);std::vector<double> expected(q.size());
        for(std::size_t h=0;h<heads;++h){std::vector<double> a,b,c;for(std::size_t t=0;t<tokens;++t)for(std::size_t i=0;i<width;++i){auto idx=t*d+h*width+i;a.push_back(q[idx]);b.push_back(k[idx]);c.push_back(v[idx]);}auto y=causal_attention(tokens,width,a,b,c);for(std::size_t t=0;t<tokens;++t)for(std::size_t i=0;i<width;++i)expected[t*d+h*width+i]=y[t*width+i];}
        for(std::size_t t=0;t<tokens;++t){auto row=[&](const auto& a){return std::vector<double>(a.begin()+t*d,a.begin()+(t+1)*d);};auto qr=row(q),kr=row(k),vr=row(v);if(t==7){auto bad=kr;bad[0]=std::numeric_limits<double>::quiet_NaN();try{cache.append(qr,bad,vr,out);return 1;}catch(const std::invalid_argument&){}if(cache.size()!=t)return 2;}cache.append(qr,kr,vr,out);for(std::size_t i=0;i<d;++i){if(std::abs(out[i]-expected[t*d+i])>1e-12)return 3;++checks;}}
        std::vector<double> z(d);try{cache.append(z,z,z,out);return 4;}catch(const std::invalid_argument&){}cache.reset();cache.append(z,z,z,out);if(cache.size()!=1||out!=z)return 5;
    }
    std::cout<<"PASS "<<checks<<" multi-head cache outputs; reset, overflow, invalid-input rollback\n";
}
