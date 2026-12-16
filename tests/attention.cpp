#include "../src/attention.h"
#include <iostream>
#include <random>
#include <limits>
using namespace skell::mind;
int main(){std::mt19937 rng(4312);std::size_t n=0;for(std::size_t t:{1,7,32,64})for(std::size_t d:{1,8,32,128}){std::vector<double> q(t*d),k(t*d),v(t*d);for(auto* a:{&q,&k,&v})for(auto& x:*a)x=double(int(rng()%17)-8)/8.;auto y=causal_attention(t,d,q,k,v);for(std::size_t i=0;i<t;++i)for(std::size_t h=0;h<d;++h){long double num=0,den=0;for(std::size_t j=0;j<=i;++j){long double dot=0;for(std::size_t a=0;a<d;++a)dot+=static_cast<long double>(q[i*d+a])*k[j*d+a];auto w=std::exp(dot/std::sqrt(static_cast<long double>(d)));num+=w*v[j*d+h];den+=w;}if(std::abs(y[i*d+h]-num/den)>1e-11)return 1;++n;}
 if(t>1){auto z=k;z.back()+=1;auto yy=causal_attention(t,d,q,z,v);for(std::size_t i=0;i<(t-1)*d;++i)if(y[i]!=yy[i])return 2;}}
 auto y=causal_attention(2,1,{100,100},{-100,100},{-2,3});if(y[0]!=-2||y[1]!=3)return 3;
 try{causal_attention(1,1,{std::numeric_limits<double>::quiet_NaN()},{0},{0});return 4;}catch(const std::invalid_argument&){}
 std::cout<<"PASS "<<n<<" independent long-double reference outputs, causal masking, extreme scores and invalid input\n";
}
