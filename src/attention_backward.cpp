// Bounded single-head causal attention forward/backward. Double precision.
#include <vector>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <stdexcept>
using V=std::vector<double>;
static V read(std::size_t n){V v(n);for(auto& x:v)if(!(std::cin>>x)||!std::isfinite(x)||std::abs(x)>100)throw std::invalid_argument("numeric domain");return v;}
static void write(const V& v){for(auto x:v)std::cout<<x<<' ';std::cout<<'\n';}
int main(){try{
    std::size_t n=0,d=0;if(!(std::cin>>n>>d)||n<1||n>128||d<1||d>64)throw std::invalid_argument("shape");
    const auto q=read(n*d),k=read(n*d),v=read(n*d),g=read(n*d);std::cin>>std::ws;if(!std::cin.eof())throw std::invalid_argument("trailing data");
    V out(n*d),dq(n*d),dk(n*d),dv(n*d),s(n),ds(n);const double scale=1/std::sqrt(double(d));
    for(std::size_t i=0;i<n;++i){
        double top=-1e300;for(std::size_t j=0;j<=i;++j){double z=0;for(std::size_t a=0;a<d;++a)z+=q[i*d+a]*k[j*d+a];s[j]=z*scale;top=std::max(top,s[j]);}
        double total=0;for(std::size_t j=0;j<=i;++j){s[j]=std::exp(s[j]-top);total+=s[j];}for(std::size_t j=0;j<=i;++j)s[j]/=total;
        double avg=0;for(std::size_t j=0;j<=i;++j){double z=0;for(std::size_t a=0;a<d;++a){out[i*d+a]+=s[j]*v[j*d+a];dv[j*d+a]+=s[j]*g[i*d+a];z+=g[i*d+a]*v[j*d+a];}ds[j]=z;avg+=s[j]*z;}
        for(std::size_t j=0;j<=i;++j){const double grad=s[j]*(ds[j]-avg)*scale;for(std::size_t a=0;a<d;++a){dq[i*d+a]+=grad*k[j*d+a];dk[j*d+a]+=grad*q[i*d+a];}}
    }
    std::cout<<std::setprecision(17);write(out);write(dq);write(dk);write(dv);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
