// Bounded, deterministic two-layer tanh network. Full-batch squared-error SGD.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>
using V=std::vector<double>;
struct Network {
    unsigned d,h,k; V w,g,z,o,delta;
    Network(unsigned d_,unsigned h_,unsigned k_,V initial):d(d_),h(h_),k(k_),w(std::move(initial)),g(w.size()),z(h),o(k),delta(h){}
    unsigned second()const{return h*(d+1);}
    void forward(const double* x){for(unsigned i=0;i<h;++i){double v=w[i*(d+1)+d];for(unsigned j=0;j<d;++j)v+=w[i*(d+1)+j]*x[j];z[i]=std::tanh(v);}for(unsigned i=0;i<k;++i){unsigned pos=second()+i*(h+1);double v=w[pos+h];for(unsigned j=0;j<h;++j)v+=w[pos+j]*z[j];o[i]=v;}}
    double gradient(const V& x,const V& y,unsigned n){std::fill(g.begin(),g.end(),0.);double loss=0;
        for(unsigned s=0;s<n;++s){const double* row=x.data()+s*d;forward(row);std::fill(delta.begin(),delta.end(),0.);
            for(unsigned i=0;i<k;++i){const double e=o[i]-y[s*k+i];loss+=.5*e*e;const unsigned pos=second()+i*(h+1);for(unsigned j=0;j<h;++j){g[pos+j]+=e*z[j];delta[j]+=e*w[pos+j];}g[pos+h]+=e;}
            for(unsigned i=0;i<h;++i){const double e=delta[i]*(1-z[i]*z[i]);for(unsigned j=0;j<d;++j)g[i*(d+1)+j]+=e*row[j];g[i*(d+1)+d]+=e;}
        }for(auto& a:g)a/=n;return loss/n;
    }
};
static V read(unsigned n,double bound){V v(n);for(auto& a:v)if(!(std::cin>>a)||!std::isfinite(a)||std::abs(a)>bound)throw std::runtime_error("numeric domain");return v;}
int main(){try{
    unsigned d=0,h=0,k=0,n=0,steps=0;double lr=0.;if(!(std::cin>>d>>h>>k>>n>>steps>>lr)||!d||d>32||!h||h>64||!k||k>16||!n||n>1024||steps>1000||!std::isfinite(lr)||lr<=0||lr>.1)throw std::runtime_error("shape or training bounds");
    // Bound total work even at maximum dimension and sample count.
    if(static_cast<unsigned long long>(n)*(steps+1)*(h*(d+1)+k*(h+1))>150000000ULL)throw std::runtime_error("training budget");
    auto weights=read(h*(d+1)+k*(h+1),2),x=read(n*d,1),y=read(n*k,1);std::cin>>std::ws;if(!std::cin.eof())throw std::runtime_error("trailing data");
    Network net(d,h,k,std::move(weights));std::cout<<std::setprecision(17);
    for(unsigned step=0;step<steps;++step){net.gradient(x,y,n);for(unsigned j=0;j<net.w.size();++j){net.w[j]-=lr*net.g[j];if(!std::isfinite(net.w[j])||std::abs(net.w[j])>100)throw std::runtime_error("unstable training");}}
    double loss=net.gradient(x,y,n);std::cout<<loss<<'\n';for(auto a:net.w)std::cout<<a<<' ';std::cout<<'\n';for(auto a:net.g)std::cout<<a<<' ';std::cout<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
