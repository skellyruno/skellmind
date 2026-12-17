// R17: shared native transformer forward/backward, FP64, no third-party runtime.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <vector>
#include <random>
namespace skell_logic {
using V=std::vector<double>;
using Row=std::array<double,16>;
constexpr std::array<int,17> sizes={128,64,64,768,48,256,16,512,32,512,16,16,16,16,16,32,2};
enum Param { E,R,P,QW,QB,OW,OB,F1W,F1B,F2W,F2B,N1W,N1B,N2W,N2B,HW,HB };
using Parameters=std::array<V,17>;
inline Parameters zero(){Parameters p;for(std::size_t i=0;i<p.size();++i)p[i].resize(sizes[i]);return p;}
inline void finish(std::istream& in){in>>std::ws;if(!in.eof())throw std::invalid_argument("trailing data");}
inline void open(std::ifstream& f,const char* path,std::streamoff max){f.open(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()<0||f.tellg()>max)throw std::invalid_argument("file bounds");f.seekg(0);}
inline V affine(const V& x,const V& w,const V& b){V z=b;for(std::size_t i=0;i<z.size();++i)for(std::size_t j=0;j<x.size();++j)z[i]+=w[i*x.size()+j]*x[j];return z;}
inline V affine_back(const V& x,const V& dy,const V& w,V& dw,V& db){V dx(x.size());for(std::size_t i=0;i<dy.size();++i){db[i]+=dy[i];for(std::size_t j=0;j<x.size();++j){dw[i*x.size()+j]+=dy[i]*x[j];dx[j]+=w[i*x.size()+j]*dy[i];}}return dx;}
inline V add(V x,const V& y){for(std::size_t i=0;i<x.size();++i)x[i]+=y[i];return x;}
struct Norm {V z,y;double inv;};
inline Norm norm(const V& x,const V& w,const V& b){double mean=0,var=0;for(double v:x)mean+=v;mean/=16.;for(double v:x)var+=(v-mean)*(v-mean);Norm c{V(16),V(16),1./std::sqrt(var/16.+1e-5)};for(std::size_t j=0;j<16;++j){c.z[j]=(x[j]-mean)*c.inv;c.y[j]=c.z[j]*w[j]+b[j];}return c;}
inline V norm_back(const Norm& c,const V& dy,const V& w,V& dw,V& db){V dx(16);double s=0,t=0;for(std::size_t j=0;j<16;++j){dw[j]+=dy[j]*c.z[j];db[j]+=dy[j];dx[j]=dy[j]*w[j];s+=dx[j];t+=dx[j]*c.z[j];}for(std::size_t j=0;j<16;++j)dx[j]=c.inv*(dx[j]-(s+c.z[j]*t)/16.);return dx;}
inline bool symbolic(unsigned rule,const std::vector<unsigned>& tokens){for(unsigned t:tokens){unsigned p=(t>>2)&1u,q=(t>>1)&1u,r=t&1u;bool ok=false;switch(rule){case 0:ok=!(p&&q)||r;break;case 1:ok=(p^q)==r;break;case 2:ok=!(p&&q);break;case 3:ok=(p|q)==r;break;default:throw std::invalid_argument("rule");}if(!ok)return false;}return true;}
struct Cache {std::vector<V> x,qkv,a,ff;std::vector<Norm> u,y;V att,pooled,logits;};
class Model {
public:
    Parameters w=zero();
    unsigned heads=2; bool pool=true;
    explicit Model(std::istream& in){int version=0,p=0;if(!(in>>version>>p)||(version!=1&&version!=2)||(p!=0&&p!=1))throw std::invalid_argument("weight header");pool=p!=0;if(version==2&&(!(in>>heads)||(heads!=1&&heads!=2&&heads!=4)))throw std::invalid_argument("heads");for(auto& v:w)for(auto& x:v)if(!(in>>x)||!std::isfinite(x)||std::abs(x)>1000.)throw std::invalid_argument("numeric domain");finish(in);}
    Model(unsigned h,bool p,unsigned seed):heads(h),pool(p){if(h!=1&&h!=2&&h!=4)throw std::invalid_argument("heads");std::mt19937 rng(seed);std::uniform_real_distribution<double> d(-.2,.2);for(auto k:{E,R,P,QW,OW,F1W,F2W,HW})for(double& x:w[k])x=d(rng);for(auto k:{N1W,N2W})std::fill(w[k].begin(),w[k].end(),1.);}
    void save(std::ostream& out)const{out<<std::setprecision(17);if(heads==2)out<<"1 "<<pool<<'\n';else out<<"2 "<<pool<<' '<<heads<<'\n';for(const auto& v:w){for(double x:v){if(!std::isfinite(x)||std::abs(x)>1000.)throw std::runtime_error("invalid checkpoint");out<<x<<' ';}out<<'\n';}if(!out)throw std::runtime_error("checkpoint write");}
    Cache forward(unsigned r,const std::vector<unsigned>& tokens)const{
        const std::size_t n=tokens.size(),hsize=16/heads;
        if(r>=4||!n||n>64||std::any_of(tokens.begin(),tokens.end(),[](unsigned t){return t>=8;}))throw std::invalid_argument("query domain");
        Cache c;c.x.assign(n,V(16));c.a.assign(n,V(16));c.qkv.reserve(n);c.ff.reserve(n);c.u.reserve(n);c.y.reserve(n);c.att.resize(n*heads*n);
        for(std::size_t i=0;i<n;++i){for(std::size_t d=0;d<16;++d)c.x[i][d]=w[E][tokens[i]*16+d]+w[R][r*16+d]+w[P][(i%4)*16+d];c.qkv.push_back(affine(c.x[i],w[QW],w[QB]));}
        for(std::size_t i=0;i<n;++i){for(std::size_t h=0;h<heads;++h){double* s=&c.att[(i*heads+h)*n];double mx=-std::numeric_limits<double>::infinity();for(std::size_t j=0;j<n;++j){double dot=0;for(std::size_t d=0;d<hsize;++d)dot+=c.qkv[i][h*hsize+d]*c.qkv[j][16+h*hsize+d];s[j]=dot/std::sqrt(static_cast<double>(hsize));mx=std::max(mx,s[j]);}double total=0;for(std::size_t j=0;j<n;++j){s[j]=std::exp(s[j]-mx);total+=s[j];}for(std::size_t j=0;j<n;++j){s[j]/=total;for(std::size_t d=0;d<hsize;++d)c.a[i][h*hsize+d]+=s[j]*c.qkv[j][32+h*hsize+d];}}
            c.u.push_back(norm(add(c.x[i],affine(c.a[i],w[OW],w[OB])),w[N1W],w[N1B]));
            c.ff.push_back(affine(c.u[i].y,w[F1W],w[F1B]));for(auto& x:c.ff.back())x=std::max(0.,x);
            c.y.push_back(norm(add(c.u[i].y,affine(c.ff[i],w[F2W],w[F2B])),w[N2W],w[N2B]));
        }
        c.pooled.assign(16,pool?-std::numeric_limits<double>::infinity():0.);for(const auto& row:c.y)for(std::size_t d=0;d<16;++d)c.pooled[d]=pool?std::max(c.pooled[d],row.y[d]):c.pooled[d]+row.y[d];if(!pool)for(auto& v:c.pooled)v/=static_cast<double>(n);c.logits=affine(c.pooled,w[HW],w[HB]);for(double x:c.logits)if(!std::isfinite(x))throw std::runtime_error("nonfinite result");return c;
    }
    std::array<double,2> logits(unsigned r,const std::vector<unsigned>& t)const{auto c=forward(r,t);return {c.logits[0],c.logits[1]};}
    double loss(unsigned r,const std::vector<unsigned>& t,unsigned label,Parameters* grad=nullptr)const{
        if(label>1)throw std::invalid_argument("label");
        auto c=forward(r,t);const auto n=t.size(),hsize=std::size_t(16/heads);const double m=std::max(c.logits[0],c.logits[1]);V dl={std::exp(c.logits[0]-m),std::exp(c.logits[1]-m)};const double s=dl[0]+dl[1],loss=m+std::log(s)-c.logits[label];
        if(!grad)return loss;
        auto& g=*grad;for(auto& x:dl)x/=s;dl[label]-=1.;
        const auto dp=affine_back(c.pooled,dl,w[HW],g[HW],g[HB]);
        V counts(16);if(pool)for(const auto& row:c.y)for(std::size_t d=0;d<16;++d)counts[d]+=row.y[d]==c.pooled[d];
        std::vector<V> dx(n,V(16)),dq(n,V(48));
        for(std::size_t i=0;i<n;++i){V dy(16);for(std::size_t d=0;d<16;++d)dy[d]=pool?(c.y[i].y[d]==c.pooled[d]?dp[d]/counts[d]:0.):dp[d]/static_cast<double>(n);
            auto dz=norm_back(c.y[i],dy,w[N2W],g[N2W],g[N2B]);
            auto df=affine_back(c.ff[i],dz,w[F2W],g[F2W],g[F2B]);for(std::size_t j=0;j<df.size();++j)if(c.ff[i][j]<=0.)df[j]=0.;
            auto du=add(dz,affine_back(c.u[i].y,df,w[F1W],g[F1W],g[F1B]));
            auto dr=norm_back(c.u[i],du,w[N1W],g[N1W],g[N1B]);dx[i]=dr;
            auto da=affine_back(c.a[i],dr,w[OW],g[OW],g[OB]);
            for(std::size_t h=0;h<heads;++h){const double* a=&c.att[(i*heads+h)*n];V ds(n);double total=0;for(std::size_t j=0;j<n;++j){for(std::size_t d=0;d<hsize;++d){auto z=h*hsize+d;ds[j]+=da[z]*c.qkv[j][32+z];dq[j][32+z]+=a[j]*da[z];}total+=a[j]*ds[j];}for(std::size_t j=0;j<n;++j){double dsj=a[j]*(ds[j]-total)/std::sqrt(static_cast<double>(hsize));for(std::size_t d=0;d<hsize;++d){auto z=h*hsize+d;dq[i][z]+=dsj*c.qkv[j][16+z];dq[j][16+z]+=dsj*c.qkv[i][z];}}}
        }
        for(std::size_t i=0;i<n;++i){auto d=add(dx[i],affine_back(c.x[i],dq[i],w[QW],g[QW],g[QB]));for(std::size_t j=0;j<16;++j){g[E][t[i]*16+j]+=d[j];g[R][r*16+j]+=d[j];g[P][(i%4)*16+j]+=d[j];}}
        return loss;
    }
};
}
