#include "../src/decoder.h"
#include <random>
#include <iostream>
using namespace skell::mind;
using Vec=std::vector<double>;
// Independent long-double normalization and row projection; full-prefix attention.
static Vec norm(const Vec& x){long double s=0.;for(auto v:x)s+=static_cast<long double>(v)*v;Vec y;for(auto v:x)y.push_back(static_cast<double>(v/std::sqrt(s/x.size()+1e-5L)));return y;}
static Vec proj(const Vec& x,const Vec& w){Vec y(w.size()/x.size());for(std::size_t i=0;i<y.size();++i){long double z=0;for(std::size_t j=0;j<x.size();++j)z+=static_cast<long double>(w[i*x.size()+j])*x[j];y[i]=static_cast<double>(z/std::sqrt(static_cast<long double>(x.size())));}return y;}
int main(){std::mt19937 rng(4410);std::size_t checks=0;for(std::size_t heads:{1,2,4})for(std::size_t width:{4,8,16}){
    DecoderWeights w{31,heads,width,24,32,{},{},{},{},{},{},{},{},{}};const auto d=w.dim();
    auto fill=[&](Vec& v,std::size_t n){v.resize(n);for(auto& x:v)x=double(int(rng()%33)-16)/32.;};fill(w.tokens,w.vocab*d);fill(w.positions,w.context*d);for(auto* a:{&w.q,&w.k,&w.v,&w.o})fill(*a,d*d);fill(w.up,w.hidden*d);fill(w.down,d*w.hidden);fill(w.readout,w.vocab*d);
    Decoder decoder(w);std::vector<Vec> keys,values;std::vector<std::size_t> seq;Vec first;
    for(std::size_t t=0;t<w.context;++t){auto token=std::size_t(rng()%w.vocab);seq.push_back(token);Vec x(d);for(std::size_t i=0;i<d;++i)x[i]=w.tokens[token*d+i]+w.positions[t*d+i];auto z=norm(x);auto q=proj(z,w.q);keys.push_back(proj(z,w.k));values.push_back(proj(z,w.v));Vec a(d);
        for(std::size_t h=0;h<heads;++h){std::vector<long double> weights(t+1);long double sum=0;for(std::size_t j=0;j<=t;++j){long double dot=0;for(std::size_t i=0;i<width;++i)dot+=static_cast<long double>(q[h*width+i])*keys[j][h*width+i];weights[j]=std::exp(dot/std::sqrt(static_cast<long double>(width)));sum+=weights[j];}for(std::size_t i=0;i<width;++i){long double v=0;for(std::size_t j=0;j<=t;++j)v+=weights[j]*values[j][h*width+i];a[h*width+i]=static_cast<double>(v/sum);}}
        auto r=proj(a,w.o);for(std::size_t i=0;i<d;++i)x[i]+=r[i];auto ff=proj(norm(x),w.up);for(auto& v:ff)v=std::max(0.,v);r=proj(ff,w.down);for(std::size_t i=0;i<d;++i)x[i]+=r[i];auto want=proj(norm(x),w.readout);auto got=decoder.step(token);if(t==0)first=got;for(std::size_t i=0;i<w.vocab;++i){if(std::abs(got[i]-want[i])>1e-11)return 1;++checks;}}
    try{decoder.step(0);return 2;}catch(const std::invalid_argument&){}decoder.reset();try{decoder.step(w.vocab);return 3;}catch(const std::invalid_argument&){}if(decoder.size()!=0||decoder.step(seq[0])!=first)return 4;
    decoder.reset();if(decoder.greedy(seq[0])!=std::size_t(std::max_element(first.begin(),first.end())-first.begin()))return 5;
    w.q.pop_back();try{Decoder bad(w);return 6;}catch(const std::invalid_argument&){}
 }
 std::cout<<"PASS "<<checks<<" end-to-end decoder logits against independent long-double reference; reset, greedy, context and weights guards\n";}
