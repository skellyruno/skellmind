#pragma once
#include "kv_cache.h"
#include <utility>
namespace skell::mind {
// One research decoder block with explicit learned-weight slots, absolute
// positional embeddings, RMS normalization, causal attention and ReLU FFN.
// This consumes supplied weights; it is not a trained model or tokenizer.
struct DecoderWeights {
    std::size_t vocab,heads,width,hidden,context;
    std::vector<double> tokens,positions,q,k,v,o,up,down,readout;
    std::size_t dim()const{
        if(!vocab||vocab>512||!heads||heads>8||!width||width>32||heads*width>128||!hidden||hidden>256||!context||context>256)throw std::invalid_argument("decoder shape");
        return heads*width;
    }
    void validate()const{
        const auto d=dim();
        auto check=[](const auto& a,std::size_t n){if(a.size()!=n)throw std::invalid_argument("decoder weights shape");for(auto x:a)if(!std::isfinite(x)||std::abs(x)>.5)throw std::invalid_argument("decoder weights domain");};
        check(tokens,vocab*d);check(positions,context*d);for(const auto* a:{&q,&k,&v,&o})check(*a,d*d);check(up,hidden*d);check(down,d*hidden);check(readout,vocab*d);
    }
};
class Decoder {
    DecoderWeights w_;std::size_t d_;KVCache cache_;
    std::vector<double> x_,norm_,q_,k_,v_,a_,h_,res_,logits_;
    static DecoderWeights verified(DecoderWeights w){w.validate();return w;}
    static void rms(const std::vector<double>& x,std::vector<double>& y){double ss=0.;for(auto z:x)ss+=z*z;const auto s=1./std::sqrt(ss/double(x.size())+1e-5);for(std::size_t i=0;i<x.size();++i)y[i]=x[i]*s;}
    static void project(const std::vector<double>& x,const std::vector<double>& m,std::vector<double>& y){const auto s=1./std::sqrt(double(x.size()));for(std::size_t i=0;i<y.size();++i){double z=0.;for(std::size_t j=0;j<x.size();++j)z+=m[i*x.size()+j]*x[j];y[i]=z*s;}}
public:
    explicit Decoder(DecoderWeights w):w_(verified(std::move(w))),d_(w_.dim()),cache_(w_.heads,w_.width,w_.context),x_(d_),norm_(d_),q_(d_),k_(d_),v_(d_),a_(d_),h_(w_.hidden),res_(d_),logits_(w_.vocab){}
    void reset()noexcept{cache_.reset();}
    std::size_t size()const noexcept{return cache_.size();}
    const std::vector<double>& step(std::size_t token){
        const auto pos=cache_.size();if(token>=w_.vocab||pos>=w_.context)throw std::invalid_argument("decoder token/context");
        for(std::size_t i=0;i<d_;++i)x_[i]=w_.tokens[token*d_+i]+w_.positions[pos*d_+i];
        rms(x_,norm_);project(norm_,w_.q,q_);project(norm_,w_.k,k_);project(norm_,w_.v,v_);cache_.append(q_,k_,v_,a_);project(a_,w_.o,res_);
        for(std::size_t i=0;i<d_;++i)x_[i]+=res_[i];
        rms(x_,norm_);project(norm_,w_.up,h_);for(auto& z:h_)z=std::max(0.,z);project(h_,w_.down,res_);
        for(std::size_t i=0;i<d_;++i)x_[i]+=res_[i];
        rms(x_,norm_);project(norm_,w_.readout,logits_);return logits_;
    }
    std::size_t greedy(std::size_t token){const auto& z=step(token);return static_cast<std::size_t>(std::max_element(z.begin(),z.end())-z.begin());}
};
}
