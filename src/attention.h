#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace skell::mind {
// Bounded native single-head causal scaled dot-product attention. Inputs are
// already projected Q/K/V; this is an inference primitive, not a trained LLM.
inline std::vector<double> causal_attention(std::size_t tokens,std::size_t width,const std::vector<double>& q,const std::vector<double>& k,const std::vector<double>& v){
    if(!tokens||tokens>256||!width||width>128||q.size()!=tokens*width||k.size()!=q.size()||v.size()!=q.size())throw std::invalid_argument("attention shape");
    for(const auto* a:{&q,&k,&v})for(double x:*a)if(!std::isfinite(x)||std::abs(x)>100.)throw std::invalid_argument("attention domain");
    std::vector<double> y(q.size()),scores(tokens);const double scale=1./std::sqrt(double(width));
    for(std::size_t i=0;i<tokens;++i){double top=-1e300;
        for(std::size_t j=0;j<=i;++j){double dot=0.;for(std::size_t d=0;d<width;++d)dot+=q[i*width+d]*k[j*width+d];scores[j]=dot*scale;top=std::max(top,scores[j]);}
        double total=0.;for(std::size_t j=0;j<=i;++j){scores[j]=std::exp(scores[j]-top);total+=scores[j];}
        for(std::size_t j=0;j<=i;++j){const double p=scores[j]/total;for(std::size_t d=0;d<width;++d)y[i*width+d]+=p*v[j*width+d];}
    }return y;
}
}
