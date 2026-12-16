#pragma once
#include "attention.h"
namespace skell::mind {
// Bounded multi-head cache for preprojected Q/K/V. No allocations on append
// after construction; each head attends only to its own prefix.
class KVCache {
    std::size_t heads_,width_,stride_,capacity_,used_=0;
    std::vector<double> keys_,values_,scratch_;
    static std::size_t stride(std::size_t heads,std::size_t width,std::size_t capacity){
        if(!heads||heads>16||!width||width>128||!capacity||capacity>256)throw std::invalid_argument("cache shape");
        return heads*width;
    }
public:
    KVCache(std::size_t heads,std::size_t width,std::size_t capacity):heads_(heads),width_(width),stride_(stride(heads,width,capacity)),capacity_(capacity),keys_(capacity*stride_),values_(capacity*stride_),scratch_(capacity){}
    std::size_t size()const noexcept{return used_;}
    void reset()noexcept{used_=0;}
    void append(const std::vector<double>& q,const std::vector<double>& k,const std::vector<double>& v,std::vector<double>& output){
        if(used_==capacity_||q.size()!=stride_||k.size()!=stride_||v.size()!=stride_||output.size()!=stride_||&output==&q||&output==&k||&output==&v)throw std::invalid_argument("cache append shape");
        for(const auto* a:{&q,&k,&v})for(double x:*a)if(!std::isfinite(x)||std::abs(x)>100.)throw std::invalid_argument("cache input domain");
        std::copy(k.begin(),k.end(),keys_.begin()+used_*stride_);std::copy(v.begin(),v.end(),values_.begin()+used_*stride_);
        std::fill(output.begin(),output.end(),0.);const double scale=1./std::sqrt(double(width_));
        for(std::size_t h=0;h<heads_;++h){auto start=h*width_;double top=-1e300;
            for(std::size_t j=0;j<=used_;++j){double dot=0.;for(std::size_t d=0;d<width_;++d)dot+=q[start+d]*keys_[j*stride_+start+d];scratch_[j]=dot*scale;top=std::max(top,scratch_[j]);}
            double total=0.;for(std::size_t j=0;j<=used_;++j){scratch_[j]=std::exp(scratch_[j]-top);total+=scratch_[j];}
            for(std::size_t j=0;j<=used_;++j){auto p=scratch_[j]/total;for(std::size_t d=0;d<width_;++d)output[start+d]+=p*values_[j*stride_+start+d];}
        }++used_;
    }
};
}
