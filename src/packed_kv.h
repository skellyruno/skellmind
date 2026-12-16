#pragma once
#include "kv_cache.h"
namespace skell::mind {
// Optional head-major layout with four-way dot reduction. Bounded native research.
class PackedKV {
    std::size_t heads_,width_,capacity_,used_=0;
    std::vector<double> keys_,values_,scores_;
    static std::size_t checked(std::size_t h,std::size_t w,std::size_t c){
        if(!h||h>16||!w||w>128||!c||c>256)throw std::invalid_argument("cache shape");
        return h*w*c;
    }
    static double dot(const double* a,const double* b,std::size_t n){
        double s0=0,s1=0,s2=0,s3=0;std::size_t i=0;
        for(;i+4<=n;i+=4){s0+=a[i]*b[i];s1+=a[i+1]*b[i+1];s2+=a[i+2]*b[i+2];s3+=a[i+3]*b[i+3];}
        double sum=(s0+s1)+(s2+s3);for(;i<n;++i)sum+=a[i]*b[i];return sum;
    }
public:
    PackedKV(std::size_t h,std::size_t w,std::size_t c):heads_(h),width_(w),capacity_(c),keys_(checked(h,w,c)),values_(keys_.size()),scores_(c){}
    std::size_t size()const noexcept{return used_;}
    void reset()noexcept{used_=0;}
    void append(const std::vector<double>& q,const std::vector<double>& k,const std::vector<double>& v,std::vector<double>& out){
        const auto n=heads_*width_;
        if(used_==capacity_||q.size()!=n||k.size()!=n||v.size()!=n||out.size()!=n||&out==&q||&out==&k||&out==&v)throw std::invalid_argument("append shape");
        for(const auto* a:{&q,&k,&v})for(double x:*a)if(!std::isfinite(x)||std::abs(x)>100.)throw std::invalid_argument("input domain");
        const double scale=1./std::sqrt(double(width_));
        for(std::size_t h=0;h<heads_;++h){
            const auto offset=h*width_,base=h*capacity_*width_,pos=base+used_*width_;
            std::copy_n(k.data()+offset,width_,keys_.data()+pos);std::copy_n(v.data()+offset,width_,values_.data()+pos);
            double top=-1e300;
            for(std::size_t j=0;j<=used_;++j){scores_[j]=dot(q.data()+offset,keys_.data()+base+j*width_,width_)*scale;top=std::max(top,scores_[j]);}
            double total=0.;for(std::size_t j=0;j<=used_;++j){scores_[j]=std::exp(scores_[j]-top);total+=scores_[j];}
            double* dest=out.data()+offset;std::fill_n(dest,width_,0.);
            for(std::size_t j=0;j<=used_;++j){const double weight=scores_[j];const double* value=values_.data()+base+j*width_;for(std::size_t d=0;d<width_;++d)dest[d]+=weight*value[d];}
            const double inv=1./total;for(std::size_t d=0;d<width_;++d)dest[d]*=inv;
        }++used_;
    }
};
}
