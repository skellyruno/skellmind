#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <utility>
namespace skell::mind {
// Isolated numeric task head. No mutation of the language model or execution of code.
class Specialist {
    std::size_t inputs_,hidden_,classes_;
    std::vector<double> w1_,b1_,w2_,b2_;
    static void check(const std::vector<double>& v,std::size_t n){
        if(v.size()!=n)throw std::invalid_argument("weight shape");
        for(double x:v)if(!std::isfinite(x)||std::abs(x)>1e6)throw std::invalid_argument("weight domain");
    }
public:
    Specialist(std::size_t d,std::size_t h,std::size_t k,std::vector<double> w1,std::vector<double> b1,std::vector<double> w2,std::vector<double> b2):inputs_(d),hidden_(h),classes_(k),w1_(std::move(w1)),b1_(std::move(b1)),w2_(std::move(w2)),b2_(std::move(b2)){
        if(!d||d>2048||h>256||k<2||k>128)throw std::invalid_argument("head shape");
        check(w1_,d*(h?h:k));check(b1_,h?h:k);check(w2_,h*k);check(b2_,h?k:0);
    }
    std::size_t inputs()const{return inputs_;}std::size_t hidden()const{return hidden_;}std::size_t classes()const{return classes_;}
    // Caller-provided buffers. No allocations, locks, or shared mutation on successful calls.
    void logits(const std::vector<double>& x,std::vector<double>& scratch,std::vector<double>& out)const{
        if(x.size()!=inputs_||scratch.size()!=hidden_||out.size()!=classes_||&x==&scratch||&x==&out||&scratch==&out)throw std::invalid_argument("input shape or alias");
        for(double z:x)if(!std::isfinite(z)||std::abs(z)>1e6)throw std::invalid_argument("input domain");
        auto& first=hidden_?scratch:out;
        for(std::size_t i=0;i<first.size();++i){double z=b1_[i];for(std::size_t j=0;j<inputs_;++j)z+=w1_[i*inputs_+j]*x[j];first[i]=hidden_&&z<0?0:z;}
        if(hidden_)for(std::size_t i=0;i<classes_;++i){double z=b2_[i];for(std::size_t j=0;j<hidden_;++j)z+=w2_[i*hidden_+j]*scratch[j];out[i]=z;}
    }
};
}
