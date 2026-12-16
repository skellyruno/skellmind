#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace skell::mind {
// Same full-batch logistic update as preference_lab.py. No allocations in the iteration loop.
inline std::vector<double> train_preferences(const std::vector<double>& initial,const std::vector<double>& x,const std::vector<unsigned>& labels,double penalty){
    const auto d=initial.size(),n=labels.size();
    if(!d||d>32||n<16||n>1024||x.size()!=n*d||!std::isfinite(penalty)||penalty<0||penalty>1)throw std::invalid_argument("training bounds");
    for(double v:initial)if(!std::isfinite(v)||std::abs(v)>1)throw std::invalid_argument("initial weights");
    for(double v:x)if(!std::isfinite(v)||std::abs(v)>2)throw std::invalid_argument("feature difference");
    for(auto v:labels)if(v>1)throw std::invalid_argument("label domain");
    auto w=initial,grad=initial;
    for(unsigned step=0;step<300;++step){
        for(std::size_t j=0;j<d;++j)grad[j]=penalty*w[j];
        for(std::size_t i=0;i<n;++i){double dot=0.;for(std::size_t j=0;j<d;++j)dot+=w[j]*x[i*d+j];
            const double error=(1./(1.+std::exp(-std::clamp(dot,-50.,50.)))-double(labels[i]))/double(n);
            for(std::size_t j=0;j<d;++j)grad[j]+=error*x[i*d+j];}
        for(std::size_t j=0;j<d;++j)w[j]=std::clamp(w[j]-.5*grad[j],-8.,8.);
    }return w;
}
}
