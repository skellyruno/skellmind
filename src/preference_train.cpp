#include "preference_train.h"
#include <iomanip>
#include <iostream>
int main(){try{
    std::size_t d=0,n=0;double penalty=0.;
    if(!(std::cin>>d>>n>>penalty)||!d||d>32||n<16||n>1024)return 2;
    std::vector<double> w(d),x(n*d);std::vector<unsigned> y(n);
    for(auto& v:w)if(!(std::cin>>v))return 2;
    for(std::size_t i=0;i<n;++i){for(std::size_t j=0;j<d;++j)if(!(std::cin>>x[i*d+j]))return 2;if(!(std::cin>>y[i]))return 2;}
    std::cin>>std::ws;if(!std::cin.eof())return 2;
    auto out=skell::mind::train_preferences(w,x,y,penalty);
    std::cout<<std::setprecision(17);for(double v:out)std::cout<<v<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
