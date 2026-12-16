#include "../src/specialist.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
using skell::mind::Specialist;
static std::vector<double> values(std::istream& in,std::size_t n){std::vector<double> v(n);for(auto& x:v)if(!(in>>x))throw std::runtime_error("truncated numeric data");return v;}
int main(int argc,char** argv){try{
    Specialist small(2,0,2,{1,2,-1,-2},{0,0},{},{});std::vector<double> x{2,3},scratch,out(2);small.logits(x,scratch,out);if(out!=std::vector<double>{8,-8})return 1;
    try{small.logits(x,scratch,x);return 2;}catch(const std::invalid_argument&){}
    x[0]=std::numeric_limits<double>::infinity();try{small.logits(x,scratch,out);return 3;}catch(const std::invalid_argument&){}
    if(argc==1){std::cout<<"PASS native specialist input guards\n";return 0;}
    if(argc!=3)return 4;
    std::ifstream model(argv[1],std::ios::binary|std::ios::ate),fixture(argv[2],std::ios::binary|std::ios::ate);
    if(!model||!fixture||model.tellg()>32*1024*1024||fixture.tellg()>64*1024*1024)return 5;
    model.seekg(0);fixture.seekg(0);std::size_t d=0,h=0,k=0,n=0;unsigned version=0;
    if(!(model>>version>>d>>h>>k)||version!=1||!d||d>2048||h>256||k<2||k>128)return 6;
    auto w1=values(model,d*(h?h:k)),b1=values(model,h?h:k),w2=values(model,h*k),b2=values(model,h?k:0);model>>std::ws;if(!model.eof())return 7;
    Specialist head(d,h,k,std::move(w1),std::move(b1),std::move(w2),std::move(b2));scratch.resize(h);out.resize(k);
    if(!(fixture>>n)||!n||n>4096)return 8;
    double error=0;for(std::size_t i=0;i<n;++i){x=values(fixture,d);auto want=values(fixture,k);head.logits(x,scratch,out);for(std::size_t j=0;j<k;++j){if(!std::isfinite(want[j]))return 9;error=std::max(error,std::abs(out[j]-want[j]));}if(std::max_element(out.begin(),out.end())-out.begin()!=std::max_element(want.begin(),want.end())-want.begin())return 10;}
    fixture>>std::ws;if(!fixture.eof()||error>1e-8)return 11;
    std::cout<<"PASS "<<n<<" native predictions, "<<n*k<<" logits, max error "<<error<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 12;}}
