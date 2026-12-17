// Standalone FP64 inference for the R16 small transformer. No Python dependency.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "logic_model.h"
using namespace skell_logic;
static V read(std::istream& in,std::size_t n){V v(n);for(auto& x:v)if(!(in>>x)||!std::isfinite(x)||std::abs(x)>1000.)throw std::invalid_argument("numeric domain");return v;}
static unsigned number(const char* s,unsigned max){std::string str(s);if(str.empty()||str.size()>3||str.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("integer");const auto n=std::stoul(str);if(n>max)throw std::invalid_argument("integer domain");return static_cast<unsigned>(n);}
int main(int argc,char** argv){try{
    if(argc<4)throw std::invalid_argument("usage: skell-logic weights verify fixture | query rule token ...");
    std::ifstream in;open(in,argv[1],1024*1024);Model model(in);const std::string mode=argv[2];
    if(mode=="verify"&&argc==4){std::ifstream f;open(f,argv[3],8*1024*1024);std::size_t n=0;if(!(f>>n)||n<1||n>10000)throw std::invalid_argument("fixture count");double err=0;std::size_t agreement=0;for(std::size_t i=0;i<n;++i){std::size_t len=0;unsigned r=0;if(!(f>>len>>r)||!len||len>64||r>=4)throw std::invalid_argument("fixture shape");std::vector<unsigned> t(len);for(auto& x:t)if(!(f>>x)||x>=8)throw std::invalid_argument("fixture token");const auto ref=read(f,2);const auto got=model.logits(r,t);for(std::size_t j=0;j<2;++j)err=std::max(err,std::abs(got[j]-ref[j]));if((got[1]>got[0])!=(ref[1]>ref[0]))throw std::runtime_error("class mismatch");agreement+=static_cast<std::size_t>((got[1]>got[0])==symbolic(r,t));}finish(f);if(err>1e-10)throw std::runtime_error("numerical mismatch");std::cout<<"PASS "<<n<<" predictions, "<<2*n<<" logits, max error "<<err<<"; symbolic agreement "<<agreement<<'/'<<n<<'\n';return 0;}
    if(mode=="query"&&argc>=5&&argc<=68){const unsigned r=number(argv[3],3);std::vector<unsigned> t;for(int i=4;i<argc;++i)t.push_back(number(argv[i],7));auto z=model.logits(r,t);const bool exact=symbolic(r,t),neural=z[1]>z[0];std::cout<<std::boolalpha<<std::setprecision(17)<<"{\"answer\":"<<exact<<",\"neural_prediction\":"<<neural<<",\"agreement\":"<<(exact==neural)<<",\"logits\":["<<z[0]<<','<<z[1]<<"],\"engine\":\"exact_symbolic_with_neural_candidate\"}\n";return 0;}
    throw std::invalid_argument("unknown mode or arguments");
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
