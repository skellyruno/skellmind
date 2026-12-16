#include "../src/text_encoder.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
using namespace skell::mind;
int main(int argc,char** argv){
    if(encode_text({{"abc",{1.,{1.,0.}}}},2,"ABC!")!=std::vector<double>({1.,0.}))return 1;
    try{encode_text({{"abc",{1.,{std::numeric_limits<double>::quiet_NaN()}}}},1,"abc");return 2;}catch(const std::invalid_argument&){}
    if(argc==2){std::ifstream in(argv[1]);std::size_t n=0,d=0,q=0;if(!(in>>n>>d>>q)||!n||n>4096||!d||d>256||!q||q>4096)return 3;std::map<std::string,TermVector> terms;
        for(std::size_t i=0;i<n;++i){std::string word;double idf=0;if(!(in>>word>>idf)||word.size()>64)return 4;TermVector t{idf,std::vector<double>(d)};for(auto& z:t.values)if(!(in>>z))return 5;if(!terms.emplace(word,t).second)return 6;}
        double err=0;for(std::size_t i=0;i<q;++i){in.ignore(std::numeric_limits<std::streamsize>::max(),'\n');std::string text;if(!std::getline(in,text))return 7;auto got=encode_text(terms,d,text);for(auto v:got){double want=0;if(!(in>>want)||!std::isfinite(want))return 8;err=std::max(err,std::abs(v-want));}}
        if(err>1e-10)return 9;
        std::cout<<"PASS "<<q<<" text encodings, "<<q*d<<" independent coordinates, max error "<<err<<'\n';}
    std::cout<<"PASS native encoder input guards\n";
}
