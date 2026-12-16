#pragma once
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace skell::mind {
struct TermVector {double idf;std::vector<double> values;};
// ASCII research tokenizer; learned weights supplied as numeric data.
inline std::vector<double> encode_text(const std::map<std::string,TermVector>& terms,std::size_t dim,const std::string& text){
    if(!dim||dim>256||terms.empty()||terms.size()>4096||text.size()>4096)throw std::invalid_argument("encoder bounds");
    for(const auto& kv:terms){const auto& t=kv.second;if(t.values.size()!=dim||!std::isfinite(t.idf)||t.idf<=0||t.idf>100)throw std::invalid_argument("term shape");for(auto z:t.values)if(!std::isfinite(z)||std::abs(z)>100)throw std::invalid_argument("term value");}
    std::map<std::string,unsigned> counts;std::string token;
    auto flush=[&]{for(std::size_t i=0;i<token.size();i+=64){auto s=token.substr(i,64);if(s.size()>=2&&terms.count(s))++counts[s];}token.clear();};
    for(unsigned char c:text){if(c>='A'&&c<='Z')c=static_cast<unsigned char>(c+32);if((c>='a'&&c<='z')||(c>='0'&&c<='9'))token+=static_cast<char>(c);else flush();}flush();
    std::vector<double> out(dim);for(const auto& kv:counts){const auto& t=terms.at(kv.first);for(std::size_t i=0;i<dim;++i)out[i]+=double(kv.second)*t.idf*t.values[i];}
    double ss=0;for(auto z:out)ss+=z*z;if(ss>1e-24){const auto n=std::sqrt(ss);for(auto& z:out)z/=n;}else for(auto& z:out)z=0.;return out;
}
}
