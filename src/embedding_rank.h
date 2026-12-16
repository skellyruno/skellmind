#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace skell::mind {
// Cosine nearest-neighbor ranking. Vectors are supplied by an external encoder.
inline std::size_t embedding_rank(const std::vector<std::vector<double>>& docs,const std::vector<double>& query){
    const auto d=query.size();if(!d||d>2048||docs.empty()||docs.size()>4096)throw std::invalid_argument("embedding shape");
    auto norm=[d](const std::vector<double>& v){if(v.size()!=d)throw std::invalid_argument("embedding shape");double sum=0.;for(auto x:v){if(!std::isfinite(x)||std::abs(x)>1e6)throw std::invalid_argument("embedding domain");sum+=x*x;}return std::sqrt(sum);};
    const double qn=norm(query);std::size_t winner=docs.size();double best=0.;bool tie=false;
    for(std::size_t i=0;i<docs.size();++i){double dn=norm(docs[i]);if(qn==0.||dn==0.)continue;double dot=0.;for(std::size_t j=0;j<d;++j)dot+=query[j]*docs[i][j];const double score=dot/(qn*dn);if(score>best+1e-12){best=score;winner=i;tie=false;}else if(std::abs(score-best)<=1e-12)tie=true;}
    return tie?docs.size():winner;
}
}
