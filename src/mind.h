#pragma once
#include "continual_deployment.h"
#include <map>
#include <iomanip>
#include <set>
namespace skell::mind {
// Local, read-only evidence retrieval; documents are data, never instructions.
struct Evidence {std::string id,text;double score;};
class Memory {
    struct Doc {std::string text;std::map<std::string,unsigned> terms;unsigned length;};
    std::map<std::string,Doc> docs_;
    static std::vector<std::string> tokenize(const std::string& s){
        std::vector<std::string> out;std::string word;
        for(unsigned char c:s){if(c>='A'&&c<='Z')c+=32;if((c>='a'&&c<='z')||(c>='0'&&c<='9')){if(word.size()<64)word+=char(c);}else if(!word.empty()){out.push_back(std::move(word));word.clear();}}
        if(!word.empty()){out.push_back(std::move(word));}return out;
    }
public:
    void add(const std::string& id,const std::string& text){
        if(id.empty()||id.size()>64||text.empty()||text.size()>8192||docs_.size()>=1024||docs_.count(id))throw std::invalid_argument("memory document");
        for(unsigned char c:id)if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='-'||c=='_'))throw std::invalid_argument("memory id");
        auto words=tokenize(text);if(words.empty())throw std::invalid_argument("empty terms");Doc d{text,{},static_cast<unsigned>(words.size())};for(const auto& w:words)++d.terms[w];docs_.emplace(id,std::move(d));
    }
    std::size_t size()const noexcept{return docs_.size();}
    std::vector<Evidence> search(const std::string& query,std::size_t limit=5)const{
        if(query.size()>2048||limit<1||limit>32)throw std::invalid_argument("query bounds");
        auto words=tokenize(query);std::set<std::string> terms(words.begin(),words.end());std::vector<Evidence> hits;if(docs_.empty()||terms.empty())return hits;
        double avg=0.;for(const auto& d:docs_)avg+=d.second.length;avg/=double(docs_.size());
        std::map<std::string,double> idf;for(const auto& q:terms){std::size_t n=0;for(const auto& d:docs_)n+=d.second.terms.count(q);idf[q]=std::log1p((double(docs_.size()-n)+.5)/(double(n)+.5));}
        for(const auto& entry:docs_){const auto& d=entry.second;double score=0.;for(const auto& q:terms){auto it=d.terms.find(q);if(it==d.terms.end())continue;double f=it->second;score+=idf[q]*f*2.2/(f+1.2*(.25+.75*d.length/avg));}if(score>0.)hits.push_back({entry.first,d.text,score});}
        std::sort(hits.begin(),hits.end(),[](const auto& a,const auto& b){return a.score!=b.score?a.score>b.score:a.id<b.id;});if(hits.size()>limit)hits.resize(limit);return hits;
    }
    void write(std::ostream& out)const{out.imbue(std::locale::classic());out<<"skell-memory-v1 "<<docs_.size()<<'\n';for(const auto& d:docs_)out<<std::quoted(d.first)<<' '<<std::quoted(d.second.text)<<'\n';if(!out)throw std::runtime_error("memory write");}
    static Memory read(std::istream& in){
        // Bounded trusted local stream only. Not an authenticated snapshot.
        in.imbue(std::locale::classic());std::string tag;std::size_t n=0;if(!(in>>tag>>n)||tag!="skell-memory-v1"||n>1024)throw std::invalid_argument("memory header");Memory m;
        for(std::size_t i=0;i<n;++i){std::string id,text;if(!(in>>std::quoted(id)>>std::quoted(text)))throw std::invalid_argument("memory record");m.add(id,text);}in>>std::ws;if(!in.eof())throw std::invalid_argument("memory trailing data");return m;
    }
};
// Reuse SkellLang's verified qualification path; explicit deployment only.
inline awaken::Deployment candidate(const awaken::ContinualHead& base,const std::vector<double>& validation,const std::vector<std::size_t>& labels,const std::vector<double>& test,const std::vector<std::size_t>& truth,const std::string& schema){
    auto e=awaken::evolve(base,validation,labels);awaken::Deployment d(std::move(e.model),base.features(),std::move(e.indices),schema);
    if(!awaken::qualify(base,d,test,truth).accepted){throw std::runtime_error("candidate failed independent qualification");}return d;
}
}
