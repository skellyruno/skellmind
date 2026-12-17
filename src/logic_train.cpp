// R17: full native training and bounded batch inference for the Academy transformer.
#include "logic_model.h"
#include <iostream>
#include <string>
#include <numeric>
using namespace skell_logic;
struct Example {unsigned rule,label;std::vector<unsigned> tokens;};
static std::vector<Example> dataset(const char* path){
    std::ifstream f;open(f,path,32*1024*1024);std::size_t count=0;if(!(f>>count)||!count||count>50000)throw std::invalid_argument("dataset size");
    std::vector<Example> data;data.reserve(count);for(std::size_t i=0;i<count;++i){Example e{};std::size_t n=0;if(!(f>>n>>e.rule>>e.label)||!n||n>64||e.rule>=4||e.label>1)throw std::invalid_argument("example header");
        e.tokens.resize(n);for(auto& t:e.tokens)if(!(f>>t)||t>=8)throw std::invalid_argument("token");if(symbolic(e.rule,e.tokens)!=(e.label!=0))throw std::invalid_argument("incorrect demonstration");data.push_back(std::move(e));}finish(f);return data;
}
static unsigned number(const char* s,unsigned lo,unsigned hi){std::string str(s);if(str.empty()||str.size()>10||str.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("argument");auto n=std::stoul(str);if(n<lo||n>hi)throw std::invalid_argument("argument bounds");return static_cast<unsigned>(n);}
static Model load(const char* path){std::ifstream f;open(f,path,1024*1024);return Model(f);}
static void save(const Model& m,const char* path){std::ofstream f(path);if(!f)throw std::runtime_error("output");m.save(f);}
static void train(Model& m,const std::vector<Example>& data,unsigned epochs,unsigned seed){
    Parameters first=zero(),second=zero();std::mt19937 rng(seed);std::vector<std::size_t> order(data.size());std::iota(order.begin(),order.end(),0);unsigned step=0;double beta1=1,beta2=1;
    for(unsigned ep=0;ep<epochs;++ep){std::shuffle(order.begin(),order.end(),rng);double total=0;
        for(std::size_t i=0;i<order.size();i+=32){auto g=zero();const auto len=std::min(std::size_t(32),order.size()-i);for(std::size_t j=0;j<len;++j){const auto& e=data[order[i+j]];total+=m.loss(e.rule,e.tokens,e.label,&g);}
            ++step;beta1*=.9;beta2*=.999;double sq=0;for(const auto& v:g)for(double x:v)sq+=(x/static_cast<double>(len))*(x/static_cast<double>(len));const double scale=1./std::max(1.,std::sqrt(sq));
            for(std::size_t k=0;k<g.size();++k)for(std::size_t j=0;j<g[k].size();++j){auto x=g[k][j]/static_cast<double>(len)*scale;auto& a=first[k][j];auto& b=second[k][j];a=.9*a+.1*x;b=.999*b+.001*x*x;m.w[k][j]-=.002*(a/(1.-beta1))/(std::sqrt(b/(1.-beta2))+1e-8);if(!std::isfinite(m.w[k][j]))throw std::runtime_error("nonfinite parameter");}
        }
        std::cout<<"epoch "<<ep+1<<" loss "<<std::setprecision(12)<<total/static_cast<double>(data.size())<<" steps "<<step<<'\n';
    }
}
static void gradients(){
    double worst=0;std::size_t checked=0;
    for(unsigned h:{1u,2u,4u})for(bool pool:{false,true}){Model m(h,pool,17001);const std::vector<unsigned> t={0,6,1,4,3};auto g=zero();m.loss(1,t,0,&g);
        for(std::size_t k=0;k<g.size();++k){for(std::size_t j=0;j<g[k].size();++j){const double a=m.w[k][j],eps=1e-5;m.w[k][j]=a+eps;double hi=m.loss(1,t,0);m.w[k][j]=a-eps;double lo=m.loss(1,t,0);m.w[k][j]=a;double approx=(hi-lo)/(2*eps);worst=std::max(worst,std::abs(approx-g[k][j]));++checked;}}
    }
    std::cout<<"gradient checks "<<checked<<" max_abs_error "<<std::setprecision(12)<<worst<<'\n';if(worst>2e-6)throw std::runtime_error("gradient mismatch");
}
int main(int argc,char** argv){try{
    if(argc==2&&std::string(argv[1])=="gradcheck"){gradients();return 0;}
    if(argc==6&&std::string(argv[1])=="init"){Model m(number(argv[2],1,4),number(argv[3],0,1)!=0,number(argv[4],0,1000000000));save(m,argv[5]);return 0;}
    if(argc==4&&std::string(argv[1])=="gradient"){auto m=load(argv[2]);auto data=dataset(argv[3]);auto g=zero();double loss=0;for(const auto& e:data)loss+=m.loss(e.rule,e.tokens,e.label,&g);std::cout<<std::setprecision(17)<<loss<<"\n";for(const auto& v:g){for(double x:v)std::cout<<x<<" ";std::cout<<"\n";}return 0;}
    if(argc==4&&std::string(argv[1])=="score"){auto m=load(argv[2]);auto data=dataset(argv[3]);std::cout<<std::setprecision(17);for(const auto& e:data){const auto z=m.logits(e.rule,e.tokens);std::cout<<int(z[1]>z[0])<<' '<<z[0]<<' '<<z[1]<<'\n';}return 0;}
    if(argc==7&&std::string(argv[1])=="fit"){auto m=load(argv[2]);auto data=dataset(argv[3]);train(m,data,number(argv[5],1,50),number(argv[6],0,1000000000));save(m,argv[4]);return 0;}
    throw std::invalid_argument("usage: gradcheck | init heads pool seed output | score weights data | fit weights data output epochs seed");
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
