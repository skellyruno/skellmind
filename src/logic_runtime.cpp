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
using V=std::vector<double>;
using Row=std::array<double,16>;
static V read(std::istream& in,std::size_t n){V v(n);for(auto& x:v)if(!(in>>x)||!std::isfinite(x)||std::abs(x)>1000.)throw std::invalid_argument("numeric domain");return v;}
static void end(std::istream& in){in>>std::ws;if(!in.eof())throw std::invalid_argument("trailing data");}
static void open(std::ifstream& f,const char* path,std::streamoff max){f.open(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()<0||f.tellg()>max)throw std::invalid_argument("file bounds");f.seekg(0);}
static V affine(const double* x,std::size_t d,const V& w,const V& b,std::size_t n){V z(n);for(std::size_t i=0;i<n;++i){z[i]=b[i];for(std::size_t j=0;j<d;++j)z[i]+=w[i*d+j]*x[j];}return z;}
static Row norm(const Row& x,const V& w,const V& b){double mean=0,var=0;for(double v:x)mean+=v;mean/=16.;for(double v:x){const double z=v-mean;var+=z*z;}const double inv=1./std::sqrt(var/16.+1e-5);Row y{};for(std::size_t j=0;j<16;++j)y[j]=(x[j]-mean)*inv*w[j]+b[j];return y;}
class Model {
    int pool_;V embedding_,rule_,position_,qkvw_,qkvb_,ow_,ob_,f1w_,f1b_,f2w_,f2b_,n1w_,n1b_,n2w_,n2b_,hw_,hb_;
public:
    explicit Model(std::istream& in){int version=0;if(!(in>>version>>pool_)||version!=1||(pool_!=0&&pool_!=1))throw std::invalid_argument("weight header");embedding_=read(in,128);rule_=read(in,64);position_=read(in,64);qkvw_=read(in,48*16);qkvb_=read(in,48);ow_=read(in,256);ob_=read(in,16);f1w_=read(in,32*16);f1b_=read(in,32);f2w_=read(in,16*32);f2b_=read(in,16);n1w_=read(in,16);n1b_=read(in,16);n2w_=read(in,16);n2b_=read(in,16);hw_=read(in,32);hb_=read(in,2);end(in);}
    std::array<double,2> logits(unsigned r,const std::vector<unsigned>& tokens)const{
        const auto n=tokens.size();if(r>=4||n<1||n>64||std::any_of(tokens.begin(),tokens.end(),[](unsigned t){return t>=8;}))throw std::invalid_argument("query domain");
        std::vector<Row> x(n),y(n);std::vector<V> qkv; qkv.reserve(n);
        for(std::size_t i=0;i<n;++i){for(std::size_t d=0;d<16;++d)x[i][d]=embedding_[tokens[i]*16+d]+rule_[r*16+d]+position_[(i%4)*16+d];qkv.push_back(affine(x[i].data(),16,qkvw_,qkvb_,48));}
        for(std::size_t i=0;i<n;++i){Row a{};for(std::size_t h=0;h<2;++h){V scores(n);double max=-std::numeric_limits<double>::infinity();for(std::size_t j=0;j<n;++j){double dot=0;for(std::size_t d=0;d<8;++d)dot+=qkv[i][h*8+d]*qkv[j][16+h*8+d];scores[j]=dot/std::sqrt(8.);max=std::max(max,scores[j]);}double total=0;for(auto& s:scores){s=std::exp(s-max);total+=s;}for(std::size_t j=0;j<n;++j)for(std::size_t d=0;d<8;++d)a[h*8+d]+=scores[j]/total*qkv[j][32+h*8+d];}
            auto z=affine(a.data(),16,ow_,ob_,16);Row residual{};for(std::size_t d=0;d<16;++d)residual[d]=x[i][d]+z[d];auto u=norm(residual,n1w_,n1b_);auto ff=affine(u.data(),16,f1w_,f1b_,32);for(auto& v:ff)v=std::max(0.,v);auto out=affine(ff.data(),32,f2w_,f2b_,16);for(std::size_t d=0;d<16;++d)residual[d]=u[d]+out[d];y[i]=norm(residual,n2w_,n2b_);}
        Row pooled{};if(pool_)pooled.fill(-std::numeric_limits<double>::infinity());for(const auto& row:y)for(std::size_t d=0;d<16;++d)pooled[d]=pool_?std::max(pooled[d],row[d]):pooled[d]+row[d];if(!pool_)for(auto& v:pooled)v/=static_cast<double>(n);auto z=affine(pooled.data(),16,hw_,hb_,2);if(!std::isfinite(z[0])||!std::isfinite(z[1]))throw std::runtime_error("nonfinite result");return {z[0],z[1]};
    }
};
static bool symbolic(unsigned rule,const std::vector<unsigned>& tokens){for(unsigned t:tokens){unsigned p=(t>>2)&1u,q=(t>>1)&1u,r=t&1u;bool ok=false;switch(rule){case 0:ok=!(p&&q)||r;break;case 1:ok=(p^q)==r;break;case 2:ok=!(p&&q);break;case 3:ok=(p|q)==r;break;default:throw std::invalid_argument("rule");}if(!ok)return false;}return true;}
static unsigned number(const char* s,unsigned max){std::string str(s);if(str.empty()||str.size()>3||str.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("integer");const auto n=std::stoul(str);if(n>max)throw std::invalid_argument("integer domain");return static_cast<unsigned>(n);}
int main(int argc,char** argv){try{
    if(argc<4)throw std::invalid_argument("usage: skell-logic weights verify fixture | query rule token ...");
    std::ifstream in;open(in,argv[1],1024*1024);Model model(in);const std::string mode=argv[2];
    if(mode=="verify"&&argc==4){std::ifstream f;open(f,argv[3],8*1024*1024);std::size_t n=0;if(!(f>>n)||n<1||n>10000)throw std::invalid_argument("fixture count");double err=0;std::size_t agreement=0;for(std::size_t i=0;i<n;++i){std::size_t len=0;unsigned r=0;if(!(f>>len>>r)||!len||len>64||r>=4)throw std::invalid_argument("fixture shape");std::vector<unsigned> t(len);for(auto& x:t)if(!(f>>x)||x>=8)throw std::invalid_argument("fixture token");const auto ref=read(f,2);const auto got=model.logits(r,t);for(std::size_t j=0;j<2;++j)err=std::max(err,std::abs(got[j]-ref[j]));if((got[1]>got[0])!=(ref[1]>ref[0]))throw std::runtime_error("class mismatch");agreement+=static_cast<std::size_t>((got[1]>got[0])==symbolic(r,t));}end(f);if(err>1e-10)throw std::runtime_error("numerical mismatch");std::cout<<"PASS "<<n<<" predictions, "<<2*n<<" logits, max error "<<err<<"; symbolic agreement "<<agreement<<'/'<<n<<'\n';return 0;}
    if(mode=="query"&&argc>=5&&argc<=68){const unsigned r=number(argv[3],3);std::vector<unsigned> t;for(int i=4;i<argc;++i)t.push_back(number(argv[i],7));auto z=model.logits(r,t);const bool exact=symbolic(r,t),neural=z[1]>z[0];std::cout<<std::boolalpha<<std::setprecision(17)<<"{\"answer\":"<<exact<<",\"neural_prediction\":"<<neural<<",\"agreement\":"<<(exact==neural)<<",\"logits\":["<<z[0]<<','<<z[1]<<"],\"engine\":\"exact_symbolic_with_neural_candidate\"}\n";return 0;}
    throw std::invalid_argument("unknown mode or arguments");
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
