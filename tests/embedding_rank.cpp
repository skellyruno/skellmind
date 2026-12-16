#include "../src/embedding_rank.h"
#include <fstream>
#include <iostream>
#include <limits>
using skell::mind::embedding_rank;
int main(int argc,char** argv){
    if(embedding_rank({{1,0},{0,1}},{1,0})!=0||embedding_rank({{1,0},{1,0}},{1,0})!=2||embedding_rank({{1,0}},{0,0})!=1)return 1;
    try{embedding_rank({{1,0}},{std::numeric_limits<double>::infinity(),0});return 2;}catch(const std::invalid_argument&){}
    if(argc==2){std::ifstream in(argv[1]);std::size_t n=0,d=0,q=0;if(!(in>>n>>d>>q)||!n||n>4096||!d||d>2048||!q||q>4096)return 3;
        std::vector<std::vector<double>> docs(n,std::vector<double>(d)),queries(q,std::vector<double>(d));for(auto* rows:{&docs,&queries})for(auto& row:*rows)for(auto& x:row)if(!(in>>x))return 4;
        for(const auto& row:queries){std::size_t expected=0;if(!(in>>expected)||embedding_rank(docs,row)!=expected)return 5;}
        std::cout<<"PASS "<<q<<" learned embedding rankings against Python reference\n";}
    std::cout<<"PASS native cosine ranker, tie, zero and nonfinite rejection\n";
}
