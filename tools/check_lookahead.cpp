#include "wizza_budget.hpp"
#include <cassert>
#include <limits>
int main(){
    wizza::DraftLookahead off(.32,false), fast(.32,true), expensive(.32,true), degenerate(.32,true);
    for(int i=0;i<512;++i){
        int n=i%6+1;
        off.observe(n,0,2);
        fast.observe(n,0,10+n*.2);
        expensive.observe(n,n-1,1+n*5);
        degenerate.observe(2,1,5);
    }
    assert(off.threshold==.32 && off.rounds==0);
    assert(degenerate.threshold==.32 && degenerate.updates==0);
    assert(fast.threshold>=.32*.65 && fast.threshold<.24);
    assert(expensive.threshold<=.32*1.4 && expensive.threshold>.40);
    const int n=fast.rounds;
    fast.observe(0,0,2);
    fast.observe(5,-1,3);
    fast.observe(2,2,3);
    fast.observe(2,1,std::numeric_limits<double>::quiet_NaN());
    fast.observe(2,1,110);
    assert(n==fast.rounds);
}