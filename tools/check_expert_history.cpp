#include "wizza_budget.hpp"
#include <cassert>
int main() {
    wizza::ExpertHistory h;
    int32_t resident[]{0,-1,-1,9,-1};
    int32_t route[]{0,1,1,2,3,2,-1,9};
    int picks[2]{};
    assert(h.predict(resident,5,picks,2)==0);
    h.observe(route,8,resident,5);
    assert(h.predict(resident,5,picks,2)==2);
    assert(picks[0]==1 && picks[1]==2);
    h.observe(route,8,resident,5);
    assert(h.hits==2 && h.trials==2);
    resident[1]=0;
    assert(h.predict(resident,5,picks,2)==1 && picks[0]==2);
    int32_t cold[]{0,3};
    for(int i=0;i<10;++i) h.observe(cold,2,resident,5);
    assert(h.predict(resident,5,picks,2)==0);
}
