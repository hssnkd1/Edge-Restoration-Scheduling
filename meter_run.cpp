// Linux measurement driver. Reuse the exact scheduling and inference implementation.
#define EDGE_MEASUREMENT_DRIVER
#include "schedule.cpp"
#include <time.h>

static int64_t monotonic_ns() {
    struct timespec t;
    check(clock_gettime(CLOCK_MONOTONIC,&t)==0,"CLOCK_MONOTONIC");
    return int64_t(t.tv_sec)*1000000000LL+t.tv_nsec;
}

int main(int argc,char** argv) {
    check(argc==6,"meter_run DATASET RHO BLOCKS ROUND OUTPUT_STEM");
    string ds=argv[1], stem=argv[5];
    check(ds=="gaussian" || ds=="defocus" || ds=="noisy", "main dataset");
    double load=stod(argv[2]);
    int blocks=stoi(argv[3]), round=stoi(argv[4]);
    check((load==.5 || load==.95) && blocks>=1 && blocks<=40 && round>=0,"parameters");
    p.load();
    ifstream inputs("results/arrivals.txt");
    for (auto &block:in) for (auto &x:block) {
        inputs>>x.id>>x.pois>>x.burst>>x.d;
        check(bool(inputs) && x.id>=0 && x.id<10000 && isfinite(x.burst) &&
              x.burst>=0 && (x.d==4 || x.d==8),"arrival");
    }
    check(isfinite(p.B) && p.B>0,"calibrated time");
    FILE* f=fopen(("data/"+ds+".bin").c_str(),"rb");
    int n=0; readbytes(f,&n,4); check(n==10000,"frame count");
    frames.resize(n); readbytes(f,frames.data(),sizeof(Record)*n); fclose(f);
    net.load();
    Observation tmp;
    for(int i=0;i<32;i++) trace(frames[i].image,frames[i].truth,net,z,cnn,tmp);

    // Reserve and touch storage before timing. No logging or scoring in a window.
    vector<Block> releases(blocks);
    for(int b=0;b<blocks;b++) releases[b]=stream(b,1,load);
    vector<Batch> output(blocks);
    vector<Sample> unused;
    vector<int> order={1,2,3,7,11,13};
    rotate(order.begin(),order.begin()+round%order.size(),order.end());
    ofstream windows(stem+".csv"), detail(stem+".blocks.csv");
    check(bool(windows)&&bool(detail),"output files");
    windows<<"round,dataset,rho,policy,start_ns,end_ns,arrivals,served,timely,correct,success,p95_ms,steps\n";
    detail<<"round,dataset,rho,policy,block,served,timely,correct,success,steps\n";
    for(int ix:order) {
        const auto& scheme=schemes[ix];
        const auto t0=monotonic_ns();
        for(int b=0;b<blocks;b++) output[b]=process<true>(scheme,releases[b],unused);
        const auto t1=monotonic_ns();
        vector<double> latency;
        int served=0,timely=0,correct=0,success=0,steps=0;
        for(int b=0;b<blocks;b++) {
            int s=0,t=0,c=0,g=0,k=0;
            for(const auto& j:output[b].out) if(j.depth>=0) {
                bool ontime=j.delay<=j.deadline, right=j.pred==frames[j.id].label;
                s++; t+=ontime; c+=right; g+=ontime&&right; k+=j.depth;
                latency.push_back(j.delay/1000.);
            }
            served+=s; timely+=t; correct+=c; success+=g; steps+=k;
            detail<<round<<','<<ds<<','<<load<<','<<scheme.name<<','<<b<<','
                  <<s<<','<<t<<','<<c<<','<<g<<','<<k<<'\n';
        }
        sort(latency.begin(),latency.end());
        windows<<round<<','<<ds<<','<<load<<','<<scheme.name<<','<<t0<<','<<t1
               <<','<<blocks*NUM<<','<<served<<','<<timely<<','<<correct<<','<<success<<',';
        if(served) windows<<setprecision(12)<<latency[size_t(ceil(.95*served))-1];
        windows<<','<<steps<<'\n';
        windows.flush(); detail.flush();
        check(bool(windows)&&bool(detail),"measurement log write");
    }
}
