// One kernel path, two clocks. Replay only reveals a checkpoint after paying for it.
#include "kernels.hpp"
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <numeric>
using namespace std;

constexpr int Q=8,F=4,NUM=250;
struct Policy {
    double B,init,cnn,b[J],edges[Q-1],cut[J-1][Q][F-1],acc[J-1][Q][F][J];
    void load(){
        ifstream f("models/policy.txt");
        f>>B>>init>>cnn;
        for(auto& x:b)f>>x;
        for(auto& x:edges)f>>x;
        for(auto& a:cut)for(auto& c:a)for(auto& x:c)f>>x;
        for(auto& a:acc)for(auto& c:a)for(auto& d:c)for(auto& x:d)f>>x;
        check(bool(f),"policy");
    }
    int choose(int j,double first,double residual,double left,int count,double price,double scale) const {
        int q=upper_bound(edges,edges+Q-1,first)-edges;
        const double* cuts=cut[j][q];
        int m=j?upper_bound(cuts,cuts+F-1,residual/max(first,1e-12))-cuts:0;
        double best=0, time=0;int pick=j;
        for(int l=j+1;l<J;l++){
            time+=scale*b[l]+.25;
            if(time>left)break;
            double value=acc[j][q][m][l]-acc[j][q][m][j]-price*count*time/B;
            if(value>best){best=value;pick=l;}
        }
        return pick;
    }
};
struct Sample{int label; Observation o;};
vector<Sample> load_csv(const string& s){
    vector<Sample> v; string line;ifstream f("results/"+s+".csv");
    getline(f,line);
    while(getline(f,line)){
        replace(line.begin(),line.end(),',',' ');
        istringstream ss(line);
        Sample d;int id,level,noise;auto& o=d.o;
        ss>>id>>d.label>>level>>noise>>o.input;
        for(int j=0;j<J;j++)ss>>o.r[j]>>o.block[j]>>o.net[j]>>o.mse[j]>>o.pred[j];
        check(bool(ss)&&id==int(v.size()),"profile id");v.push_back(d);
    }
    check(v.size()==(s=="external"?2000u:10000u),"test cases");return v;
}
struct Job {int id;double arrival, deadline;};
struct Output {int id,pred,depth,q;double delay,service,deadline,control;};
struct Config{
    string name;int cap;bool fifo,guard,adapt,one;
    double price=.02,scale=1,over=1;
    bool separate=false;
};
const vector<Config> schemes={
    {"FIFO6",2,true,false,false,false},
    {"EDF0",0,false,false,false,false},
    {"EDF2",1,false,false,false,false},
    {"EDF6",2,false,false,false,false},
    {"EDF14",3,false,false,false,false},
    {"EDF30",4,false,false,false,false},
    {"Cap2",1,false,true,false,false},
    {"Cap6",2,false,true,false,false},
    {"Cap14",3,false,true,false,false},
    {"Cap30",4,false,true,false,false},
    {"Head",4,false,false,true,false},
    {"Initial",4,false,true,true,true},
    {"Free",4,false,true,true,false,0.0},
    {"Adaptive",4,false,true,true,false},
    {"PriceLow",4,false,true,true,false,.005},
    {"PriceHigh",4,false,true,true,false,.06},
    {"ReserveLow",4,false,true,true,false,.02,.8},
    {"ReserveHigh",4,false,true,true,false,.02,1.2},
    {"Overhead5",4,false,true,true,false,.02,1,5},
    {"StageTime",4,false,true,true,false,.02,1,1,true}
};
Policy p;
Net net;Classifier cnn;Restoration z;
vector<Record> frames;
struct Input {int id;double pois,burst,d;};
Input in[40][NUM];
using Block=array<Job,NUM>;
Block stream(int i,int burst,double rho){
    Block b;
    for(int j=0;j<NUM;j++){
        auto& a=in[i][j];double t=(burst?a.burst:a.pois)*p.B/rho;
        b[j]={a.id,t,t+a.d*p.B};
    }
    return b;
}
struct Batch{array<Output,NUM> out;};
template<bool live> Batch process(const Config& c,const Block& jobs,const vector<Sample>& data){
    Batch result;
    const double reserve=c.scale*(p.init+(c.cap?p.b[0]:0)+p.cnn)+c.over;
    vector<Job> q;q.reserve(NUM);
    int next=0;
    const double start=now_us();
    double time=0;
    auto clock=[&](){return live?now_us()-start:time;};
    for(int a=0;a<NUM;a++){
        if(q.empty()){
            if constexpr(live){while(clock()<jobs[next].arrival){}}
            else time=max(time,jobs[next].arrival);
        }
        const double begin=clock();
        while(next<NUM && jobs[next].arrival<=begin){
            Job u=jobs[next++];
            if(c.fifo)q.push_back(u);
            else q.insert(upper_bound(q.begin(),q.end(),u,[](Job x,Job y){return x.deadline<y.deadline;}),u);
        }
        int count=int(q.size());
        Job h=q.front();q.erase(q.begin());int i=h.id;
        double end=h.deadline;
        if(c.guard)for(int r=0;r<count-1;r++)end=min(end,q[r].deadline-(r+1)*reserve);
        if(!live)time+=c.over;
        if(h.deadline-begin<reserve){
            result.out[a]={i,-1,-1,count,clock()-h.arrival,clock()-begin,h.deadline-h.arrival,clock()-begin};
            continue;
        }
        double first=0,rv=0,spent=0,u=clock();int j=0,planned=-1;
        if constexpr(live){
            z.init(frames[i].image);if(c.cap)rv=z.probe();
        }else{
            const auto& obs=data[i].o;time+=obs.input;
            if(c.cap){time+=obs.block[0];rv=obs.r[0];}
        }
        first=rv;spent+=clock()-u;
        while(j<c.cap){
            double left=end-clock()-p.cnn*c.scale;
            if(c.adapt){
                if(!c.one||planned<0)planned=p.choose(j,first,rv,left,count,c.price,c.scale);
                if(planned<=j)break;
            }
            if((c.adapt||c.guard) && left<p.b[j+1]*c.scale+.25)break;
            if(!live)time+=.25;
            ++j;u=clock();
            if constexpr(live)rv=z.advance(K[j]-K[j-1]);
            else {time+=data[i].o.block[j];rv=data[i].o.r[j];}
            spent+=clock()-u;
        }
        int pred;u=clock();
        if constexpr(live)pred=cnn.infer(net,z.x);
        else {time+=data[i].o.net[c.separate?j:0];pred=data[i].o.pred[j];}
        double done=clock();spent+=done-u;
        result.out[a]={i,pred,K[j],count,done-h.arrival,done-begin,h.deadline-h.arrival,done-begin-spent};
    }
    return result;
}
void summarize(ofstream& f,const Batch& batch,const vector<Sample>& prof,ofstream* details){
    int served=0,timely=0,ok=0,totalK=0,correct=0;
    double busy=0,ctrl=0;
    vector<double> lat;
    for(const auto& a:batch.out){
        const bool run=a.depth>=0;
        const int good=run && a.pred==prof[a.id].label;
        const int due=run && a.delay<=a.deadline;
        correct+=good;ok+=good*due;served+=run;timely+=due;
        totalK+=max(0,a.depth);busy+=a.service;ctrl+=a.control;
        if(run)lat.push_back(a.delay);
        if(details)*details<<a.id<<','<<a.pred<<','<<a.depth<<','<<a.q<<','<<a.delay<<','<<a.deadline<<','<<a.service<<','<<a.control<<'\n';
    }
    sort(lat.begin(),lat.end());
    double tail=served?lat[ceil(.95*served)-1]:0;
    f<<','<<served<<','<<timely<<','<<correct<<','<<ok<<','<<totalK<<','<<busy<<','<<tail<<','<<ctrl<<'\n';
}
#ifndef EDGE_MEASUREMENT_DRIVER
int main(int argc,char** argv){
    check(argc==4,"./schedule [replay|live|check] [dataset] [output.csv]");
    string mode=argv[1],dataset=argv[2];
    p.load();auto prof=load_csv(dataset);
    int blocks=dataset=="external"?8:40;
    ifstream g(dataset=="external"?"results/external_arrivals.txt":"results/arrivals.txt");
    for(int i=0;i<blocks;i++)for(auto& x:in[i])g>>x.id>>x.pois>>x.burst>>x.d;
    check(bool(g),"stream");
    ofstream f(argv[3]);check(bool(f),"output");
    f<<setprecision(12)<<"dataset,arrivals,rho,policy,block,served,timely,correct,success,steps,busy_us,p95_us,control_us\n";
    if(mode=="live"){
        FILE* source=fopen(("data/"+dataset+".bin").c_str(),"rb");int n;
        readbytes(source,&n,4);check(n==blocks*NUM,"frames");frames.resize(n);
        readbytes(source,frames.data(),sizeof(Record)*n);fclose(source);
        net.load();Observation o;
        for(int i=0;i<32;i++)trace(frames[i].image,frames[i].truth,net,z,cnn,o);
    }
    ofstream det;
    if(mode=="live"||mode=="check"){
        det.open(string(argv[3])+".jobs");det<<setprecision(12)<<"id,pred,depth,ready,latency_us,deadline_us,service_us,control_us\n";
    }
    for(int w=0;w<2;w++)for(double load:{.25,.5,.75,.95,1.15}){
        if(mode=="check" && (w!=1||load!=.75))continue;
        if(mode=="live" && (w!=1 || !(load==.5 || load==.95)))continue;
        for(int i=0;i<(mode=="check"?2:blocks);i++){
            Block jobs=stream(i,w,load);
            vector<int> methods;
            if(mode=="live"){methods={1,2,3,7,11,13};rotate(methods.begin(),methods.begin()+i%6,methods.end());}
            else if(mode=="check")methods={13};
            else for(int j=0;j<int(schemes.size());j++)methods.push_back(j);
            for(int ix:methods){
                const Config& c=schemes[ix];
                auto res=mode=="live"?process<true>(c,jobs,prof):process<false>(c,jobs,prof);
                f<<dataset<<','<<(w?"burst":"poisson")<<','<<load<<','<<c.name<<','<<i;
                summarize(f,res,prof,det.is_open()?&det:nullptr);
            }
        }
    }
}
#endif
