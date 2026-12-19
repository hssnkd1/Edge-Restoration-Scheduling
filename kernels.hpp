#pragma once
// Inference and projected Landweber kernels. No BLAS, external model runtime or heap needed.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cstring>
#include <array>
using namespace std;
using Clock=std::chrono::steady_clock;
inline double now_us(){return chrono::duration<double,micro>(Clock::now().time_since_epoch()).count();}
constexpr int N=3072, J=5;
constexpr int K[J]={0,2,6,14,30};
using Pixel=unsigned char;
void check(bool cond,const char* what){
    if(!cond){fprintf(stderr,"invalid or missing %s\n",what);exit(2);}
}
inline void readbytes(FILE* f,void* dst,size_t n){check(f && fread(dst,1,n,f)==n,"binary input");}
struct Record{
    Pixel label,level,noise,image[N],truth[N];
};
static_assert(sizeof(Record)==2*N+3);
template<int I,int O> struct Layer{float weights[9*I*O],bias[O];};
struct Net{
    Layer<3,16> a;
    Layer<16,32> b;
    Layer<32,64> c;
    float w[10][1024],bias[10];
    void load(){
        FILE* f=fopen("models/cnn.bin","rb");
        readbytes(f,this,sizeof(Net));check(fgetc(f)==EOF,"weights length");fclose(f);
    }
};
// Fused zero-padded convolution, rectification and max pooling on NHWC features.
template<int H,int I,int O>
void convpool(const Layer<I,O>& l,const float* __restrict src,float* __restrict dst){
    fill_n(dst,(H/2)*(H/2)*O,0.f);
    for(int y=0;y<H;y++)for(int x=0;x<H;x++){
        alignas(64) float s[O];
        copy_n(l.bias,O,s);
        for(int dy=-1;dy<=1;dy++)if(y+dy>=0 && y+dy<H)
            for(int dx=-1;dx<=1;dx++)if(x+dx>=0 && x+dx<H){
                const float* in=src+((y+dy)*H+x+dx)*I;
                const float* w=l.weights+((dy+1)*3+dx+1)*I*O;
                for(int i=0;i<I;i++,w+=O)
                    for(int j=0;j<O;j++)s[j]+=in[i]*w[j];
            }
        float* o=dst+((y/2)*(H/2)+x/2)*O;
        for(int j=0;j<O;j++)o[j]=max(o[j],s[j]);
    }
}
struct Classifier{
    float work[4096],tmp[3072],out[10];
    int infer(const Net& m,const float* x){
        for(int p=0;p<N;p++)tmp[p]=2.f*x[p]-1.f;
        convpool<32>(m.a,tmp,work);
        convpool<16>(m.b,work,tmp);
        convpool<8>(m.c,tmp,work);
        for(int i=0;i<10;i++){
            float t=m.bias[i];
            for(int j=0;j<1024;j++) t+=m.w[i][j]*work[j];
            out[i]=t;
        }
        return max_element(out,out+10)-out;
    }
};
struct Restoration{
    float y[N],x[N],res[N],tmp[N],grad[N];
    static int reflect(int v){return v<0?-1-v:(v>31?63-v:v);}
    // Truncated Gaussian, radius three, sigma one, unit mass.
    void blur(const float* __restrict in,float* __restrict out){
        constexpr float h[7]={.00443304818f,.0540055826f,.242036229f,.399050280f,.242036229f,.0540055826f,.00443304818f};
        for(int r=0;r<32;r++){
            const float* v=in+r*96;
            float pad[114];
            copy_n(v,96,pad+9);
            for(int c=0;c<9;c++){
                pad[c]=v[3*(2-c/3)+c%3];
                pad[105+c]=v[3*(31-c/3)+c%3];
            }
            for(int p=0;p<96;p++){
                float s=0;
                for(int k=0;k<7;k++)s+=pad[p+3*k]*h[k];
                tmp[96*r+p]=s;
            }
        }
        for(int r=0;r<32;r++){
            const float* row[7];
            for(int k=0;k<7;k++)row[k]=tmp+reflect(r+k-3)*96;
            for(int p=0;p<96;p++){
                float s=0;
                for(int k=0;k<7;k++)s+=row[k][p]*h[k];
                out[r*96+p]=s;
            }
        }
    }
    void init(const Pixel* obs){for(int p=0;p<N;p++)x[p]=y[p]=obs[p]/255.f;}
    void residual(){
        blur(x,res);
        for(int p=0;p<N;p++)res[p]=y[p]-res[p];
    }
    double rms() const{
        double z=0;for(float r:res)z+=double(r)*r;
        return sqrt(z/N);
    }
    double probe(){residual();return rms();}
    double advance(int n){
        for(int l=0;l<n;l++){
            blur(res,grad);
            for(int p=0;p<N;p++)x[p]=clamp(x[p]+1.6f*grad[p],0.f,1.f);
            residual();
        }
        return rms();
    }
    double mse(const Pixel* truth) const{
        double z=0;
        for(int p=0;p<N;p++){double e=x[p]-truth[p]/255.;z+=e*e;}
        return z/N;
    }
};
struct Observation{
    double input,block[J],net[J],r[J],mse[J];
    int pred[J];
};
inline void trace(const Pixel* obs,const Pixel* truth,const Net& net,Restoration& z, Classifier& c,Observation& o){
    double t=now_us(); z.init(obs);o.input=now_us()-t;
    for(int j=0;j<J;j++){
        t=now_us();o.r[j]=j==0?z.probe():z.advance(K[j]-K[j-1]);o.block[j]=now_us()-t;
        t=now_us();o.pred[j]=c.infer(net,z.x);o.net[j]=now_us()-t;
        o.mse[j]=z.mse(truth);
    }
}
