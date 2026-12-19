#include "kernels.hpp"
int main(int argc,char**argv){
    check(argc>=3,"usage: ./profile DATASET CSV [limit] [clean_logits_file]");
    Net net;net.load(); Restoration z;Classifier c;Observation o;
    char file[512];snprintf(file,sizeof file,"data/%s.bin",argv[1]);
    FILE*f=fopen(file,"rb");int n;readbytes(f,&n,4);
    if(argc>3)n=min(n,atoi(argv[3]));
    FILE*g=fopen(argv[2],"w");check(g,"CSV");
    FILE*lg=argc>4?fopen(argv[4],"wb"):nullptr;
    fprintf(stderr,"weights=%zu restoration=%zu cnn_work=%zu records=%d\n",sizeof net,sizeof z,sizeof c,n);
    fprintf(g,"id,y,level,noise,input_us");
    for(int j=0;j<J;j++)fprintf(g,",r%d,b%d,c%d,m%d,p%d",j,j,j,j,j);
    fprintf(g,"\n");
    for(int i=0;i<n;i++){
        Record a;readbytes(f,&a,sizeof a);
        if(!i)for(int w=0;w<20;w++)trace(a.image,a.truth,net,z,c,o);
        trace(a.image,a.truth,net,z,c,o);
        fprintf(g,"%d,%u,%u,%u,%.6f",i,a.label,a.level,a.noise,o.input);
        for(int j=0;j<J;j++)fprintf(g,",%.12g,%.6f,%.6f,%.12g,%d",o.r[j],o.block[j],o.net[j],o.mse[j],o.pred[j]);
        fprintf(g,"\n");
        if(lg){z.init(a.truth);c.infer(net,z.x);fwrite(c.out,4,10,lg);}
    }
    fclose(f);fclose(g);if(lg)fclose(lg);
}
