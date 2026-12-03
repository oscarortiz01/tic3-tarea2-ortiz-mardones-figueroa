/* C11 puro + libm. Pesos completos y preprocesamiento, sin runtime Python. */
#include "runtime_modelos.h"
#include <math.h>
#include <stddef.h>
#include <string.h>
#include "modelos_datos.h"
#define PI 3.14159265358979323846264338327950288
typedef struct {double re,im;} Complex;

static void fft_real(Complex *out,const double *in,int stride,int n){
    if(n==1){out[0]=(Complex){in[0],0};return;}
    int p=(n%2==0)?2:5,m=n/p;
    for(int j=0;j<p;j++)fft_real(out+j*m,in+j*stride,stride*p,m);
    Complex temp[n];
    for(int k=0;k<n;k++){
        double re=0,im=0;
        for(int j=0;j<p;j++){
            double a=-2*PI*j*k/n,c=cos(a),s=sin(a);Complex z=out[j*m+k%m];
            re+=z.re*c-z.im*s;im+=z.re*s+z.im*c;
        }
        temp[k]=(Complex){re,im};
    }
    memcpy(out,temp,sizeof(temp));
}

void tic3_features(const float *raw,double *f){
    double a[4][400],centered[400],means[4];
    for(int t=0;t<400;t++){
        double q=0;for(int c=0;c<3;c++){a[c][t]=raw[3*t+c];q+=a[c][t]*a[c][t];}a[3][t]=sqrt(q);
    }
    for(int c=0;c<4;c++){
        double sum=0,sq=0,lo=a[c][0],hi=lo;
        for(int t=0;t<400;t++){double v=a[c][t];sum+=v;sq+=v*v;if(v<lo)lo=v;if(v>hi)hi=v;}
        double mean=sum/400,var=0;means[c]=mean;
        for(int t=0;t<400;t++){centered[t]=a[c][t]-mean;var+=centered[t]*centered[t];}
        Complex spectrum[400];fft_real(spectrum,centered,1,400);
        double energy=0,peak=-1;int peak_k=0;
        for(int k=1;k<=200;k++){double power=spectrum[k].re*spectrum[k].re+spectrum[k].im*spectrum[k].im;
            energy+=power;if(power>peak){peak=power;peak_k=k;}}
        double *z=f+8*c;z[0]=mean;z[1]=sqrt(var/400);z[2]=lo;z[3]=hi;z[4]=hi-lo;z[5]=sqrt(sq/400);
        z[6]=energy>1e-20?peak_k*.5:0;z[7]=energy/400;
    }
    const int pairs[3][2]={{0,1},{0,2},{1,2}};
    for(int k=0;k<3;k++){
        int i=pairs[k][0],j=pairs[k][1];double num=0,vi=0,vj=0;
        for(int t=0;t<400;t++){double u=a[i][t]-means[i],v=a[j][t]-means[j];num+=u*v;vi+=u*u;vj+=v*v;}
        double den=sqrt(vi*vj),q=den>0?num/den:0;f[32+k]=fmax(-1,fmin(1,q));
    }
}

int tic3_scaled(int model,const float *raw,double *out){
    const MLPrep *p=model==0?&M_NB.prep:model==1?&M_RF.prep:&M_SVM.prep;
    double f[35];tic3_features(raw,f);
    for(int i=0;i<p->d;i++)out[i]=(f[p->indices[i]]-p->mean[i])/p->scale[i];return p->d;
}

void tic3_gaf(int model,const float *raw,float *out){
    const GAFPrep *p=model==3?&P_GAF3:&P_GAF5;
    for(int c=0;c<3;c++){
        float u[32],s[32];int start=0;
        for(int k=0;k<32;k++){
            int n=k<16?13:12;float sum=0;for(int i=0;i<n;i++)sum+=raw[3*(start+i)+c];start+=n;
            float width=p->maximum[c]-p->minimum[c];
            float v=width<=1e-8f?.5f:(sum/n-p->minimum[c])/width;
            u[k]=fmaxf(0,fminf(1,v));s[k]=sqrtf(fmaxf(0,1-u[k]*u[k]));
        }
        for(int i=0;i<32;i++)for(int j=0;j<32;j++)out[c*1024+i*32+j]=u[i]*u[j]-s[i]*s[j];
    }
}

void tic3_sequence(int model,const float *raw,float *out){
    const SeqModel *p=model==4?&M_SEQ4:&M_SEQ5;
    for(int t=0;t<400;t++)for(int c=0;c<3;c++)out[3*t+c]=(float)(((double)raw[3*t+c]-p->mean[c])/p->scale[c]);
}

static void dense(const float *in,const float *w,const float *b,int ni,int no,float *out,int relu){
    for(int o=0;o<no;o++){double sum=0;for(int i=0;i<ni;i++)sum+=(double)w[o*ni+i]*in[i];
        float v=(float)(sum+b[o]);out[o]=relu?fmaxf(0,v):v;}
}

static void conv(const float *in,const float *w,const float *b,int ci,int co,int n,float *out){
    for(int o=0;o<co;o++)for(int y=0;y<n;y++)for(int x=0;x<n;x++){
        double sum=0;
        for(int c=0;c<ci;c++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++){
            int yy=y+ky-1,xx=x+kx-1;
            if(yy>=0&&yy<n&&xx>=0&&xx<n)sum+=(double)in[(c*n+yy)*n+xx]*w[((o*ci+c)*3+ky)*3+kx];
        }
        out[(o*n+y)*n+x]=fmaxf(0,(float)(sum+b[o]));
    }
}

static void pool(const float *in,int channels,int n,float *out){
    int m=n/2;
    for(int c=0;c<channels;c++)for(int y=0;y<m;y++)for(int x=0;x<m;x++){
        float v=in[(c*n+2*y)*n+2*x];
        for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)v=fmaxf(v,in[(c*n+2*y+dy)*n+2*x+dx]);
        out[(c*m+y)*m+x]=v;
    }
}

static void cnn_embedding(const CNNModel *p,const float *image,float *embedding){
    float a[8*32*32],b[8*16*16],c[16*16*16],d[16*8*8];
    conv(image,p->c1w,p->c1b,3,8,32,a);pool(a,8,32,b);
    conv(b,p->c2w,p->c2b,8,16,16,c);pool(c,16,16,d);
    dense(d,p->embw,p->embb,1024,32,embedding,1);
}

static float sigmoid(float a){return 1.f/(1.f+expf(-a));}
static void sequence_embedding(const SeqModel *p,const float *sequence,float *embedding){
    int n=p->hidden;float h[32]={0},c[32]={0},g[128];
    for(int t=0;t<400;t++){
        for(int row=0;row<4*n;row++){
            double ih=0,hh=0;
            for(int i=0;i<3;i++)ih+=(double)p->wi[row*3+i]*sequence[t*3+i];
            for(int i=0;i<n;i++)hh+=(double)p->wh[row*n+i]*h[i];
            g[row]=(float)(ih+p->bi[row]+hh+p->bh[row]);
        }
        for(int i=0;i<n;i++){
            c[i]=sigmoid(g[n+i])*c[i]+sigmoid(g[i])*tanhf(g[2*n+i]);
            h[i]=sigmoid(g[3*n+i])*tanhf(c[i]);
        }
    }
    dense(h,p->projw,p->projb,n,16,embedding,1);
}

static int argmax(const double *a,int n){int k=0;for(int i=1;i<n;i++)if(a[i]>a[k])k=i;return k;}
static void softmax(const double *a,double *p){
    double top=a[argmax(a,5)],sum=0;for(int i=0;i<5;i++){p[i]=exp(a[i]-top);sum+=p[i];}
    for(int i=0;i<5;i++)p[i]/=sum;
}

int tic3_predict(int model,const float *raw,double *scores,double *aux){
    if(model<0||model>5)return -2;
    for(int i=0;i<1200;i++)if(!isfinite(raw[i])||fabs((double)raw[i])>=7.84)return -1;
    double local[10]={0};if(!aux)aux=local;for(int i=0;i<10;i++)aux[i]=0;
    if(model==0){
        double z[35];int d=tic3_scaled(0,raw,z);
        for(int c=0;c<5;c++){
            double s=0,norm=0;
            for(int j=0;j<d;j++){double v=M_NB.var[c*d+j],q=z[j]-M_NB.theta[c*d+j];norm+=log(2*PI*v);s+=q*q/v;}
            aux[c]=log(M_NB.prior[c])-.5*(norm+s);
        }
        softmax(aux,scores);return argmax(aux,5);
    }
    if(model==1){
        double z[35];tic3_scaled(1,raw,z);for(int c=0;c<5;c++)scores[c]=0;
        for(int t=0;t<M_RF.trees;t++){
            int node=M_RF.roots[t];
            while(M_RF.left[node]>=0){int f=M_RF.feature[node];node=((float)z[f]<=M_RF.threshold[node])?M_RF.left[node]:M_RF.right[node];}
            for(int c=0;c<5;c++)scores[c]+=M_RF.value[node*5+c];
        }
        for(int c=0;c<5;c++)aux[c]=scores[c]/=M_RF.trees;
        return argmax(scores,5);
    }
    if(model==2){
        double z[35];int d=tic3_scaled(2,raw,z);double kernel[M_SVM.nsv];
        for(int v=0;v<M_SVM.nsv;v++){double q=0;for(int j=0;j<d;j++){double diff=z[j]-M_SVM.sv[v*d+j];q+=diff*diff;}kernel[v]=exp(-M_SVM.gamma*q);}
        int start[5]={0},votes[5]={0},ovr[5]={0},pair=0;double conf[5]={0};
        for(int i=1;i<5;i++)start[i]=start[i-1]+M_SVM.n_support[i-1];
        for(int i=0;i<5;i++)for(int j=i+1;j<5;j++){
            double sum=0;
            for(int k=0;k<M_SVM.n_support[i];k++)sum+=M_SVM.dual[(j-1)*M_SVM.nsv+start[i]+k]*kernel[start[i]+k];
            for(int k=0;k<M_SVM.n_support[j];k++)sum+=M_SVM.dual[i*M_SVM.nsv+start[j]+k]*kernel[start[j]+k];
            sum+=M_SVM.intercept[pair];aux[pair++]=sum;
            if(sum>0)votes[i]++;else votes[j]++;
            if(sum>=0)ovr[i]++;else ovr[j]++;
            conf[i]+=sum;conf[j]-=sum;
        }
        int best=0;for(int i=0;i<5;i++){scores[i]=ovr[i]+conf[i]/(3*(fabs(conf[i])+1));if(votes[i]>votes[best])best=i;}
        return best;
    }
    float logits[5];
    if(model==3){float image[3072],embed[32];tic3_gaf(3,raw,image);cnn_embedding(&M_CNN3,image,embed);dense(embed,M_CNN3.outw,M_CNN3.outb,32,5,logits,0);}
    else if(model==4){float sequence[1200],embed[16];tic3_sequence(4,raw,sequence);sequence_embedding(&M_SEQ4,sequence,embed);dense(embed,M_SEQ4.outw,M_SEQ4.outb,16,5,logits,0);}
    else {float image[3072],sequence[1200],both[48],middle[16];tic3_gaf(5,raw,image);tic3_sequence(5,raw,sequence);
        cnn_embedding(&M_CNN5,image,both);sequence_embedding(&M_SEQ5,sequence,both+32);
        dense(both,FUSION_W1,FUSION_B1,48,16,middle,1);dense(middle,FUSION_W2,FUSION_B2,16,5,logits,0);}
    for(int i=0;i<5;i++)aux[i]=logits[i];softmax(aux,scores);return argmax(aux,5);
}
