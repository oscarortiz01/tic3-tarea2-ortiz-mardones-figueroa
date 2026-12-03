#ifndef TIC3_RUNTIME_MODELOS_H
#define TIC3_RUNTIME_MODELOS_H
#include <stdint.h>
enum { TIC3_N=400,TIC3_AXES=3,TIC3_CLASSES=5,TIC3_MODELS=6,TIC3_FEATURES=35 };
typedef struct {int d;const int *indices;const double *mean,*scale;} MLPrep;
typedef struct {MLPrep prep;const double *theta,*var,*prior;} NBModel;
typedef struct {MLPrep prep;int trees;const int *roots,*left,*right,*feature;const double *threshold,*value;} RFModel;
typedef struct {MLPrep prep;int nsv;const int *n_support;const double *sv,*dual,*intercept;double gamma;} SVMModel;
typedef struct {const float *minimum,*maximum;} GAFPrep;
typedef struct {const float *c1w,*c1b,*c2w,*c2b,*embw,*embb,*outw,*outb;} CNNModel;
typedef struct {int hidden;const double *mean,*scale;const float *wi,*wh,*bi,*bh,*projw,*projb,*outw,*outb;} SeqModel;
int tic3_predict(int model,const float *raw,double *scores,double *aux);
void tic3_features(const float *raw,double *features);
int tic3_scaled(int model,const float *raw,double *scaled);
void tic3_gaf(int model,const float *raw,float *image);
void tic3_sequence(int model,const float *raw,float *sequence);
#endif
