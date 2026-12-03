/* Ejecutable PC: mismas ventanas float32 de Python, seis modelos C autónomos. */
#include "runtime_modelos.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif
int main(int argc,char **argv){
    if(argc!=5){fprintf(stderr,"Uso: prueba_pc entradas.bin salida.bin N threads\n");return 2;}
    int n=atoi(argv[3]),threads=atoi(argv[4]);if(n<1||threads<1||threads>4)return 2;
    FILE *in=fopen(argv[1],"rb");if(!in){perror("entrada");return 2;}
    float *x=malloc((size_t)n*1200*sizeof(float));
    int32_t *labels=malloc((size_t)6*n*sizeof(int32_t));double *scores=malloc((size_t)6*n*5*sizeof(double)),*aux=malloc((size_t)6*n*10*sizeof(double));
    if(!x||!labels||!scores||!aux||fread(x,sizeof(float),(size_t)n*1200,in)!=(size_t)n*1200){fprintf(stderr,"Entradas incompletas\n");return 2;}
    if(fgetc(in)!=EOF){fprintf(stderr,"Tamaño entrada inesperado\n");return 2;}fclose(in);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
    for(int row=0;row<6*n;row++)labels[row]=tic3_predict(row/n,x+(size_t)(row%n)*1200,scores+(size_t)row*5,aux+(size_t)row*10);
    FILE *out=fopen(argv[2],"wb");if(!out){perror("salida");return 2;}
    fwrite(labels,sizeof(int32_t),(size_t)6*n,out);fwrite(scores,sizeof(double),(size_t)6*n*5,out);fwrite(aux,sizeof(double),(size_t)6*n*10,out);
    if(fclose(out)){perror("escritura");return 2;}
    free(x);free(labels);free(scores);free(aux);printf("C ejecutado: %d ventanas x seis modelos\n",n);return 0;
}
