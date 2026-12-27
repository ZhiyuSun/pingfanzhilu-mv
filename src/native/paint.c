// stroke-based gouache painter. RGBA straight-alpha float in, same out
#include <stdlib.h>
#include <math.h>
#include <string.h>
static unsigned long long s0;
static inline float rnd(){ s0^=s0<<13; s0^=s0>>7; s0^=s0<<17; return (s0>>40)/16777216.0f; }
void paint(const float*src,float*dst,const float*ang,int w,int h,float len,float wid,float space,float jit,float thr,float angj,int seed){
  s0=88172645463325252ULL^((unsigned long long)seed*2654435761ULL);
  int gx=w/space+1,gy=h/space+1,n=gx*gy; int*ord=malloc(n*4); for(int i=0;i<n;i++)ord[i]=i;
  for(int i=n-1;i>0;i--){int j=rnd()*(i+1); if(j>i)j=i; int t=ord[i];ord[i]=ord[j];ord[j]=t;}
  float br[64];
  for(int k=0;k<n;k++){
    float cx=(ord[k]%gx+rnd())*space, cy=(ord[k]/gx+rnd())*space; int ix=cx,iy=cy; if(ix<0||iy<0||ix>=w||iy>=h)continue;
    const float*c=src+4*(iy*w+ix); if(c[3]<0.5f)continue;
    float*d0=dst+4*(iy*w+ix);
    if(thr>0){ float e=fabsf(c[0]-d0[0])+fabsf(c[1]-d0[1])+fabsf(c[2]-d0[2])+(d0[3]<0.5f?9:0); if(e<thr)continue; }
    float a=ang[iy*w+ix]+(rnd()-.5f)*angj, ca=cosf(a),sa=sinf(a);
    float L=len*(.6f+.8f*rnd()),W=wid*(.6f+.8f*rnd());
    float v=(rnd()-.5f)*jit; float col[3]={c[0]+v+(rnd()-.5f)*jit*.5f,c[1]+v+(rnd()-.5f)*jit*.4f,c[2]+v+(rnd()-.5f)*jit*.6f};
    float p=rnd(); for(int i=0;i<64;i++){ p=.55f*p+.45f*rnd(); br[i]=p; }
    int R=(int)(L+W)+2; int x0=ix-R<0?0:ix-R,x1=ix+R>=w?w-1:ix+R,y0=iy-R<0?0:iy-R,y1=iy+R>=h?h-1:iy+R;
    float curve=(rnd()-.5f)*.35f*W/L;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      float dx=x-cx,dy=y-cy,u=(dx*ca+dy*sa)/L; if(u<-1||u>1)continue; float vv=(-dx*sa+dy*ca)/W+curve*u*u*3; if(vv<-1||vv>1)continue;
      float b=br[(int)((vv+1)*31.9f)];
      float ed=(1-fabsf(vv))*W; if(ed>1)ed=1; float en=(1-fabsf(u))*3.f; if(en>1)en=1;
      float dry=(u+1)*.5f; float al=ed*en*(b>dry*.62f?1.f:.25f)*.93f; if(al<=0)continue;
      float*d=dst+4*(y*w+x); float g=(b-.5f)*.10f*(jit>0?1:0);
      float da=d[3]; float oa=al+da*(1-al); for(int q=0;q<3;q++){ float cc=col[q]+g; d[q]=(cc*al+d[q]*da*(1-al))/(oa+1e-6f);} d[3]=oa;
    }
  }
  free(ord);
}
