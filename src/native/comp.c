#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
// dst: float RGB W*H. strips: premultiplied uint8 RGBA. xoff = strip x at screen x 0
void strip(float*restrict dst,int W,int H,const uint8_t*restrict st,int sw,int sh,float xoff,int ydst,float op,int wrap){
  int i0=(int)floorf(xoff); float f=xoff-i0,f2=f*f,f3=f2*f;
  float k0=(-.5f*f3+f2-.5f*f)/255,k1=(1.5f*f3-2.5f*f2+1)/255,k2=(-1.5f*f3+2*f2+.5f*f)/255,k3=(.5f*f3-.5f*f2)/255;
  float*buf=malloc(sizeof(float)*4*(W+4)); 
  for(int y=0;y<sh;y++){ int Y=y+ydst; if(Y<0||Y>=H)continue; const uint8_t*r=st+(size_t)y*sw*4;
    float*d=dst+(size_t)Y*W*3;
    for(int x=0;x<W;x++){
      int a=i0+x-1,b=a+1,c=a+2,e=a+3;
      if(wrap){a%=sw;if(a<0)a+=sw;b=a+1;if(b>=sw)b-=sw;c=b+1;if(c>=sw)c-=sw;e=c+1;if(e>=sw)e-=sw;}
      else{ if(b<0||c>=sw)continue; if(a<0)a=0; if(e>=sw)e=sw-1; }
      const uint8_t*A=r+4*a,*B=r+4*b,*C=r+4*c,*E=r+4*e; if(!(B[3]|C[3]))continue;
      float al=(A[3]*k0+B[3]*k1+C[3]*k2+E[3]*k3)*op; al=al<0?0:al>1?1:al; float ia=1-al;
      for(int q=0;q<3;q++) d[x*3+q]=d[x*3+q]*ia+(A[q]*k0+B[q]*k1+C[q]*k2+E[q]*k3)*op;
    }}
  free(buf);
}
// premultiplied sprite with affine inverse map (screen -> sprite), bilinear
void sprite(float*dst,int W,int H,const uint8_t*s,int sw,int sh,const float*m,float op,const float*tint,int x0,int y0,int x1,int y1){
  if(x0<0)x0=0;if(y0<0)y0=0;if(x1>W)x1=W;if(y1>H)y1=H;
  for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
    float u=m[0]*x+m[1]*y+m[2],v=m[3]*x+m[4]*y+m[5]; int iu=(int)floorf(u),iv=(int)floorf(v); if(iu<0||iv<0||iu>=sw-1||iv>=sh-1)continue;
    float fu=u-iu,fv=v-iv; const uint8_t*p=s+4*((size_t)iv*sw+iu),*q=p+4*sw; float w0=(1-fu)*(1-fv),w1=fu*(1-fv),w2=(1-fu)*fv,w3=fu*fv;
    float al=(p[3]*w0+p[7]*w1+q[3]*w2+q[7]*w3)*op/255; if(al<=0)continue; float*d=dst+3*((size_t)y*W+x);
    for(int c=0;c<3;c++) d[c]=d[c]*(1-al)+(p[c]*w0+p[c+4]*w1+q[c]*w2+q[c+4]*w3)*op/255*tint[c];
  }}
// straight-alpha float patch
void patch(float*dst,int W,int H,const float*p,int pw,int ph,int X,int Y,float op){
  for(int y=0;y<ph;y++){int yy=y+Y;if(yy<0||yy>=H)continue;for(int x=0;x<pw;x++){int xx=x+X;if(xx<0||xx>=W)continue;const float*s=p+4*(y*pw+x);float a=s[3]*op;if(a<=0)continue;if(a>1)a=1;float*d=dst+3*((size_t)yy*W+xx);
    for(int c=0;c<3;c++)d[c]=d[c]*(1-a)+s[c]*a;}}}
// interior: premult uint8 RGBA (alpha = 1-hole), lit by column profile * row weight and tint; also darkens window edge
void interior(float*dst,int W,int H,const uint8_t*in,const float*edge,const float*spill,const float*prof,const float*rowk,const float*tint){
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){size_t i=(size_t)y*W+x;float a=in[4*i+3]/255.f;float*d=dst+3*i;float e=edge[i]*(1-a);float l=spill[i]*(1-prof[x]*rowk[y])/255.f;
    for(int c=0;c<3;c++)d[c]=d[c]*e+in[4*i+c]*l*tint[c];}}
void finish(const float*src,const float*bloom,const float*vig,const int8_t*grain,int gx,int gy,int gs,float ga,float fade,uint8_t*out,int W,int H){
  for(int y=0;y<H;y++){const int8_t*g=grain+(size_t)((y+gy)%gs)*gs;for(int x=0;x<W;x++){size_t i=(size_t)y*W+x;float gr=g[(x+gx)%gs]*ga;
    for(int c=0;c<3;c++){float v=((src[3*i+c]+bloom[3*i+c])*vig[i]+gr)*fade*255+.5f;out[3*i+c]=v<0?0:v>255?255:(uint8_t)v;}}}}
