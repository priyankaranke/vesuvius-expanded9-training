/* Ordered float32 raster kernel. Build with -ffp-contract=off, no fast-math.
 * Geometry construction and directional scaling remain in the legacy Python.
 * Face order and first-finite ownership are exactly preserved.
 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
static int lo(float x) { int v=(int)floorf(x)-1; return v<0?0:v; }
static int hi(float x,int n) { int v=(int)ceilf(x)+1; return v>=n?n-1:v; }
void legacy_uv_raster(const float *vertices,const float *uvs,const int32_t *faces,
                     const int32_t *uvfaces,size_t nf,int height,int width,
                     int double_one,float *points) {
    for (size_t face=0;face<nf;face++) {
        const float *a=uvs+2*uvfaces[3*face],*b=uvs+2*uvfaces[3*face+1],*c=uvs+2*uvfaces[3*face+2];
        float v0x=c[0]-a[0],v0y=c[1]-a[1],v1x=b[0]-a[0],v1y=b[1]-a[1];
        float d00=v0x*v0x+v0y*v0y,d01=v0x*v1x+v0y*v1y,d11=v1x*v1x+v1y*v1y;
        float denominator=d00*d11-d01*d01;
        if (denominator==0.f) continue;
        float inverse=1.f/denominator;
        int x0=lo(fminf(a[0],fminf(b[0],c[0]))),x1=hi(fmaxf(a[0],fmaxf(b[0],c[0])),width);
        int y0=lo(fminf(a[1],fminf(b[1],c[1]))),y1=hi(fmaxf(a[1],fmaxf(b[1],c[1])),height);
        const float *p0=vertices+3*faces[3*face],*p1=vertices+3*faces[3*face+1],*p2=vertices+3*faces[3*face+2];
        for (int row=y0;row<=y1;row++) for (int col=x0;col<=x1;col++) {
            float *point=points+3*((size_t)row*width+col);
            if (point[0]!=-1.f) continue;
            float v2x=(float)col-a[0],v2y=(float)row-a[1];
            float d02=v0x*v2x+v0y*v2y,d12=v1x*v2x+v1y*v2y;
            float bu=(d11*d02-d01*d12)*inverse,bv=(d00*d12-d01*d02)*inverse;
            float b0=double_one?(float)(1.0-(double)bu-(double)bv):(1.f-bu-bv);
            if (b0>=0.f && bv>=0.f && bu>=0.f)
                for (int channel=0;channel<3;channel++) point[channel]=(b0*p0[channel]+bv*p1[channel])+bu*p2[channel];
        }
    }
}
