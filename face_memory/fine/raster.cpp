#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct V{
 double x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator*(double s)const{return {x*s,y*s,z*s};}
 V unit(){return *this*(1/sqrt(1.e-15+x*x+y*y+z*z));}
};
double sq(double x){return x*x;}
double g(double x,double y){return exp(-x*x-y*y);}
double sat(double x){return clamp(x,0.,1.);}
V mix(V a,V b,double t){t=sat(t);return a*(1-t)+b*t;}
V paint(V q,V n, double light){
 double x=abs(q.x), y=q.y, a=x-3.15,b=y-2.63;
 double diff=max(0.,n.x*light+n.y*.48+n.z*sqrt(1-sq(light)-.48*.48));
 double shade=.5+.52*diff+.05*n.z;
 V c={219,171,143};
 c=mix(c,{170,83,76},.29*g((x-4.15)/2.,(y+.3)/1.7));
 c=mix(c,{100,49,38},.47*g(a/1.95,b/1.08));
 c=mix(c,{128,77,54},.35*g((x-1.44)/.43,(y-.15)/2));
 c=mix(c,{242,207,176},.4*g(x/.5,(y-.3)/2.35));
 c=mix(c,{81,35,31},.6*g(x/1.24,(y+1.81)/.30));
 c=mix(c,{42,19,21},.96*g((x-.86)/.385,(y+1.61+.12*(x-.86))/.165));
 c=mix(c,{122,53,45},.31*g(x/.28,(y+2.77)/.7));
 c=mix(c,{121,70,54},.43*g(x/1.83,(y+5.96)/.37));
 double h=y-(4.22+.44*cos((x-3.5)*.99)-.09*(x-3.5));
 double thickness=.24-.052*(x-3.30);
 double eyebrow=sat((2.18-abs(x-3.34))*5)*sat((thickness-abs(h))/.09+.5);
 c=mix(c,{62,42,36},.94*eyebrow);
 double open=1.-sq(a/1.36);
 if(open>-.4){
  double dh=b-.046*a,dy=dh-(dh>0?.395:-.303)*open;
  c=mix(c,{81,45,39},.58*g((dy-.29)/.082,a/1.3)*sat(open*4));
  c=mix(c,{57,33,32},sat(open*7)*sat((.135-abs(dy))/.09+.5)*(dh>0?.95:.64));
  if(open>0 && dh<.395*open && dh>-.303*open){
   c=V{245,238,224}*(.82+.14*open-.15*sat(dh/.42));
   double r=hypot(a,b-.045);
   c=mix(c,{52,39,29},sat((.515-r)*40));
   c=mix(c,{110,76,45},sat((.438-r)*30)*.81);
   c=mix(c,{24,19,20},sat((.264-r)*40));
   c=mix(c,{255,251,245},.95*g((a+(q.x<0?-.144:.144))/.095,(b-.205)/.085));
   shade=.94;
  }
 }
 double f=1.-sq(x/2.50);
 if(f>0){
  double mid=-4.25-.075*x+.005*x*x, dy=y-mid;
  double hi=(.87+.21*g((x-.57)/.32,0)-.14*g(x/.29,0))*f;
  double lo=1.04*f;
  c=mix(c,{164,76,68},sat((min(hi-dy,lo+dy)+.06)*7)*.82);
  c=mix(c,{232,143,128},.43*g(x/1.71,(dy+.62)/.25));
  c=mix(c,{63,28,30},sat((.25*f+.053-abs(dy))/.13+.5)*.97);
 }
 return c*shade;
}
extern "C" void raster(int N,int M,const V* p,const V* q,const V* norm,const int* faces,unsigned char* img,double light){
 vector<double> z(N*N,-1.e8);
 for(int k=0;k<N*N;k++){img[3*k]=52;img[3*k+1]=63;img[3*k+2]=76;}
 for(int t=0;t<M;t++){
  int i=faces[3*t],j=faces[3*t+1],k=faces[3*t+2]; V a=p[i],b=p[j],c=p[k];
  int x0=max(0,(int)floor(min({a.x,b.x,c.x}))),x1=min(N-1,(int)ceil(max({a.x,b.x,c.x})));
  int y0=max(0,(int)floor(min({a.y,b.y,c.y}))),y1=min(N-1,(int)ceil(max({a.y,b.y,c.y})));
  double det=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y);
  if(abs(det)<1.e-12)continue;
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double u=((b.y-c.y)*(x-c.x)+(c.x-b.x)*(y-c.y))/det;
   double v=((c.y-a.y)*(x-c.x)+(a.x-c.x)*(y-c.y))/det,w=1-u-v;
   if(min({u,v,w})< -1.e-8)continue;
   double zz=u*a.z+v*b.z+w*c.z;int l=y*N+x;
   if(zz<z[l])continue;
   z[l]=zz;
   V rgb=paint(q[i]*u+q[j]*v+q[k]*w,(norm[i]*u+norm[j]*v+norm[k]*w).unit(),light);
   img[3*l]=clamp(rgb.x,0.,255.);img[3*l+1]=clamp(rgb.y,0.,255.);img[3*l+2]=clamp(rgb.z,0.,255.);
  }
 }
}
