#include <algorithm>
#include <cmath>
extern "C" void draw(const double *v,const int *faces,int n,double *z){
 for(int i=0;i<n;i++,faces+=3){
  auto a=v+3*faces[0],b=v+3*faces[1],c=v+3*faces[2];
  double d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
  if(std::abs(d)<1e-12)continue;
  int x0=std::max(0.,ceil(std::min({a[0],b[0],c[0]}))),x1=std::min(1919.,floor(std::max({a[0],b[0],c[0]})));
  int y0=std::max(0.,ceil(std::min({a[1],b[1],c[1]}))),y1=std::min(1079.,floor(std::max({a[1],b[1],c[1]})));
  for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
   double s=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d;
   double t=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d;
   if(s>=0&&t>=0&&s+t<=1){
    auto &q=z[y*1920+x];
    q=std::max(q,s*a[2]+t*b[2]+(1-s-t)*c[2]);
   }
  }
 }
}
