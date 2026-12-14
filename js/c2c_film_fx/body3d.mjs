/**
 * c2c_film_fx/body3d.mjs - real 3D for the finish scenes (L9.511): a small WebGL2 picture maker and a posed human body.
 *
 * A scene gives fragment shaders; each draw() returns a picture that the scene copies on its 2D stage. One WebGL context
 * while a scene plays, given back when the stage is disposed. No WebGL2: get() returns null and the scene plays without it.
 * Space: metres, y up, a body faces +z, its left side is +x. No files are loaded; every shape is a formula.
 */
export const HEAD = `#version 300 es
precision highp float; precision highp int;
out vec4 O; uniform vec2 R; uniform float U, T; uniform vec3 Cp; uniform mat3 Cm; uniform float F;
#define ZERO (min(int(T),0))
float h1(float n){return fract(sin(n*127.1+3.7)*4375.5453);}
float h2(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
float h3(vec3 p){p=fract(p*.1031);p+=dot(p,p.zyx+31.32);return fract((p.x+p.y)*p.z);}
float n2(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+vec2(1,1)),f.x),f.y);}
float n3(vec3 p){vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);vec2 e=vec2(0,1);
 return mix(mix(mix(h3(i),h3(i+e.yxx),f.x),mix(h3(i+e.xyx),h3(i+e.yyx),f.x),f.y),mix(mix(h3(i+e.xxy),h3(i+e.yxy),f.x),mix(h3(i+e.xyy),h3(i+e.yyy),f.x),f.y),f.z);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=ZERO;i<5;i++){s+=a*n2(p);p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
float smin(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
float smax(float a,float b,float k){return -smin(-a,-b,k);}
float cap(vec3 p,vec3 a,vec3 b,float ra,float rb){vec3 q=p-a,d=b-a;float h=clamp(dot(q,d)/dot(d,d),0.,1.);return length(q-d*h)-mix(ra,rb,h);}
float ell(vec3 p,vec3 r){float a=length(p/r),b=length(p/(r*r));return a*(a-1.)/max(b,1e-4);}
float box(vec3 p,vec3 b,float r){vec3 q=abs(p)-b+r;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-r;}
vec2 uvAt(){return (gl_FragCoord.xy-.5*R)/U;}
vec3 rayAt(vec2 uv){return normalize(Cm*vec3(uv,F));}
vec3 film(vec3 c){c=max(c,0.);return pow(clamp(c*(2.51*c+.03)/(c*(2.43*c+.59)+.14),0.,1.),vec3(.4545));}
`;

/** The body. Needs #define BODIES n. body(p) -> (distance, material); bodyId = which one was nearest.
 *  Materials: 1 jacket, 2 skin, 3 shirt, 4 tie, 5 hair, 6 shoe, 7 gun, 8 waistcoat, 9 trousers, 10 eye. K.x = kind: 0 long hair and beard, 1 short hair, 2 swept back; K.y/z = finger curl left/right; K.w = 1 gun, 2 round shield on the left arm.
 *  #define HERO before it: no suit but a fitted costume. K.x = 3 cowl with an open chin, 4 short hair and goatee, tunic and wide cloak. Materials: 1 costume, 6 boots and gloves, 7 shield, 8 belt, 11 cloak, 12 cowl. */
export const BODY = `
uniform vec3 J[BODIES*16]; uniform mat3 B[BODIES*7]; uniform vec4 K[BODIES]; uniform vec4 Bd[BODIES];
int bodyId; vec3 qc,qh;
float hand(vec3 p,float curl,float s){ // y = along the fingers, z = palm side, thumb on +x*s
 float d=box(p-vec3(0,.05,0),vec3(.039,.046,.015),.013);
 vec3 q=p-vec3(0,.094,0);float id=clamp(floor(q.x/.0195+2.),0.,3.);q.x-=(id-1.5)*.0195;
 float L=.034+.006*sin(id*1.1+.4),a=curl*1.35+id*.07*(1.-curl),b=a+curl*1.6+.12;
 vec3 m=vec3(0,cos(a),sin(a))*L*1.25,e=m+vec3(0,cos(b),sin(b))*L*1.2;
 d=smin(d,min(cap(q,vec3(0),m,.0098,.0088),cap(q,m,e,.0088,.0072)),.008);
 vec3 t0=vec3(s*.03,.022,.004),t1=vec3(s*mix(.062,.04,curl),.062,.018+.02*curl);
 return smin(d,min(cap(p,t0,t1,.0155,.0115),cap(p,t1,t1+vec3(s*mix(.018,-.012,curl),.034,.012),.0115,.0085)),.012);}
void put(inout vec2 r,float d,float m){if(d<r.x)r=vec2(d,m);}
vec2 headOf(vec3 p,float kind){
 vec2 r=vec2(1e3,2.);vec3 a=vec3(abs(p.x),p.yz);
 float d=ell(p-vec3(0,.034,-.016),vec3(.076,.092,.097));
 d=smin(d,ell(p-vec3(0,-.04,.022),vec3(.058,.078,.068)),.05);
 d=smin(d,ell(p-vec3(0,-.096,.055),vec3(.027,.019,.022)),.035);
 d=smin(d,ell(a-vec3(.041,-.018,.058),vec3(.021,.017,.02)),.03);
 d=smin(d,cap(a,vec3(0,.034,.082),vec3(.042,.03,.066),.011,.009),.018);
 d=smax(d,-(length(a-vec3(.0315,.011,.1))-.0185),.016);
 float nose=smin(cap(p,vec3(0,.016,.086),vec3(0,-.027,.108),.0075,.0115),ell(a-vec3(.0115,-.031,.095),vec3(.008,.0075,.011)),.01);
 if(kind>1.5)nose-=.0025;
 d=smin(d,nose,.012);
 d=smin(d,cap(a,vec3(0,-.056,.088),vec3(.021,-.059,.076),.0062,.0035),.007);
 d=smin(d,cap(a,vec3(0,-.068,.086),vec3(.017,-.066,.076),.0066,.0035),.007);
 d=smax(d,-cap(a,vec3(0,-.0622,.098),vec3(.024,-.061,.08),.0022,.001),.004);
 d=smin(d,ell(a-vec3(.077,.0,-.008),vec3(.009,.031,.019)),.008);
 put(r,d,2.);
 {vec3 e=a-vec3(.0305,.011,.0725);float l=length(e);put(r,l-.0142,10.);put(r,max(l-.0162,.0052-abs(e.y+.0012-.1*e.x)),2.);}
 if(kind<2.5)put(r,smin(d+.004,cap(a,vec3(.013,.033,.093),vec3(.047,.039,.074),.0040,.0022),.004),5.2);
 float an=atan(p.x,p.z+.02),h;
 if(kind<.5){ // long dark hair, parted, tucked back; beard
  float st=.0020*sin(an*23.+p.y*16.+2.*sin(p.y*15.))+.0007*sin(an*61.-p.y*20.);
  h=ell(p-vec3(0,.045,-.024),vec3(.088,.095,.104));
  h=smax(h,-ell(p-vec3(0,-.02,.105),vec3(.062,.104,.075)),.02);
  h=smin(h,ell(p-vec3(0,-.055,-.052),vec3(.089,.135,.062)),.04);
  h=smin(h,cap(a,vec3(.022,.126,.045),vec3(.071,.07,.052),.017,.016),.022);
  h=smin(h,cap(a,vec3(.071,.07,.052),vec3(.087,-.04,.03),.017,.016),.016);
  h=smin(h,cap(a,vec3(.087,-.04,.03),vec3(.078,-.135,.02),.016,.007),.014);
  put(r,h+st,5.);
  float be=d-.0045+.0008*sin(an*50.+6.*sin(p.y*50.));
  be=max(be,max(p.y+.033+.55*max(0.,.05-a.x)-.02*smoothstep(.045,.07,a.x),-p.z+.012));
  be=smax(be,-ell(p-vec3(0,-.0625,.095),vec3(.021,.0085,.03)),.004);
  put(r,be,5.5);
 }else if(kind>2.9){}else if(kind<1.5){
  h=ell(p-vec3(0,.041,-.019),vec3(.082,.094,.101))+.0008*sin(an*36.+p.y*20.);
  h=smax(h,-ell(p-vec3(0,-.03,.095),vec3(.07,.108,.072)),.012);h=smax(h,-(p.y+.035),.02);put(r,h,5.);
 }else{ // swept back, wet waves
  float st=.0034*sin(p.x*150.+6.*sin(p.z*22.))+.0018*sin(p.x*310.+p.z*40.);
  h=ell(p-vec3(0,.052,-.03),vec3(.086,.094,.106));
  h=smax(h,-ell(p-vec3(0,-.02,.1),vec3(.074,.1,.07)),.014);
  h=smin(h,ell(p-vec3(0,-.03,-.072),vec3(.078,.105,.048)),.04);
  h=smin(h,cap(a,vec3(.082,.03,.006),vec3(.083,-.018,.012),.009,.006),.012);
  put(r,h+st,5.);}
 return r;}
#ifdef HERO
vec2 heroHead(vec3 p,float kind){
 vec2 r=headOf(p,kind<3.5?3.:1.);vec3 a=vec3(abs(p.x),p.yz);
 if(kind<3.5){float d=min(ell(p-vec3(0,.034,-.016),vec3(.082,.098,.103)),1e3);d=smin(d,ell(p-vec3(0,-.045,.016),vec3(.066,.085,.068)),.05);d=smin(d,cap(a,vec3(.012,.034,.088),vec3(.044,.034,.068),.011,.009),.012);
  d=smin(d,cap(p,vec3(0,.03,.088),vec3(0,-.008,.1),.012,.013),.012);
  float o=ell(p-vec3(0,-.070,.095),vec3(.040,.048,.055));o=min(o,length(vec3((a.xy-vec2(.0315,.0105))*vec2(1.,1.35),0.))-.0165);d=smax(d,-max(o,-p.z+.02),.004);put(r,d,12.);}
 else{float d=r.x;float g=smin(ell(a-vec3(.0,-.084,.066),vec3(.027,.024,.032)),cap(a,vec3(0,-.049,.094),vec3(.026,-.056,.079),.006,.0045),.004);g=smin(g,cap(a,vec3(.026,-.056,.079),vec3(.02,-.09,.07),.0045,.005),.006);put(r,g+.0009*sin(p.x*900.),5.5);}
 return r;}
vec2 man(vec3 p,int k){
 int j=k*16,b=k*7;vec4 kd=K[k];vec2 r=vec2(1e3,1.);vec3 c=(p-J[j+13])*B[b+1],q=(p-J[j+12])*B[b];
 vec3 hp=(p-J[j+15])*B[b+2];float hb=length(hp-vec3(0,-.01,0))-.205;if(hb>.12)put(r,hb,1.);else{r=heroHead(hp*1.09,kd.x);r.x/=1.09;}
 float lg=1e3;
 for(int s=ZERO;s<2;s++){int i=j+6+s*3;vec3 h=J[i],n=J[i+1],a=J[i+2];vec3 fw=B[b][2],m1=mix(h,n,.45)+fw*.020,m2=mix(n,a,.30)-fw*.018;float d=smin(cap(p,h,m1,.098,.086),cap(p,m1,n,.086,.053),.05);d=smin(d,ell((p-n-fw*.014)*B[b+5+s],vec3(.047,.058,.047)),.025);d=smin(d,cap(p,n,m2,.050,.060),.03);d=smin(d,cap(p,m2,a,.060,.040),.04);lg=s==0?d:smin(lg,d,.03);
  vec3 f=(p-a)*B[b+5+s];float sh=smin(ell(f-vec3(0,-.045,.08),vec3(.044,.036,.1)),ell(f-vec3(0,-.03,-.004),vec3(.043,.054,.058)),.04);sh=max(sh,-f.y-.076);sh=smin(sh,cap(p,mix(n,a,.42),a,.066,.052),.03);sh=min(sh,box(f-vec3(0,-.077,.058),vec3(.042,.011,.125),.008));
  float cf=length(p-mix(n,a,.40));sh=min(sh,max(abs(dot(p-mix(n,a,.40),normalize(n-a)))-.016,cf-.074));put(r,sh,6.);}
 float ch=ell(c-vec3(0,.02,-.006),vec3(.19,.235,.122));ch=smin(ch,ell(vec3(abs(c.x)-.083,c.y-.06,c.z-.058),vec3(.092,.074,.056)),.045);
 ch=smin(ch,min(cap(p,J[j],J[j+14]-vec3(0,.02,0),.074,.06),cap(p,J[j+3],J[j+14]-vec3(0,.02,0),.074,.06)),.07);
 ch=smin(ch,ell(p-mix(J[j+12],J[j+13],.42),vec3(.152,.21,.110)),.10);ch+=.004*smoothstep(.0,-.1,c.y)*smoothstep(.02,.07,c.z)*(abs(sin(c.y*34.))-.4)*smoothstep(.1,.04,abs(c.x));
 float pv=ell(q-vec3(0,-.02,-.006),vec3(.166,.15,.130));lg=smin(lg,pv,.06);
 float tr=smin(ch,lg,.05);
 float nk=cap(p,J[j+14]-vec3(0,.03,0),J[j+15]+B[b+2]*vec3(0,-.055,-.018),.066,.056);
 for(int s=ZERO;s<2;s++){int i=j+s*3;vec3 a=J[i],e=J[i+1],h=J[i+2];float d=smin(cap(p,a,e,.072,.054),cap(p,e,mix(e,h,.4),.054,.050),.03);d=smin(d,ell((p-mix(a,e,.45)),vec3(.066)),.04);d=smin(d,ell((p-a)-vec3(0,.012,0),vec3(.082)),.05);tr=smin(tr,d,.04);
  vec3 o=(p-h)*B[b+3+s];float gv=cap(p,mix(e,h,.30),h,.060,.040);gv=min(gv,max(abs(dot(p-mix(e,h,.28),normalize(h-e)))-.014,length(p-mix(e,h,.28))-.066));put(r,gv,6.);
  float ho=length(o);if(ho<.30)put(r,hand(o,s==0?kd.y:kd.z,s==0?1.:-1.)-.002,kd.x>3.5?2.:6.);else put(r,ho-.22,6.);
  if(s==0&&kd.w>1.5){vec3 g=o-vec3(0,-.10,-.085);float ra=length(g.xy),sd=abs(length(g-vec3(0,0,.60))-.60)-.006;sd=max(sd,max(ra-.365,g.z-.2));sd=min(sd,length(vec2(ra-.362,g.z-.118))-.010);put(r,sd*.9,7.);}
 }
 if(kd.x>3.5){ // tunic, sash and the cloak that moves on its own
  float ky=clamp((.10-q.y)/.62,0.,1.),an=atan(q.x,q.z);float tn=(length(vec2(q.x,q.z*1.2))-mix(.150,.265,ky)-.012*ky*sin(an*9.+1.))*.75;tn=smax(tn,abs(q.y+.20)-.30,.015);if(q.z>0.)tn=smax(tn,-(abs(q.x)-.02-.22*max(0.,-q.y-.02)),.015);tr=smin(tr,tn,.05);
  float kk=clamp((.17-c.y)/1.35,0.,1.);float wv=sin(T*.005+c.y*4.)*kk;vec3 w=vec3(c.x-.07*wv,c.y,c.z+.02+.34*kk*kk+.05*kk*sin(T*.0042+c.y*5.));float rx=mix(.215,.62,kk*(1.2-.2*kk)),rz=mix(.135,.30,kk),ca=atan(w.x/rx,w.z/rz);
  float cl=(length(vec2(w.x/rx,w.z/rz))-1.)*min(rx,rz)+kk*.035*sin(ca*13.+1.5*sin(c.y*5.))+.012*kk*sin(ca*29.+2.);cl=abs(cl)-.009;cl=max(cl,w.z-mix(.035,-.01,kk));cl=max(cl,c.y-.21);cl=max(cl,-c.y-1.12+.06*sin(ca*7.));put(r,cl*.55,11.);
  vec3 g=c-vec3(0,.20,-.012);float gr=length(vec2(g.x,g.z*1.15)),gw=.088+.33*max(g.y,0.)+.5*max(-g.y-.02,0.);float co=abs(gr-gw)-.008;co=max(co,abs(g.y-.045)-.105+.5*max(g.z+.02,0.));co=max(co,g.z-.055);put(r,co*.7,11.);}
 float bl=max(tr-.011,abs(q.y-.075)-(kd.x>3.5?.045:.026));
 put(r,tr,1.);put(r,bl,8.);put(r,nk,kd.x>3.5?2.:1.);
 return r;}
#else
vec2 man(vec3 p,int k){
 int j=k*16,b=k*7;vec4 kd=K[k];vec2 r=vec2(1e3,1.);
 vec3 c=(p-J[j+13])*B[b+1],q=(p-J[j+12])*B[b];
 // head
 vec3 hp=(p-J[j+15])*B[b+2];float hb=length(hp-vec3(0,-.01,0))-.205;
 if(hb>.12)put(r,hb,5.);else{r=headOf(hp,kd.x);put(r,cap(p,J[j+14]-vec3(0,.02,0),J[j+15]+B[b+2]*vec3(0,-.055,-.018),.06,.054),2.);}
 // legs: pressed trousers, one fold over the shoe
 float lg=1e3;
 for(int s=ZERO;s<2;s++){int i=j+6+s*3;vec3 h=J[i],n=J[i+1],a=J[i+2];
  float d=smin(cap(p,h,n,.083,.060),cap(p,n,a,.060,.054),.04);
  d+=.0060*sin(dot(p-n,normalize(h-a))*24.+3.*sin(dot(p,vec3(15.,0.,19.))))*smoothstep(.13,.0,length(p-n))+.0035*sin(dot(p-a,normalize(h-a))*38.+2.*sin(dot(p,vec3(23.,0.,17.))))*smoothstep(.15,.02,length(p-a));
  lg=s==0?d:smin(lg,d,.03);
  vec3 f=(p-a)*B[b+5+s];
  float sh=smin(ell(f-vec3(0,-.045,.085),vec3(.042,.034,.1)),ell(f-vec3(0,-.03,-.004),vec3(.039,.052,.056)),.04);
  sh=smin(sh,ell(f-vec3(0,-.058,.16),vec3(.034,.02,.042)),.03);
  sh=max(sh,-f.y-.076);sh=min(sh,box(f-vec3(0,-.079,.065),vec3(.037,.007,.125),.006));
  sh=min(sh,box(f-vec3(0,-.083,-.02),vec3(.036,.014,.034),.005));
  put(r,sh,6.);}
 // trunk
 float wst=ell(p-mix(J[j+12],J[j+13],.45),vec3(.132,.21,.100));
 float ch=ell(c-vec3(0,.015,-.004),vec3(.170,.235,.112));
 ch=smin(ch,ell(vec3(abs(c.x)-.085,c.y-.055,c.z-.055),vec3(.085,.08,.056)),.07);
 ch=smin(ch,min(cap(p,J[j],J[j+14]-vec3(0,.035,0),.060,.056),cap(p,J[j+3],J[j+14]-vec3(0,.035,0),.060,.056)),.05);
 ch=smin(ch,wst,.10);
 float pv=ell(q-vec3(0,-.02,-.006),vec3(.146,.15,.118));
 lg=smin(lg,pv,.06);put(r,lg,9.);
 // jacket: follows the trunk, flares over the hips, cut away in front below the button
 vec3 w=q-vec3(0,-.07,0);float ky=clamp((.16-w.y)/.34,0.,1.),fl=clamp(dot(normalize(J[j+7]-J[j+6]),-B[b][1]),0.,1.);
 float sk=(length(vec2(w.x,w.z*1.32))-mix(.134,.203,ky)-.006*sin(atan(w.x,w.z)*7.+1.)*ky)*.82;sk=smax(sk,max(w.y-.2,-w.y-mix(.02,.165,fl*fl)),.02);
 float jk=smin(ch-.010,sk,.09);
 float open=.012+max(0.,-.02-q.y+.04)*.42;if(q.z>0.)jk=smax(jk,-(max(max(abs(q.x+.008)-open,q.y-.05),-q.z+.03)),.012);
 float v=(c.y+.135)*(kd.x>1.5?.42:.25),ax=abs(c.x);                                   // the V of the jacket front
 float neckY=c.y-.2;
 if(c.z>.0&&c.y>-.16){jk+=.014*smoothstep(.006,-.006,ax-v);jk-=.007*smoothstep(.006,-.004,abs(ax-v-.027)-.026*smoothstep(-.14,.08,c.y));}
 put(r,jk,1.);
 float in1=ch+.0005;put(r,max(in1,-c.z),c.y<.03&&kd.x>1.5?8.:3.);
 float tie=max(abs(c.x)-mix(.011,.027,clamp((.17-c.y)/.3,0.,1.)),abs(c.y-.0)-.17);tie=max(tie,-c.z+.02);tie=smax(tie,ch-.011,.008);
 tie=min(tie,ell(c-vec3(0,.168,.092),vec3(.0155,.018,.014)));if(kd.x!=1.)put(r,tie,4.);
 vec3 nk=(p-J[j+14])*B[b+1];float cr=length(vec2(nk.x,nk.z*1.04-.004));float col=max(abs(cr-.068-.1*max(0.,-nk.y))-.0045,abs(nk.y-.008-.012*sign(-nk.z))-.027);
 put(r,max(col,.018-abs(nk.x)-.3*(nk.y+.0)-(nk.z<0.?1.:0.)),3.);
 // arms
 for(int s=ZERO;s<2;s++){int i=j+s*3;vec3 a=J[i],e=J[i+1],h=J[i+2];
  float d=smin(cap(p,a,e,.060,.047),cap(p,e,h,.047,.038),.025);
  d=min(d,ell((p-a)*B[b+1]-vec3(0,.010,0),vec3(.062,.050,.062)));
  float x=dot(p-e,normalize(h-a));d+=.0050*sin(x*34.+3.*sin(dot(p,vec3(13.,0.,19.))))*smoothstep(.11,.0,length(p-e));
  jk=smin(jk,d,.022);put(r,jk,1.);
  vec3 o=(p-h)*B[b+3+s];
  if(length(o)<.34){
   put(r,max(length(o.xz)-.0365,abs(o.y+.0)-.018),3.);
   put(r,hand(o,s==0?kd.y:kd.z,s==0?1.:-1.),2.);
   if(s==1&&kd.w>.5){vec3 g=o-vec3(0,.1,.052);                          // pistol: barrel along the hand
    float gd=box(g-vec3(.0,.055,.0),vec3(.0125,.098,.0165),.004);gd=min(gd,box(g-vec3(0,.035,-.018),vec3(.0105,.07,.012),.004));
    vec3 gg=g-vec3(0,-.02,-.055);gg.y+=gg.z*-.25;gd=min(gd,box(gg,vec3(.013,.022,.05),.006));
    gd=min(gd,max(abs(length((g-vec3(0,.033,-.04)).yz)-.019)-.003,abs(g.x)-.005));gd=min(gd,box(g-vec3(0,.142,.019),vec3(.002,.004,.004),.001));
    gd=max(gd,-cap(g,vec3(0,.13,.003),vec3(0,.2,.003),.006,.006));put(r,gd,7.);}
  }}
 return r;}
#endif
vec2 body(vec3 p){vec2 r=vec2(1e3,0.);
 for(int k=ZERO;k<BODIES;k++){float b=length(p-Bd[k].xyz)-Bd[k].w;if(b>.25){if(b<r.x)r=vec2(b,0.);}else{vec2 m=man(p,k);if(m.x<r.x){r=m;bodyId=k;}}}
 return r;}
/** Where a ray can meet a body at all: (in, out); in > out = nowhere. */
vec2 bodySpan(vec3 ro,vec3 rd){vec2 s=vec2(1e5,-1.);for(int k=ZERO;k<BODIES;k++){vec3 o=ro-Bd[k].xyz;float b=dot(o,rd),d=b*b-dot(o,o)+Bd[k].w*Bd[k].w;if(d>0.){d=sqrt(d);if(d-b>0.){s.x=min(s.x,max(0.,-b-d));s.y=max(s.y,d-b);}}}return s;}
`;

/**
 * Meet a body: place, material, normal, soft dark folds and the shadow towards a light. All questions go through ONE loop with
 * one body() call: Windows graphics drivers copy a function into every place that calls it, and four copies took 14 s to compile.
 * k = hardness of the shadow (0 = none). gs > 0: when no body is met, the shadow is asked for the ground point gp.
 */
export const LIGHT = `
struct Hit{float t,m;int k;vec3 n;float a,s;};
Hit trace(vec3 ro,vec3 rd,float tp,vec3 L,float k,vec3 gp,float gs){
 Hit h=Hit(1e3,0.,0,vec3(0),1.,1.);vec2 sp=bodySpan(ro,rd);int st=0,c=0;vec3 o=ro,d=rd,hp=ro,s;float q=sp.x+.001,e=min(sp.y,tp),oc=0.,w=1.,x;bool go=false;
 if(sp.x>=sp.y||sp.x>tp){if(gs<.5)return h;go=true;hp=gp;}
 for(int i=ZERO;i<120;i++){
  if(go){go=false;st=3;c=0;o=hp;d=L;sp=bodySpan(o,L);if(sp.x>sp.y)break;q=max(sp.x,.03);e=sp.y;}
  s=.5773*(2.*vec3(((c+3)>>1)&1,(c>>1)&1,c&1)-1.);x=.02+.07*float(c);vec3 p=st==1?hp+s*.0012:st==2?hp+h.n*x:o+d*q;vec2 r=body(p);
  if(st==0){if(r.x<.0007*(1.+q*.3)){h.t=q;h.m=r.y;h.k=bodyId;hp=p;st=1;}else{q+=r.x*.86;if(q>e||i>76){if(gs<.5)break;hp=gp;go=true;}}}
  else if(st==1){h.n+=s*r.x;if(++c==4){h.n=normalize(h.n);st=2;c=0;}}
  else if(st==2){oc+=(x-min(x,r.x))*w;w*=.7;if(++c==3){h.a=clamp(1.-3.4*oc,0.,1.);if(k<=0.)break;hp+=h.n*.01;go=true;}}
  else{h.s=min(h.s,k*r.x/q);q+=clamp(r.x,.02,.2);if(h.s<.01||q>e||++c>25)break;}}
 h.s=clamp(h.s,0.,1.);h.s*=h.s*(3.-2.*h.s);return h;}
vec3 lit(vec3 al,float sp,float gl,vec3 n,vec3 v,vec3 l,vec3 c){float d=max(dot(n,l),0.);vec3 h=normalize(l+v);return c*(al*d+sp*.5*pow(max(dot(n,h),0.),gl)*step(0.,dot(n,l))*(.3+d));}
`;

/* smooth edges: a small FXAA */
const FXAA = `#version 300 es
precision highp float;out vec4 O;uniform sampler2D tx;uniform vec2 P;
float l(vec4 c){return dot(c.rgb,vec3(.3,.59,.11))+c.a*.2;}
void main(){vec2 u=gl_FragCoord.xy*P;vec4 m=texture(tx,u);float c=l(m),a=l(texture(tx,u+vec2(-1,-1)*P)),b=l(texture(tx,u+vec2(1,-1)*P)),d=l(texture(tx,u+vec2(-1,1)*P)),e=l(texture(tx,u+P));
float lo=min(c,min(min(a,b),min(d,e))),hi=max(c,max(max(a,b),max(d,e)));if(hi-lo<.035){O=m;return;}
vec2 g=vec2(-((a+b)-(d+e)),(a+d)-(b+e));float r=max((a+b+d+e)*.03,.008);g=clamp(g/(min(abs(g.x),abs(g.y))+r),-8.,8.)*P;
vec4 A=.5*(texture(tx,u+g*(1./3.-.5))+texture(tx,u+g*(2./3.-.5))),Bb=A*.5+.25*(texture(tx,u-g*.5)+texture(tx,u+g*.5));float q=l(Bb);O=(q<lo||q>hi)?A:Bb;}`;
const VERT = "#version 300 es\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}";

function open(programs) {
    const cv = document.createElement("canvas"); cv.width = cv.height = 2;
    const gl = cv.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, powerPreference: "high-performance" });
    if (!gl) return null;
    const par = gl.getExtension("KHR_parallel_shader_compile"), P = {};
    for (const [name, src] of Object.entries({ ...programs, fxaa: FXAA })) {
        const p = gl.createProgram();
        for (const [type, s] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, src]]) { const h = gl.createShader(type); gl.shaderSource(h, s); gl.compileShader(h); gl.attachShader(p, h); p[type] = h; }
        gl.linkProgram(p); P[name] = { p, u: null };
    }
    const tex = new Map(), vao = gl.createVertexArray(), fb = gl.createFramebuffer(), ft = gl.createTexture();
    let W = 0, H = 0, dead = false;
    gl.bindVertexArray(vao);
    const use = (n) => {
        const o = P[n]; gl.useProgram(o.p);
        if (!o.u) {
            if (!gl.getProgramParameter(o.p, gl.LINK_STATUS)) throw new Error(`film shader ${n}: ${gl.getShaderInfoLog(o.p[gl.FRAGMENT_SHADER]) || gl.getProgramInfoLog(o.p) || "context lost"}`);
            o.u = {}; const c = gl.getProgramParameter(o.p, gl.ACTIVE_UNIFORMS);
            for (let i = 0; i < c; i++) { const a = gl.getActiveUniform(o.p, i), k = a.name.replace("[0]", ""); o.u[k] = { l: gl.getUniformLocation(o.p, a.name), t: a.type }; }
        }
        return o.u;
    };
    const self = {
        cv, lost: () => dead || gl.isContextLost(),
        done: () => !par || Object.values(P).every((o) => gl.getProgramParameter(o.p, par.COMPLETION_STATUS_KHR)),
        /** Give a picture (canvas) to the shaders under a name. Mipmaps make its soft glow. */
        picture(name, src) { if (tex.has(name)) return; const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); tex.set(name, t); },
        /** Draw program `name` at w x h pixels; U = pixels per 500 stage units. */
        draw(name, w, h, vals) {
            if (cv.width < w || cv.height < h) { cv.width = Math.max(cv.width, w); cv.height = Math.max(cv.height, h); }
            if (W !== w || H !== h) { W = w; H = h; gl.bindTexture(gl.TEXTURE_2D, ft); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); }
            const u = use(name); let unit = 1;
            for (const [k, v] of Object.entries({ R: [w, h], ...vals })) {
                const q = u[k]; if (!q) continue;
                if (q.t === gl.FLOAT) typeof v === "number" ? gl.uniform1f(q.l, v) : gl.uniform1fv(q.l, v); else if (q.t === gl.FLOAT_VEC2) gl.uniform2fv(q.l, v); else if (q.t === gl.FLOAT_VEC3) gl.uniform3fv(q.l, v); else if (q.t === gl.FLOAT_VEC4) gl.uniform4fv(q.l, v); else if (q.t === gl.FLOAT_MAT3) gl.uniformMatrix3fv(q.l, false, v);
            }
            for (const [k, t] of tex) if (u[k]) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u[k].l, unit++); }
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, null); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ft, 0);
            gl.viewport(0, 0, w, h); gl.drawArrays(gl.TRIANGLES, 0, 3);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null); const f = use("fxaa"); gl.bindTexture(gl.TEXTURE_2D, ft); gl.uniform1i(f.tx.l, 0); gl.uniform2f(f.P.l, 1 / w, 1 / h); gl.drawArrays(gl.TRIANGLES, 0, 3);
        },
        free() { if (dead) return; dead = true; gl.getExtension("WEBGL_lose_context")?.loseContext(); cv.width = cv.height = 1; },
        set width(_) { self.free(); }, set height(_) { /* Stage.dispose() shrinks every sprite: that ends this one */ },
    };
    return self;
}

/** A scene's 3D. Shaders compile in the background while the scene loads, so the first frame does not wait. */
export async function film3d(programs) {
    let warm = null;
    try { warm = open(programs); } catch (_) { warm = null; }
    if (warm) {
        const t0 = performance.now(); while (!warm.done() && performance.now() - t0 < 20000) await new Promise((r) => setTimeout(r, 15));
        const w = warm; setTimeout(() => { if (warm === w) { warm = null; w.free(); } }, 15000);       // loaded but never played
    }
    const get = (S) => {
        let r = S.sprites.get("film3d");
        if (r === undefined) {
            try { r = warm && !warm.lost() ? warm : open(programs); } catch (_) { r = null; }
            warm = null; S.sprites.set("film3d", r || { width: 0, height: 0, none: true });
        }
        return !r || r.none || r.lost() ? null : r;
    };
    /** Draw on the stage: the rectangle w x h (units) around x, y. res = pixels per stage pixel, unit = stage units for picture size 1. Returns false without WebGL2. */
    const put = (S, c, name, vals, { x = 0, y = 0, w = S.w, h = 1000, res = 1, max = 3.6e6, light = 0, unit = 500 } = {}) => {
        const r = get(S); if (!r) return false;
        const crispRes = Math.max(res, 0.85);
        const crispMax = Math.max(max, 3.6e6);
        let k = S.k * crispRes; k *= Math.min(1, Math.sqrt(crispMax / Math.max(1, w * h * k * k)));
        const W = Math.max(2, Math.round(w * k)), H = Math.max(2, Math.round(h * k));
        r.draw(name, W, H, { U: unit * k, T: S.t, ...vals });
        const prevQ = c.imageSmoothingQuality;
        c.imageSmoothingQuality = "high";
        c.drawImage(r.cv, 0, r.cv.height - H, W, H, x - w / 2, y - h / 2, w, h);
        c.imageSmoothingQuality = prevQ;
        if (light) { S.g.save(); S.g.globalAlpha = light; S.g.globalCompositeOperation = "lighter"; S.g.imageSmoothingQuality = "high"; S.g.drawImage(r.cv, 0, r.cv.height - H, W, H, x - w / 2, y - h / 2, w, h); S.g.restore(); }
        return true;
    };
    /** Compile again for the next play (the player may call it before the first frame). */
    const prepare = async () => {
        if (warm && !warm.lost()) return;
        try { warm = open(programs); } catch (_) { warm = null; return; }
        const w = warm, t0 = performance.now(); while (w && !w.done() && performance.now() - t0 < 20000) await new Promise((r) => setTimeout(r, 15));
        setTimeout(() => { if (warm === w) { warm = null; w?.free(); } }, 15000);
    };
    return { get, put, prepare };
}

/* ---------- small vector kit ---------- */
export const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
/** Columns of Ry(yaw) Rx(pitch) Rz(roll). pitch > 0 bows forward. */
export function turn(yaw, pitch = 0, roll = 0) {
    const a = Math.cos(yaw), b = Math.sin(yaw), c = Math.cos(pitch), d = Math.sin(pitch), e = Math.cos(roll), f = Math.sin(roll);
    return [a * e + b * d * f, c * f, -b * e + a * d * f, -a * f + b * d * e, c * e, b * f + a * d * e, b * c, -d, a * c];
}
export const mul = (m, v) => [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2], m[2] * v[0] + m[5] * v[1] + m[8] * v[2]];
const basis = (y, z) => { y = norm(y); let x = cross(y, z); if (Math.hypot(...x) < 1e-3) x = cross(y, [0.3, 0.1, 1]); x = norm(x); z = cross(x, y); return [...x, ...y, ...z]; };
/** Camera: position, target, lens (1 = wide, 3 = long), roll. */
export function camera(pos, at, lens, roll = 0) {
    const f = norm(sub(at, pos)), r0 = norm(cross(f, [0, 1, 0])), u0 = cross(r0, f), c = Math.cos(roll), s = Math.sin(roll);
    const r = add([r0[0] * c, r0[1] * c, r0[2] * c], u0, s), u = add([u0[0] * c, u0[1] * c, u0[2] * c], r0, -s);
    const toScreen = (p) => { const d = sub(p, pos), z = dot(d, f); return [(dot(d, r) / z) * lens * 500, (-dot(d, u) / z) * lens * 500, z]; };
    return { vals: { Cp: pos, Cm: [...r, ...u, ...f], F: lens }, toScreen };
}

/* ---------- pose: a few numbers in, joints out ---------- */
/** Standing pose. at = place on the floor; hands and feet (ankles) are in the body's own turned space, y from the floor. */
export const STAND = {
    at: [0, 0, 0], yaw: 0, hip: [0, 1.0, 0], hipT: [0, 0, 0], chest: [0, 0.04, 0], head: [0, 0, 0],
    hL: [0.3, 0.86, 0.06], hR: [-0.3, 0.86, 0.06], eL: [0.35, -0.2, -1], eR: [-0.35, -0.2, -1], nL: [-1, 0, 0.2], nR: [1, 0, 0.2], dL: [0, 0, 0], dR: [0, 0, 0],
    fL: [0.11, 0.09, 0], fR: [-0.11, 0.09, 0], kL: [0.12, 0, 1], kR: [-0.12, 0, 1], tL: [0.2, 0], tR: [-0.2, 0], curl: [0.35, 0.35],
};
const _mix = (a, b, k) => (Array.isArray(a) ? a.map((v, i) => v + (b[i] - v) * k) : a + (b - a) * k);
/** Poses at times: [[t, pose], ...]. Smooth through the keys (Catmull-Rom), so a body never stops dead between two poses. */
export function perform(t, ks) {
    let i = 0; while (i < ks.length - 2 && t > ks[i + 1][0]) i++;
    const P = (n) => ({ ...STAND, ...ks[Math.max(0, Math.min(ks.length - 1, n))][1] }), T = (n) => ks[Math.max(0, Math.min(ks.length - 1, n))][0];
    const a = P(i - 1), b = P(i), c = P(i + 1), d = P(i + 2), L = T(i + 1) - T(i), k = Math.max(0, Math.min(1, (t - T(i)) / L));
    const m = (n, o, p, q) => { const t0 = T(i - 1), t1 = T(i), t2 = T(i + 1), t3 = T(i + 2), s1 = t2 === t0 ? 0 : ((p - n) / (t2 - t0)) * L * (i ? 1 : 0), s2 = t3 === t1 ? 0 : ((q - o) / (t3 - t1)) * L * (i < ks.length - 2 ? 1 : 0), k2 = k * k, k3 = k2 * k; return (2 * k3 - 3 * k2 + 1) * o + (k3 - 2 * k2 + k) * s1 + (3 * k2 - 2 * k3) * p + (k3 - k2) * s2; };
    const out = {}; for (const f in STAND) out[f] = Array.isArray(b[f]) ? b[f].map((v, n) => m(a[f][n], v, c[f][n], d[f][n])) : m(a[f], b[f], c[f], d[f]);
    return out;
}
export const blend = (a, b, k) => { const o = {}; for (const f in STAND) o[f] = _mix(a[f] ?? STAND[f], b[f] ?? STAND[f], k); return o; };
const reach = (a, b, l1, l2, pole) => {
    let d = sub(b, a), n = Math.hypot(...d) || 1e-3; const m = (l1 + l2) * 0.995, u = [d[0] / n, d[1] / n, d[2] / n]; if (n > m) n = m; if (n < Math.abs(l1 - l2) + 0.02) n = Math.abs(l1 - l2) + 0.02;
    const x = (l1 * l1 - l2 * l2 + n * n) / (2 * n), h = Math.sqrt(Math.max(0, l1 * l1 - x * x)), s = norm(add(pole, u, -dot(pole, u)));
    return [add(add(a, u, x), s, h), add(a, u, n)];
};
/** Joints and directions of one body for the shader. kind, gun: see BODY. ps.sw = half the width of the shoulders. */
export function pose(ps, kind = 0, gun = 0, wide = 0) {
    const p = { ...STAND, ...ps }, Y = turn(p.yaw), W = (v) => add(p.at, mul(Y, v)), D = (v) => mul(Y, v);
    const Bp = turn(p.yaw + p.hipT[0], p.hipT[1], p.hipT[2]), Bc = turn(p.yaw + p.chest[0], p.chest[1], p.chest[2]), Bh = turn(p.yaw + p.head[0], p.head[1], p.head[2]);
    const hip = W(p.hip), sp = add(hip, mul(Bp, [0, 0.14, 0])), ch = add(sp, mul(Bc, [0, 0.17, 0])), nk = add(ch, mul(Bc, [0, 0.225, -0.012])), hd = add(add(nk, mul(Bc, [0, 0.05, 0.004])), mul(Bh, [0, 0.105, 0.014]));
    const J = new Float32Array(48), B = new Float32Array(63), put = (i, v) => J.set(v, i * 3), bas = (i, m) => B.set(m, i * 9);
    const arm = (i, x, h, e, n, d, b) => { const a = add(ch, mul(Bc, [x, 0.148, -0.01])), [m, w] = reach(a, W(h), 0.285, 0.262, D(e)); put(i, a); put(i + 1, m); put(i + 2, w); bas(b, basis(add(norm(sub(w, m)), D(d)), D(n))); return w; };
    const sw = p.sw || 0.178; arm(0, sw, p.hL, p.eL, p.nL, p.dL, 3); arm(3, -sw, p.hR, p.eR, p.nR, p.dR, 4);
    const leg = (i, x, f, k, t, b) => { const a = add(hip, mul(Bp, [x, -0.05, 0])), [m, w] = reach(a, W(f), 0.44, 0.43, D(k)); put(i, a); put(i + 1, m); put(i + 2, w); bas(b, turn(p.yaw + t[0], t[1])); };
    leg(6, 0.092, p.fL, p.kL, p.tL, 5); leg(9, -0.092, p.fR, p.kR, p.tR, 6);
    put(12, hip); put(13, ch); put(14, nk); put(15, hd); bas(0, Bp); bas(1, Bc); bas(2, Bh);
    let lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < 48; i++) { lo[i % 3] = Math.min(lo[i % 3], J[i]); hi[i % 3] = Math.max(hi[i % 3], J[i]); }
    const mid = lo.map((v, i) => (v + hi[i]) / 2); let r = 0; for (let i = 0; i < 16; i++) r = Math.max(r, Math.hypot(J[i * 3] - mid[0], J[i * 3 + 1] - mid[1], J[i * 3 + 2] - mid[2]) + (i === 15 ? 0.2 : i === 2 || i === 5 ? (gun > 1 ? 0.56 : gun ? 0.32 : 0.21) : i === 8 || i === 11 ? 0.24 : 0.15));
    const jt = (i) => [J[i * 3], J[i * 3 + 1], J[i * 3 + 2]], hR = B.slice(36, 45);
    return { J, B, K: [kind, p.curl[0], p.curl[1], gun], Bd: [...mid, r + wide], joint: jt, muzzle: add(jt(5), mul(hR, [0, 0.26, 0.055])), aim: [hR[3], hR[4], hR[5]] };
}
/** Uniforms of several bodies. */
export function cast(...list) {
    const n = list.length, J = new Float32Array(48 * n), B = new Float32Array(63 * n), K = [], Bd = [];
    list.forEach((b, i) => { J.set(b.J, i * 48); B.set(b.B, i * 63); K.push(...b.K); Bd.push(...b.Bd); });
    return { J, B, K, Bd };
}
