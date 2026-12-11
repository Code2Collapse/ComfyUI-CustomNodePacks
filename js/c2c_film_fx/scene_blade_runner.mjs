/** Blade Runner 2049: orange haze over a dead city, a flying car, and a giant woman of light who bends down to one small man. */
import { HEAD, LIGHT, camera, cast, film3d, norm, perform, pose } from "./body3d.mjs";
import { clamp, ease, hash, keys, seg } from "./lib.mjs";
import { band, plain } from "./named_kit.mjs";
import { LADY, figure } from "./wild_kit.mjs";

const HIT = 1950, BIG = 20, HOLO = [14.4, -19.2, -16.5];       // the hologram: size and place
const CITY = `${HEAD}
uniform vec3 Car;uniform mat3 Cb;uniform vec4 Hg;uniform vec3 Hp; // the car; Hg: light of the hologram; Hp: where she stands
int ci;
float carD(vec3 p){vec3 q=(p-Car)*Cb;vec3 a=vec3(abs(q.x),q.yz);float d=1e3;ci=0;
 float w=mix(.98,.62,smoothstep(.2,2.6,q.z));float b=box(q-vec3(0,.0,.1),vec3(w,.26+.10*smoothstep(1.6,-1.2,q.z),2.35),.16);b=max(b,dot(q-vec3(0,.22,1.2),normalize(vec3(0,1.,.30))));d=b;
 float cb=ell(q-vec3(0,.26,-.10),vec3(.72,.48,1.25));cb=max(cb,-q.y+.1);if(cb<d){d=cb;ci=1;}
 float pod=box(a-vec3(1.12,-.08,-1.25),vec3(.26,.30,.80),.12);pod=min(pod,box(a-vec3(1.10,-.10,1.35),vec3(.20,.22,.50),.1));d=min(d,pod);d=min(d,box(a-vec3(.66,.52,-1.9),vec3(.05,.26,.36),.03));if(d==pod)ci=0;
 d=min(d,max(a.x-.035-.02,max(abs(q.y+.0)-.01,abs(q.z)-2.)));return d;}
vec3 haze(vec3 rd){float h=rd.y;vec3 c=mix(vec3(1.02,.29,.030),vec3(.36,.065,.010),smoothstep(-.05,.62,h));c=mix(c,vec3(1.15,.40,.06),exp(-h*h*38.)*.75);float s=max(dot(rd,normalize(vec3(-.42,.20,-1.))),0.);c+=vec3(1.1,.58,.18)*(.42*pow(s,14.)+.8*smoothstep(.9945,.9985,s)+.10*smoothstep(.97,.9962,s)*step(s,.9972)*0.);c*=.86+.26*fbm(rd.xy*vec2(2.4,6.)+vec2(T*.00004,0.));return c*.62;}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),hz=haze(rd),c=hz;vec3 hl=vec3(1.,.10,.55)*Hg.w;
 // towers in the haze
 float S=13.;vec3 o=ro+vec3(6.,0.,0.);vec2 ce=floor(o.xz/S),sg=sign(rd.xz),dt=S/max(abs(rd.xz),1e-4),nx=((ce+.5+sg*.5)*S-o.xz)/(rd.xz+sg*1e-5);float T1=1e3;
 for(int i=ZERO;i<20;i++){float h=h2(ce+11.);float H=10.+46.*h*h+26.*step(.82,h);if(ce.y>-3.||(abs(ce.x+.5)<1.&&ce.y>-9.))H=-60.;
  vec3 b=vec3(S*(.30+.14*h1(h*91.)),H*.5+10.,S*(.30+.14*h1(h*37.))),q=o-vec3((ce.x+.5)*S,H*.5-10.,(ce.y+.5)*S);vec3 m=1./rd,n=m*q,k=abs(m)*b,a1=-n-k,a2=-n+k;float a=max(max(a1.x,a1.y),a1.z),z=min(min(a2.x,a2.y),a2.z);
  vec3 N=-sign(rd)*step(a1.yzx,a1.xyz)*step(a1.zxy,a1.xyz);
  // a narrower top on some towers
  if(H>0.){vec3 b2=b*vec3(.62,1.,.62);b2.y=b.y+7.*h;k=abs(m)*b2;vec3 c1=-n-k,c2=-n+k;float a3=max(max(c1.x,c1.y),c1.z),z3=min(min(c2.x,c2.y),c2.z);if(a3<z3&&a3>0.&&(a>z||a3<a)){a=a3;z=z3;N=-sign(rd)*step(c1.yzx,c1.xyz)*step(c1.zxy,c1.xyz);}}
  if(H>0.&&a<z&&a>0.){T1=a;vec3 p=o+rd*a;vec2 w=vec2(abs(N.x)>.5?p.z:p.x,p.y);float lod=smoothstep(120.,40.,a);vec3 al=vec3(.050,.026,.014)*(.75+.5*n2(w*.35));vec2 g=fract(w*vec2(.55,.42));float pan=smoothstep(.06,.10,min(g.x,g.y))*lod;al*=.65+.35*pan;al*=.55+.45*step(.2,fract(w.y*.07+h));
   float sl=step(.5,h2(floor(w*vec2(.55,.42))+ce*3.))*step(.62,h2(vec2(floor(w.y*.42),h*9.)));c=al*(.5+1.5*max(dot(N,normalize(vec3(-.6,.4,.5))),0.));c+=mix(vec3(1.,.60,.22),vec3(.35,.85,.95),step(.85,h1(h*7.+floor(w.y*.42))))*sl*pan*step(.3,g.y)*step(g.y,.62)*1.1;
   if(h>.80&&abs(N.z)>.5&&p.y>5.&&p.y<19.){vec2 s=vec2(p.x-((ce.x+.5)*S),p.y-12.);float r=h1(h*53.);vec3 nc=r<.5?vec3(.1,.9,1.):vec3(1.,.14,.40);float bx=abs(max(abs(s.x)/2.1,abs(s.y)/6.)-1.);c+=nc*.8*smoothstep(.06,.0,bx);vec2 gg=vec2(s.x*.9,s.y*.8);float gl=step(.45,h2(floor(gg*2.5)))*step(abs(s.x),1.5)*step(abs(s.y),5.4);c+=nc*.7*gl*step(.25,fract(gg.y*2.5));}
   vec3 L=Hp-p+vec3(6.,8.,0.);c+=hl*al*40.*max(dot(N,normalize(L)),0.)*30./(120.+dot(L,L));break;}
  if(nx.x<nx.y){T1=nx.x;nx.x+=dt.x;ce.x+=sg.x;}else{T1=nx.y;nx.y+=dt.y;ce.y+=sg.y;}if(T1>260.)break;T1=1e3;}
 float fg=1.-exp(-max(T1-8.,0.)*.0195);c=mix(c,hz+hl*.05,clamp(fg,0.,1.));
 // the bridge we stand on: wet concrete
 if(rd.y<0.){float t=-ro.y/rd.y;vec3 p=ro+rd*t;if(p.z>-9.5&&t<T1){float wet=smoothstep(.36,.62,fbm(p.xz*.55+2.));vec2 j=abs(fract(p.xz*vec2(.4,.4))-.5);float jt=smoothstep(.484,.496,max(j.x,j.y));vec3 al=vec3(.040,.028,.022)*(.6+.7*fbm(p.xz*4.))*(1.-.6*jt);
   c=al*vec3(1.5,.75,.35);vec3 n=normalize(vec3((n2(p.xz*9.)-.5)*.05,1.,(n2(p.xz*9.+31.)-.5)*.05));vec3 r=reflect(rd,n);float F0=.05+.95*pow(1.+rd.y,5.);c+=haze(r)*mix(.10,.85,wet)*(.18+F0)*(1.-.7*jt);
   vec3 L=Hp+vec3(-1.5,5.,0.)-p;float d2=dot(L,L);c+=hl*(al*9.+wet*.9*pow(max(dot(r,normalize(L)),0.),5.))*55./(50.+d2)*(1.-.6*jt);c=mix(c,hz,1.-exp(-t*.016));T1=t;}}
 if(abs(ro.z+9.5)>.0){float t=(-9.4-ro.z)/rd.z;vec3 p=ro+rd*t;if(t>0.&&p.y>0.&&t<T1){float rl=smoothstep(.035,.02,abs(p.y-1.05))+smoothstep(.02,.01,abs(p.y-.62))+step(p.y,1.05)*smoothstep(.045,.03,abs(fract(p.x*.45)-.5)/.45);if(p.y<1.1&&rl>0.){c=mix(c,vec3(.030,.014,.008)+hl*.06,clamp(rl,0.,1.));}}}
 // the car
 vec3 w=ro-Car;float b=dot(w,rd),D=b*b-dot(w,w)+8.;if(D>0.&&-b+sqrt(D)>0.){float t=max(-b-sqrt(D),.05),e=-b+sqrt(D);for(int i=ZERO;i<46;i++){float d=carD(ro+rd*t);if(d<.004){vec3 p=ro+rd*t;int id=ci;vec3 n=vec3(0);for(int k=ZERO;k<4;k++){vec3 s=.5773*(2.*vec3((((k+3)>>1)&1),((k>>1)&1),(k&1))-1.);n+=s*carD(p+s*.006);}n=normalize(n);vec3 q=(p-Car)*Cb,r=reflect(rd,n);
    vec3 cc=vec3(.030,.027,.026)*(.5+1.2*max(n.y,0.))+haze(r)*(id==1?.55:.16+.5*pow(1.-max(dot(n,-rd),0.),4.));cc*=1.-.5*smoothstep(.02,.0,abs(fract(q.z*1.1)-.5))*step(.5,float(1-id));
    if(q.z<-2.0&&abs(q.y-.12)<.10&&abs(q.x)<.85)cc=vec3(3.,.16,.04)*1.4;if(q.z>2.1&&abs(q.y+.04)<.10)cc=vec3(2.6,2.3,1.8);if(q.y<-.22&&abs(q.x)>.9)cc+=vec3(.25,.65,1.)*1.6;cc+=hl*.12*max(n.x,0.);
    c=mix(cc,hz,1.-exp(-t*.012));break;}t+=d*.85;if(t>e)break;}}
 O=vec4(film(c*1.18),1.);}`;
const FIG = `${HEAD}
#define BODIES 1
${figure(`${LADY}
vec2 headFor(vec3 p,float kind){
 vec2 r;vec3 a=vec3(abs(p.x),p.yz);float an=atan(p.x,p.z+.02);
 if(kind<29.5){r=headOf(p,3.);float hr=ell(p-vec3(0,.040,-.020),vec3(.083,.096,.103));hr=smax(hr,-ell(p-vec3(0,-.040,.100),vec3(.070,.118,.080)),.010);hr=smax(hr,-(p.y+.045),.014);put(r,hr,5.);return r;}
 r=lady(p,0.);float st=.0016*sin(an*34.+4.*sin(p.y*12.))+.0007*sin(an*97.+p.y*9.);float h=ell(p-vec3(0,.046,-.020),vec3(.088,.097,.106));h=smin(h,ell(p-vec3(0,-.045,-.034),vec3(.095,.090,.078)),.05); // a blue bob with a fringe
 h=smax(h,-ell(p-vec3(0,-.046,.112),vec3(.062,.110,.085)),.010);vec3 q=a-vec3(.082,-.045,.030);h=smin(h,ell(q,vec3(.018,.085,.046)),.022);h=smax(h,-(p.y+.112+.016*sin(an*13.)+.010*sin(an*31.+1.)),.008);
put(r,h+st,5.);return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){
 if(K[0].x<29.5){float ky=clamp((.14-q.y)/.86,0.,1.),an=atan(q.x,q.z);float s=(length(vec2(q.x,q.z*1.18-.02*ky*sin(T*.004)))-mix(.160,.285,ky)-.012*ky*sin(an*8.+1.)-.010*ky*sin(T*.006+an*3.))*.75;s=smax(s,max(q.y-.12,-q.y-.74),.02);if(q.z>0.)s=smax(s,-(abs(q.x)-.015-.12*max(0.,-q.y)),.012);
  float jk=smin(tr-.022,s,.10);put(r,max(jk,-q.y-.75),8.);vec3 n=c-vec3(0,.225,-.018);float g=length(vec2(n.x,n.z*1.05)),w=abs(g-.094-.22*n.y)-.013;w=max(w,abs(n.y)-.075+.5*max(n.z,0.));put(r,w*.8,9.);}
 else{float an=atan(q.x,q.z),ky=clamp((.10-q.y)/.34,0.,1.);float s=(length(vec2(q.x,q.z*1.12))-mix(.135,.250,ky)-.008*ky*sin(an*14.))*.75;s=abs(s)-.004;s=smax(s,max(q.y-.08,-q.y-.26),.01);put(r,s,8.);
  vec3 o=(p-J[5])*B[4]-vec3(0,.094,0);put(r,smin(cap(o,vec3(-.029,0,0),vec3(-.030,.052,.004),.0092,.0086),cap(o,vec3(-.030,.052,.004),vec3(-.030,.094,.002),.0086,.0066),.006),2.);}}
`)}${LIGHT}
uniform float Md,On,Gg;uniform vec3 Lk; // Md 1 = the hologram; On: how much of her is there; Gg: glitch
void main(){vec2 uv=uvAt();
 if(Md>.5){float bd=floor(uv.y*26.+floor(T/60.)*3.);uv.x+=Gg*(h1(bd)-.5)*.16*step(.62,h1(bd+9.));}
 vec3 ro=Cp,rd=rayAt(uv);Hit H=trace(ro,rd,90.,vec3(0),0.,vec3(0),0.);
 if(H.t>80.){if(Md>.5){vec2 sp=bodySpan(ro,rd);float g=0.;if(sp.x<sp.y){float t=sp.x,m=1.;for(int i=ZERO;i<14;i++){float d=body(ro+rd*t).x;m=min(m,d);t+=max(d,.05);if(t>sp.y)break;}g=exp(-m*26.);}float y=(ro+rd*length(ro-J[12])).y;g*=smoothstep(On-.1,On-.35,y)*smoothstep(.75,1.1,y)*.20;O=vec4(vec3(1.,.16,.62)*g,0.);}else O=vec4(0);return;}
 vec3 p=ro+rd*H.t,n=H.n,v=-rd,hp=(p-J[15])*B[2];float m=H.m,f=pow(1.-max(dot(n,v),0.),2.2);
 if(Md<.5){ // the man: a dark coat against the light
  vec3 al=m<1.5?vec3(.02):m<2.5?vec3(.42,.27,.2):m<5.9?vec3(.030,.020,.014):m<6.5?vec3(.015):m<8.5?vec3(.060,.048,.036):vec3(.16,.125,.085);if(m>8.5)al*=.7+.6*n3(p*60.);
  vec3 c=al*vec3(1.,.42,.12)*(.50+.5*n.y)*H.a;c+=vec3(1.,.40,.09)*f*.55*(.4+.6*max(dot(n,normalize(vec3(-.6,.35,-.6))),0.))*H.a;vec3 L=normalize(Lk-p);c+=vec3(1.,.14,.60)*On*(al*3.2*max(dot(n,L)+.2,0.)+.75*f*max(dot(n,L)+.35,0.)+.10*pow(max(dot(n,normalize(L+v)),0.),18.));O=vec4(film(c*1.2),1.);return;}
 float y=p.y;float ed=On-.12*h2(floor(vec2(hp.x*30.,T/50.)));float a=smoothstep(ed,ed-.10,y);
 vec3 pk=vec3(1.,.16,.56),bl=vec3(.14,.40,1.),c;vec3 L1=normalize(vec3(-.5,.5,.7));float d=clamp(dot(n,L1)*.62+.38,0.,1.);d*=d;float nv=max(dot(n,v),0.),op=.46;
 vec3 cq=(p-J[13])*B[1],qq=(p-J[12])*B[0];bool face=length(hp-vec3(0,-.01,0))<.155&&m>1.5;vec3 sk=mix(vec3(.50,.07,.42),vec3(1.12,.50,.74),d);
 if(m<1.5||m==6.){bool bare=cq.y>.115||min(min(cap(p,J[0],J[1],.06,.05),cap(p,J[1],J[2],.05,.04)),min(cap(p,J[3],J[4],.06,.05),cap(p,J[4],J[5],.05,.04)))<.006;c=bare?sk:mix(vec3(.13,.03,.50),vec3(.66,.14,.95),d);if(!bare){float sq=step(.90,fract(cq.y*60.))*.5+step(.86,h2(floor(vec2(atan(cq.x,cq.z)*26.,cq.y*60.))));c+=vec3(.9,.5,1.)*.22*sq;}op=bare?.50:.56;}
 else if(m<2.5){c=sk;if(face){c=ladyPaint(hp,vec3(1.),vec3(.16,.05,.40),vec3(.95,.05,.30),.45)*mix(vec3(.62,.14,.52),vec3(1.28,.70,.88),d);op=.86;}}
 else if(m<5.9){float s1=n3(vec3(hp.x*150.,hp.y*6.,hp.z*150.));c=mix(vec3(.02,.07,.50),vec3(.20,.62,1.35),d*(.2+1.3*s1));c*=.55+.6*smoothstep(.25,.6,s1);op=.80;}
 else if(m<8.5){c=mix(vec3(.12,.08,.75),vec3(.50,.34,1.25),d);op=.42;}
 else{c=eyePaint(hp,vec3(.25,.9,1.),0.)*vec3(1.1,.9,1.25);op=.95;}
 c*=mix(.5,1.,H.a);float fe=pow(1.-nv,2.6);c+=mix(pk,bl,.5+.5*sin(y*3.+1.))*fe*1.7;op=min(1.,op+fe*.5); // a shell of light: thin in the middle, bright at the edge
 float sc=.5+.5*sin(y*560.);c*=1.-(face?.06:.20)*sc;op*=1.-(face?.03:.16)*sc;c*=.93+.07*sin(y*9.-T*.006);c+=vec3(1.,.6,.9)*1.5*smoothstep(.05,.0,abs(y-ed+.03))*(1.-step(2.1,On));
 a*=op*smoothstep(.82,1.08,y);c=c/(1.+c*.22);
O=vec4(clamp(c,0.,1.)*a,a);}`;
const G = await film3d({ city: CITY, fig: FIG });

const K_POSES = [
    [0, { at: [-1.1, 0, 0.6], yaw: Math.PI - 0.25, hip: [0, 0.97, 0], chest: [0, 0.06, 0], head: [0.05, 0.02, 0], hL: [0.24, 0.84, 0.16], hR: [-0.24, 0.86, -0.12], fL: [0.12, 0.12, -0.22], fR: [-0.12, 0.09, 0.24], tL: [0.1, 0.5], tR: [-0.1, 0] }],
    [420, { at: [-1.05, 0, 0.25], yaw: Math.PI - 0.25, hip: [0, 0.96, 0], chest: [0, 0.06, 0], head: [0.0, -0.1, 0], hL: [0.24, 0.86, -0.1], hR: [-0.24, 0.84, 0.16], fL: [0.12, 0.09, 0.22], fR: [-0.12, 0.12, -0.24], tL: [0.1, 0], tR: [-0.1, 0.5] }],
    [850, { at: [-1.0, 0, -0.05], yaw: Math.PI - 0.2, hip: [0, 0.98, 0], chest: [0, 0.03, 0], head: [0.1, -0.12, 0], hL: [0.25, 0.84, 0.05], hR: [-0.25, 0.84, 0.05], fL: [0.14, 0.09, 0.05], fR: [-0.14, 0.09, -0.05], tL: [0.25, 0], tR: [-0.25, 0] }],
    [1500, { at: [-1.0, 0, -0.05], yaw: Math.PI - 0.3, hip: [0, 0.98, 0], chest: [-0.05, -0.02, 0], head: [-0.22, -0.3, 0], hL: [0.26, 0.84, 0.05], hR: [-0.26, 0.84, 0.05], fL: [0.14, 0.09, 0.05], fR: [-0.14, 0.09, -0.05], tL: [0.25, 0], tR: [-0.25, 0] }],
    [4250, { at: [-1.0, 0, -0.05], yaw: Math.PI - 0.32, hip: [0, 0.98, 0], chest: [-0.08, -0.04, 0], head: [-0.28, -0.36, 0], hL: [0.26, 0.84, 0.05], hR: [-0.26, 0.84, 0.05], fL: [0.14, 0.09, 0.05], fR: [-0.14, 0.09, -0.05], tL: [0.25, 0], tR: [-0.25, 0] }],
];
const HY = -0.75, LEG = { hip: [0, 0.95, -0.12], fL: [0.12, 0.09, -0.05], fR: [-0.12, 0.09, 0.12], curl: [0.2, 0.85] };
const SHE = [
    [0, { ...LEG, yaw: HY, chest: [0, 0.0, 0], head: [0.1, 0.1, 0], hL: [0.3, 0.9, 0.1], hR: [-0.3, 0.9, 0.1] }],
    [1250, { ...LEG, yaw: HY, hipT: [0, 0.1, 0], chest: [0, 0.14, 0], head: [-0.1, 0.16, 0.05], hL: [0.24, 0.92, 0.2], hR: [-0.28, 1.05, 0.3], eR: [-1, -0.4, 0] }],
    [HIT, { ...LEG, yaw: HY, hipT: [0, 0.62, 0], chest: [0.10, 1.00, 0], head: [0.22, 0.30, 0.14], hL: [0.20, 0.74, 0.34], hR: [-0.20, 1.10, 0.68], eL: [1, -0.2, -0.5], eR: [-0.8, -1, 0], nR: [0.2, -1, 0], nL: [-0.2, 0, -1] }],
    [4250, { ...LEG, yaw: HY, hipT: [0, 0.68, 0], chest: [0.12, 1.06, 0], head: [0.26, 0.30, 0.20], hL: [0.20, 0.72, 0.36], hR: [-0.20, 1.09, 0.70], eL: [1, -0.2, -0.5], eR: [-0.8, -1, 0], nR: [0.2, -1, 0], nL: [-0.2, 0, -1] }],
];

export default {
    id: "film-blade-runner", dur: 4250, hit: HIT, hold: 60, prepare: () => G.prepare(),
    draw(S, t) {
        const { ctx, g } = S, after = t - HIT;
        const on = keys(t, [[820, 0.6], [960, 0.9], [1450, 2.2, ease.inOut]]), gl = t < 820 ? 0 : Math.max(1 - seg(t, 1000, 1500), hash(Math.floor(t / 70)) > 0.93 ? 0.5 : 0, after > 0 ? Math.exp(-after / 90) : 0), lit = seg(t, 860, 1500) * (0.92 + 0.08 * Math.sin(t * 0.05));
        const P = keys(t, [[0, [-1.9, 0.75, 4.9]], [1200, [-1.55, 0.62, 4.5]], [4250, [-0.95, 0.55, 4.15], ease.out2]]), A = keys(t, [[0, [-0.8, 2.6, -6]], [900, [0.2, 2.9, -6]], [HIT, [0.95, 2.45, -6]], [4250, [1.05, 2.05, -6]]]);
        const hum = seg(t, 120, 420) * (1 - seg(t, 620, 1000)), cam = camera([P[0] + 0.012 * hum * Math.sin(t * 0.11), P[1] + 0.012 * hum * Math.sin(t * 0.083), P[2]], A, keys(t, [[0, 1.35], [HIT, 1.45], [4250, 1.5]]), 0.012 * Math.sin(t * 0.001));
        const cp = (q) => keys(q, [[0, [-5.5, 5.4, 11]], [520, [-3.6, 4.5, -4.5], (k) => k], [1100, [-7.5, 6.6, -34], (k) => k], [2000, [-26, 13, -90], (k) => k], [3900, [-60, 30, -190], (k) => k], [4250, [-72, 36, -225], (k) => k]]), c0 = cp(t), c1 = cp(t + 60), z = norm([c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]]), x0 = norm([z[2], 0, -z[0]]), bank = 0.22 + 0.15 * Math.sin(t * 0.003), x = [x0[0] * Math.cos(bank), Math.sin(bank), x0[2] * Math.cos(bank)], y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
        if (!G.put(S, ctx, "city", { ...cam.vals, Car: c0, Cb: [...x, ...y, ...z], Hg: [0, 0, 0, lit], Hp: HOLO }, { max: 0.5e6 })) plain(S, "#7a2a06", "#e0801e");
        const her = pose({ ...perform(t, SHE), sw: 0.150 }, 31, 0, 0.1), b = BIG, v = cam.vals, sc = (q) => [(q[0] - HOLO[0]) / b, (q[1] - HOLO[1]) / b, (q[2] - HOLO[2]) / b], world = (q) => [q[0] * b + HOLO[0], q[1] * b + HOLO[1], q[2] * b + HOLO[2]], face = cam.toScreen(world(her.joint(15)));
        if (on > 0.61) {
            S.puff(ctx, face[0], face[1] + 60, 620, "#ff2a8a", 0.26 * lit, 520);
            G.put(S, ctx, "fig", { ...v, Cp: sc(v.Cp), ...cast(her), Md: 1, On: on, Gg: gl, Lk: [0, 0, 0] }, { max: 0.5e6, light: 0.20 });
        }
        this.lamps(S, t, cam, c0, x, y, z); S.bloom(0.8);
        const tip = world([0, 1, 2].map((i) => her.joint(5)[i] + her.aim[i] * 0.19)), ts = cam.toScreen(tip);
        if (after > -40) { const k = after < 0 ? 0.3 : 0.22 + 0.65 * Math.exp(-after / 200); S.flare(ts[0], ts[1], k * 0.55 * (1 - seg(t, 3300, 3700)), "#ff5fb0", 0.42); }
        G.put(S, ctx, "fig", { ...v, ...cast(pose(perform(t, K_POSES), 1, 0, 0.16)), Md: 0, On: lit, Gg: 0, Lk: [HOLO[0] - 2.5, 5.5, HOLO[2] + 5] }, { max: 0.55e6 });
        this.rain(S, t, lit);
        S.bloom(0.6);
        this.title(S, t, after);
        S.flash(after >= 0 ? 0.14 * Math.exp(-after / 70) : 0, "#ffc0e0"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.05;
    },
    /** Lamps of the car: rear red, engine blue, a long beam forwards. */
    lamps(S, t, cam, c, x, y, z) {
        const at = (a, b, d) => cam.toScreen([0, 1, 2].map((i) => c[i] + x[i] * a + y[i] * b + z[i] * d)), k = 1 - seg(t, 1500, 2600);
        for (const s of [-1, 1]) { const q = at(s * 0.6, 0.12, -2.4); if (q[2] > 1.5) { const r = 1 / q[2]; S.puff(S.g, q[0], q[1], 1500 * r, "#ff3a14", 0.9 * k); S.puff(S.ctx, q[0], q[1], 900 * r, "#ff5a2a", 0.7 * k); S.puff(S.ctx, q[0], q[1], 4200 * r, "#ff4a1c", 0.5 * k, 90 * r); } const e = at(s * 1.15, -0.5, -1.2); if (e[2] > 1.5) S.puff(S.ctx, e[0], e[1], 900 / e[2], "#7fc4ff", 0.65 * k); }
    },
    rain(S, t, lit) {
        const c = S.ctx; c.save(); c.globalCompositeOperation = "lighter";
        for (let i = 0; i < 130; i++) { const d = 0.35 + hash(i + 1), y = ((hash(i + 2) * 1200 + t * 1.7 * d) % 1200) - 600, x = ((hash(i + 3) * 1.3 * S.w + y * 0.10) % (S.w * 1.3)) - S.w * 0.65; c.strokeStyle = i % 3 || !lit ? `rgba(255,190,120,${0.13 * d})` : `rgba(255,130,200,${0.22 * d * lit})`; c.lineWidth = 1.5 * d; c.beginPath(); c.moveTo(x, y); c.lineTo(x - 4 * d, y + 46 * d); c.stroke(); }
        c.restore();
    },
    /** Wide thin letters that switch on line by line, like a tired sign. */
    title(S, t, after) {
        const k = seg(after, 480, 960), out = 1 - seg(t, 4050, 4240); if (k <= 0) return; const { ctx, g } = S, Y = 258, fl = k < 1 ? (hash(Math.floor(t / 80)) > 0.35 ? 1 : 0.55) : 1, o = { size: 96, track: 3.4, cap: "butt", join: "miter", k: ease.inOut(k) };
        band(S, Y, 170, 0.80 * seg(after, 400, 820) * out, "14,4,2");
        for (const [c, a] of [[g, 0.6], [ctx, 1]]) {
            c.save(); c.translate(0, Y); c.globalAlpha = a * out * fl;
            if (c === ctx) { const j = after < 980 ? 9 * (hash(Math.floor(t / 60)) - 0.5) : 0; c.globalCompositeOperation = "lighter"; c.save(); c.translate(-4 - j, 0); S.word(c, { ...o, w: 11, col: "#ff2a6e" }); c.restore(); c.save(); c.translate(4 + j, 0); S.word(c, { ...o, w: 11, col: "#12a6b8" }); c.restore(); c.globalCompositeOperation = "source-over"; S.word(c, { ...o, w: 10.5, col: "#ffe3c2" }); }
            else S.word(c, { ...o, w: 15, col: "#ff6a1c" }); c.restore();
        }
        ctx.save(); ctx.globalAlpha = 0.22 * out * clamp(k * 2); ctx.fillStyle = "#140402"; for (let y = Y - 56; y < Y + 56; y += 6) ctx.fillRect(-S.hw, y, S.w, 2); ctx.restore();
        S.bloom(0.75);
    },
};
