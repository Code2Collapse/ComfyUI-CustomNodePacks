/** Pirates of the Caribbean: a ghost ship bursts bow first out of the moonlit sea, falls back on it, and the kraken takes hold. */
import { HEAD, add, camera, cross, film3d, norm, turn } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { band, plain, putWord, wordPic } from "./named_kit.mjs";

const HIT = 1950, NA = 3, NJ = 12, WAVE = "float a=T*.0011;float h=.55*sin(p.x*.17+a*1.1+.6*sin(p.y*.09))+.42*sin(p.y*.23-a*1.4+p.x*.06)+.22*sin(p.x*.41-p.y*.33+a*2.1);";
const SEA = `${HEAD}
uniform vec3 Sp; uniform mat3 Sm; uniform vec3 Ar[${NA * NJ}]; uniform vec3 An[${NA}]; uniform vec4 Ab[${NA}]; uniform float Aw[${NA}]; uniform vec4 Bu; uniform float Wt, Fl;
// Bu: place x,z of the splash, age (s), strength
const vec3 MO=normalize(vec3(-.20,.235,-1.)),GH=vec3(.16,1.,.62);
float sea(vec2 p){${WAVE}vec2 d=p-Bu.xy;float r=length(d);h+=Bu.w*.42*exp(-pow((r-5.-Bu.z*15.)*.20,2.))*exp(-Bu.z*1.2);return h;}
float sea2(vec2 p){float a=T*.0011;return sea(p)+.16*(n2(p*.9+vec2(a*1.3,-a))-.5)+.10*(n2(p*2.1-a*1.7)-.5)+.045*(n2(p*5.3+a*2.6)-.5);}
float tri(float x){return abs(fract(x)-.5)*2.;}
vec2 sail(vec3 p,float z0,float y0,float y1,float w,float s){ // one torn square sail, full of wind
 vec3 q=p-vec3(0,(y0+y1)*.5,z0);float hh=(y1-y0)*.5,u=q.x/w,v=q.y/hh;float bz=1.5*(1.-u*u)*(1.-.55*v*v)*(1.+.12*sin(T*.006+s+u*3.));float d=abs(q.z-.35-bz)-.035;
 float edge=max(abs(q.x)-w*(1.-.10*v)+.25*n2(vec2(q.y*2.2,s)),max(q.y-hh,-q.y-hh+.9*n2(vec2(q.x*1.3+s*7.,s))*(1.+.8*abs(u))));float tr=n2(vec2(q.x*.95+s*11.,q.y*.55+s*3.))*.75+.25*n2(q.xy*3.1+s);d=max(d,edge);d=max(d,(.30-tr)*1.6);return vec2(d*.62,3.);}
void put(inout vec2 r,float d,float m){if(d<r.x)r=vec2(d,m);}
float deck(float z){return 2.5+.010*z*z+1.9*smoothstep(-7.2,-7.6,z)+1.4*smoothstep(-10.6,-11.,z)+.9*smoothstep(8.4,8.8,z);}
vec2 ship(vec3 p){
 vec2 r=vec2(1e3,0.);float b=length(p-vec3(0,6.,1.))-19.5;if(b>2.)return vec2(b,0.);vec3 a=vec3(abs(p.x),p.yz);
 float z=p.z-.42*max(p.y,0.)*smoothstep(4.,13.,p.z)+.10*max(p.y,0.)*smoothstep(-8.,-14.,p.z),dk=deck(p.z),k=clamp((p.y+2.8)/(dk+2.8),0.,1.);
 float w=3.5*sqrt(max(1.-pow(abs(max(z,0.))/12.6,2.4),0.))*mix(1.,.80,smoothstep(-5.,-14.,z));w*=pow(k,.40)*(1.-.16*k*k);
 float hl=max(a.x-w,max(p.y-dk,max(-p.y-2.8,max(-z-13.6,z-12.45))));float in1=max(a.x-w+.28,max(dk-.75-p.y,-z-13.2));hl=max(hl*.72,-in1*.72);
 float wl=.10*smoothstep(.12,.0,abs(p.y-dk+.95))+.10*smoothstep(.14,.0,abs(p.y-dk+2.15));hl-=wl*smoothstep(.5,.0,abs(a.x-w));{float so=max(abs(p.y-3.4)-.75*smoothstep(7.5,12.,p.z),7.5-p.z);hl=max(hl,-max(so,-(a.x-w+.5)));}hl-=.07*n2(vec2(p.z*1.7,p.y*2.3))*smoothstep(1.6,-1.6,p.y);put(r,hl,1.);
 // gun ports
 vec3 g=vec3(a.x-w,p.y-dk+1.55+.0*p.z,mod(p.z+1.,2.)-1.);if(abs(p.z)<8.2){float gp=box(g,vec3(.28,.40,.42),.02);r.x=max(r.x,-gp);put(r,max(abs(g.x+.22)-.02,max(abs(g.y),abs(g.z))-.42),2.);put(r,max(length(g.yz)-.12,abs(g.x-.22)-.45),5.);}
 // the jaws of the bow
 for(int i=ZERO;i<5;i++){float f=float(i),zb=12.45-1.02*f;vec3 o=vec3(3.5*sqrt(max(1.-pow(zb/12.6,2.4),0.))*.86,4.25,zb+1.75);put(r,cap(a,o,o+vec3(.10,-1.15+.12*f,.16),.21,.012),4.);o.y=2.55;o.z-=.7;o.x-=.08;put(r,cap(a,o,o+vec3(.12,1.0-.1*f,.16),.19,.012),4.);}
 put(r,length(a-vec3(1.75,5.35,12.2))-.27,2.);
 float b1=cap(p,vec3(0,4.2,11.5),vec3(0,8.6,20.),.26,.10);
 for(int i=ZERO;i<3;i++){float f=float(i),mz=i==0?6.2:i==1?-1.2:-8.6,mh=i==0?17.5:i==1?20.5:15.;b1=min(b1,cap(p,vec3(0,0,mz),vec3(0,mh,mz-.5),.30,.09));float y0=i==2?8.:6.2,y1=y0+(mh-y0)*.46,y2=y0+(mh-y0)*.82,w0=i==1?5.6:i==0?5.0:3.8;
  b1=min(b1,cap(a,vec3(0,y0,mz+.3),vec3(w0+.5,y0+.1,mz+.3),.13,.05));b1=min(b1,cap(a,vec3(0,y1,mz+.3),vec3(w0*.86+.4,y1+.1,mz+.3),.12,.05));b1=min(b1,cap(a,vec3(0,y2,mz+.2),vec3(w0*.62+.3,y2+.1,mz+.2),.10,.04));
  put(r,cap(a,vec3(.05,mh*.80,mz-.3),vec3(3.,dk-.2,mz-1.5),.035,.035)*.9,5.);put(r,cap(a,vec3(.05,mh*.80,mz-.3),vec3(3.,dk-.2,mz-.3),.035,.035)*.9,5.);put(r,cap(a,vec3(.05,mh*.80,mz-.3),vec3(3.,dk-.2,mz-2.7),.035,.035)*.9,5.);
  vec2 s=sail(p,mz+.1,y0+.15,y1-.1,w0,f+1.);put(r,s.x,3.);s=sail(p,mz+.1,y1+.15,y2-.1,w0*.80,f+4.);put(r,s.x,3.);}
 put(r,b1,5.);put(r,cap(p,vec3(0,16.8,5.7),vec3(0,8.4,19.6),.03,.03),5.);put(r,cap(p,vec3(0,11.4,5.9),vec3(0,6.4,15.6),.03,.03),5.);
 // lanterns at the stern
 put(r,length(a-vec3(1.6,dk+1.0,-13.2))-.26,2.);put(r,cap(a,vec3(1.6,dk-.3,-13.2),vec3(1.6,dk+.8,-13.2),.05,.05),5.);
 return r;}
float arm(vec3 p,int k,out vec3 q){ // q = along, around, radius
 float b=length(p-Ab[k].xyz)-Ab[k].w;q=vec3(0);if(b>1.)return b;float d=1e3,bs=0.;int bi=0;float bh=0.;
 for(int i=ZERO;i<${NJ - 1};i++){vec3 a=Ar[k*${NJ}+i],c=Ar[k*${NJ}+i+1]-a;float h=clamp(dot(p-a,c)/dot(c,c),0.,1.);float s=(float(i)+h)/${NJ - 1}.;float e=length(p-a-c*h)-Aw[k]*(1.-.93*pow(s,.8));if(e<d){bs=s;bi=i;bh=h;}d=smin(d,e,.36-.34*s);}
 float ra=Aw[k]*(1.-.93*pow(bs,.8));vec3 a=Ar[k*${NJ}+bi],c=normalize(Ar[k*${NJ}+bi+1]-a),o=p-a-c*dot(p-a,c);vec3 sd=An[k],nn=normalize(sd*c.y-vec3(0,1,0)*dot(c,sd)),m=normalize(cross(nn,c));float u=dot(o,nn),v=dot(o,m);float an=atan(v,u);q=vec3(bs,an,ra);
 // two rows of cups on the inner side
 float sl=bs*23.,cy=(fract(17.*log(1.06/(1.06-bs)))-.5)*(1.06-bs)*1.35;float cx=abs(v)-ra*.42;if(u>0.&&bs<.93&&bs>.035){float cr=ra*.27,l=length(vec2(cy,cx));float dk=dot(o,nn)-ra*.80;float cup=length(vec2(l-cr*.72,dk-ra*.10))-cr*.36;d=smin(d,cup,.06*ra);}
 d-=ra*.045*sin(sl*4.+2.*sin(an*3.))*smoothstep(.35*ra,-.35*ra,u);d+=ra*.07*(n3(p*2.2/max(ra,.2))-.5);return d*.75;}
vec2 map(vec3 p,out vec3 q){vec2 r=ship((p-Sp)*Sm);vec3 z;q=vec3(0);for(int k=ZERO;k<${NA};k++){float d=arm(p,k,z);if(d<r.x){r=vec2(d,9.);q=z;}}return r;}
vec3 sky(vec3 d){
 float m=dot(d,MO);vec2 q=d.xy/max(abs(d.z),.25);float f=fbm(q*2.1+vec2(T*.00007,0)),g=fbm(q*5.2+f*2.2-vec2(T*.00012,0));float cl=smoothstep(.38,.80,f*.72+g*.36);
 vec3 c=mix(vec3(.016,.045,.066),vec3(.003,.009,.020),smoothstep(0.,.75,d.y));vec2 mq=(q-MO.xy/-MO.z)*vec2(1.,1.);float r=length(mq);float disc=smoothstep(.142,.137,r);vec3 moon=vec3(.95,1.,.88)*(.72+.34*fbm(mq*17.+5.)-.22*smoothstep(.45,.7,fbm(mq*9.)));
 c+=moon*disc*.62;c+=vec3(.30,.55,.52)*(exp(-r*3.6)*.55+exp(-r*12.)*.35);vec3 cc=vec3(.010,.024,.034)+vec3(.42,.66,.62)*(exp(-r*2.7)*.62*(1.-.55*g)+.02);cc+=vec3(.55,.80,.9)*Fl*g*.7;c=mix(c,cc,cl*(.95-.35*disc));
 c+=step(.9965,h2(floor(q*170.)))*vec3(.7,.85,1.)*(1.-cl)*smoothstep(.1,.5,d.y)*(1.-disc);return c;}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c,q=vec3(0);
 // sea first: it limits everything else
 float ts=1e3;if(rd.y<.10){float t0=max((ro.y-2.6)/max(-rd.y,1e-3),0.);if(rd.y>=0.)t0=0.;float t=max(t0,.5),tp=t;for(int i=ZERO;i<70;i++){vec3 p=ro+rd*t;float h=p.y-sea(p.xz);if(h<.0){float a0=tp,b0=t;for(int j=ZERO;j<6;j++){float md=.5*(a0+b0);vec3 q2=ro+rd*md;if(q2.y>sea(q2.xz))a0=md;else b0=md;}ts=b0;break;}tp=t;t+=max(h*.62,.014*t);if(t>240.)break;}if(ts>900.&&rd.y<-.004)ts=min(ro.y/-rd.y,400.);}
 float t=1.,m=0.;bool hit=false;for(int i=ZERO;i<100;i++){vec2 h=map(ro+rd*t,q);if(h.x<.0011*t&&h.y>.5){hit=true;m=h.y;break;}t+=max(h.x,.002*t);if(t>min(ts,75.))break;}
 vec3 Lm=normalize(vec3(-.42,.52,-.62)),Lf=normalize(vec3(.55,.55,.65));
 bool onS=hit&&t<ts,onW=!onS&&ts<900.;vec3 sn=vec3(0);float sd=0.;{vec3 p0=ro+rd*(onS?t:ts),z;for(int i=ZERO;i<5;i++){if(!onS&&(i<4||!onW))continue;vec3 s=.5773*(2.*vec3(((i+3)>>1)&1,(i>>1)&1,i&1)-1.);if(i==4)sn=normalize(sn+1e-9);float d=map(i<4?p0+s*(.004+.0009*t):onS?p0+sn*.55:p0+vec3(0,.3,0),z).x;if(i<4)sn+=s*d;else sd=d;}}
 if(onS){vec3 p=ro+rd*t,n;n=sn;float ao=clamp(.25+sd*1.5,0.,1.);
  vec3 l=(p-Sp)*Sm,al=vec3(.05),em=vec3(0);float sp=.5,gl=24.;float wet=smoothstep(.50,.74,n2(vec2((l.x+l.z)*2.6,l.y*.42+T*.0052))*.6+.4*n2(vec2((l.x+l.z)*7.,l.y*.9+T*.009)));
  if(m<1.5){float pl=smoothstep(.0,.10,abs(fract(l.y*2.4+.02*l.z)-.5)-.38);al=mix(vec3(.060,.050,.036),vec3(.020,.034,.026),n2(vec2(l.z*.6,l.y*2.)))*(.6+.6*n2(vec2(l.z*1.1,floor(l.y*2.4)*3.)))*(1.-.65*pl);al=mix(al,vec3(.12,.155,.115),smoothstep(.58,.75,fbm(l.zy*1.6))*smoothstep(2.4,-1.,l.y));{float pz=abs(mod(l.z+1.,2.)-1.),py=l.y-deck(l.z)+1.55;if(abs(l.z)<9.)em+=GH*.42*exp(-length(vec2(pz,py))*2.6);if(l.z>7.4&&abs(l.y-3.4)<.75*smoothstep(7.5,12.,l.z))em+=GH*.16;}if(l.z<-13.1){vec2 w=fract(vec2(l.x*1.2,l.y*.9))-.5;float o=step(max(abs(w.x)*1.15,abs(w.y)),.36)*step(1.2,l.y);em+=o*mix(GH,vec3(1.,.62,.2),.35)*1.1;}}
  else if(m<2.5){em=GH*2.6;al=vec3(.1);}
  else if(m<3.5){al=vec3(.085,.090,.074)*(.4+.8*fbm(l.xy*vec2(.7,1.7)))*(1.-.4*step(.93,tri(l.x*.42)));float bk=max(dot(-n*sign(dot(n,rd)),Lm)*-1.,0.);em+=vec3(.36,.56,.50)*.085*(.35+bk)*(.45+.9*fbm(l.xy*vec2(1.3,.5)+9.))+GH*.012;sp=.12;gl=8.;wet*=.35;}
  else if(m<4.5){al=vec3(.40,.39,.29)*(.7+.4*n3(l*3.));sp=.6;}
  else if(m<5.5)al=vec3(.030,.030,.026);
  else{bool cup=abs(q.y)<1.15;al=cup?mix(vec3(.36,.205,.185),vec3(.50,.33,.27),n3(p*3.)):mix(vec3(.075,.052,.066),vec3(.15,.062,.058),n3(p*1.3));al*=.65+.5*n3(p*7.);sp=1.5;gl=44.;wet*=.5;n=normalize(n+.12*(vec3(n3(p*9.),n3(p*9.+7.),n3(p*9.+15.))-.5));em+=GH*.012;}
  vec3 v=-rd;float dm=max(dot(n,Lm),0.),df=max(dot(n,Lf),0.);c=al*(vec3(.60,.92,.86)*2.3*dm+vec3(.24,.44,.56)*2.3*df+vec3(.05,.085,.10)*(.6+.4*n.y));c+=sp*(vec3(.62,.95,.9)*.55*pow(max(dot(n,normalize(Lm+v)),0.),gl)+vec3(.3,.5,.62)*.35*pow(max(dot(n,normalize(Lf+v)),0.),gl*.7));
  c+=al*GH*1.5*max(-n.y*.6+.45,0.)*smoothstep(6.,-1.,p.y)*.75;c+=vec3(.55,.85,.8)*.20*pow(1.-max(dot(n,v),0.),3.)*(.3+dm);c*=ao;if(m>8.5)wet*=.15;c+=wet*Wt*vec3(.42,.60,.62)*(.10+.34*dm+.16*df);c+=em+vec3(.55,.8,.9)*Fl*al*2.2*max(dot(n,Lf),0.);
 }else if(onW){t=ts;vec3 p=ro+rd*t;vec2 e=vec2(.03+.006*t,0);vec3 n=normalize(vec3(sea2(p.xz-e.xy)-sea2(p.xz+e.xy),2.*e.x,sea2(p.xz-e.yx)-sea2(p.xz+e.yx)));n=normalize(mix(n,vec3(0,1,0),smoothstep(30.,160.,t)*.65));
  float fr=.03+.97*pow(1.-max(dot(n,-rd),0.),5.);vec3 rf=reflect(rd,n);rf.y=abs(rf.y)+.015;c=mix(vec3(.004,.022,.028)+vec3(.01,.07,.062)*max(n.x*-.4+n.z*-.3+.25,0.)*smoothstep(-.6,1.1,p.y),sky(normalize(rf)),fr*.9);
  c+=vec3(.75,1.,.88)*pow(max(dot(rf,MO),0.),140.)*1.5+vec3(.4,.7,.64)*pow(max(dot(rf,MO),0.),14.)*.11;
  vec3 l=(vec3(p.x,p.y,p.z)-Sp)*Sm;float lace=fbm(p.xz*1.5+vec2(0,T*.0006)),l2=n2(p.xz*6.);float fo=smoothstep(3.4,.0,sd)*smoothstep(.30,.62,lace+.28*smoothstep(1.4,0.,sd)+.12*l2);
  float r=length(p.xz-Bu.xy),w=5.+Bu.z*15.;fo+=Bu.w*exp(-Bu.z*.75)*smoothstep(w+1.5,w-3.5,r)*smoothstep(.36,.66,lace+.15*l2);fo+=smoothstep(.78,1.25,p.y)*smoothstep(.45,.7,lace)*.55;c=mix(c,vec3(.40,.56,.56)*(.5+.65*lace+.3*l2),clamp(fo,0.,.92));
  c+=GH*exp(-max(sd,0.)*.30)*.085*(1.+.6*lace);vec2 g=p.xz-Sp.xz;c+=GH*smoothstep(-2.,-14.,Sp.y)*exp(-dot(g,g)*.012)*.32*(.5+lace);}
 else{c=sky(rd);t=300.;}
 float hz=exp(-abs(rd.y+.005)*13.);c=mix(c,vec3(.040,.100,.105)+vec3(.12,.2,.18)*exp(-length(uv/F-MO.xy)*2.),(1.-exp(-max(t-18.,0.)*.0085))*(.45+.5*hz)*step(t,299.)+.45*hz*step(299.,t));
 // thrown water: sheets that stand in front of and behind the hull
 if(Bu.w>.01)for(int i=ZERO;i<6;i++){float k=float(i),zz=Bu.y+8.-k*3.1,tt=(zz-ro.z)/rd.z;if(tt<0.||tt>t)continue;vec3 p=ro+rd*tt;float x=p.x-Bu.x,s=Bu.z,v=24.-1.8*k;float wd=4.+s*13.,H=max((v*s-19.*s*s),-1.)*(.55+.75*n2(vec2(x*.42+k*9.,k)))*exp(-x*x/(wd*wd));float y=p.y;if(y>H+3.||y<-2.)continue;
  vec2 u=vec2((x/(1.+s*1.4)+sign(x)*y*-.10)*.85+k*5.,y*.30-v*s*.22);float f=fbm(u*1.6)*.62+.38*fbm(vec2(u.x*5.,u.y*2.2));float a=smoothstep(.36,.70,f+.28*smoothstep(H,H-5.,y)-.18*smoothstep(-1.,2.,y-H))*smoothstep(H+2.2,H-1.4,y)*Bu.w*exp(-s*.85)*.8*smoothstep(.2,1.8,H);c=mix(c,vec3(.50,.70,.69)*(.35+.95*f)+vec3(.2,.28,.25)*max(dot(rd,MO),0.),clamp(a,0.,.93));}
 float ms=fbm(uv*vec2(1.6,4.)+vec2(T*.00016,0));c=mix(c,vec3(.085,.165,.160),smoothstep(.42,.85,ms)*smoothstep(.12,-.45,uv.y)*smoothstep(-.95,-.3,uv.y)*.36);
 O=vec4(film(c*c*(1.75/(c+.11))),1);}`;
const G = await film3d({ sea: SEA });

/** The same waves as the shader, for things that must float. */
const wave = (x, y, T) => { const a = T * 0.0011; return 0.55 * Math.sin(x * 0.17 + a * 1.1 + 0.6 * Math.sin(y * 0.09)) + 0.42 * Math.sin(y * 0.23 - a * 1.4 + x * 0.06) + 0.22 * Math.sin(x * 0.41 - y * 0.33 + a * 2.1); };
/** One arm: grows from the sea and curls in the plane of `to`. Returns points, the inner direction and a sphere around it. */
function arm(base, to, len, g, curl, sway, t) {
    const L = len * Math.max(0.02, g), sg = L / (NJ - 1), side = norm(to), pts = []; let p = [base[0], base[1] - (1 - g) * 3, base[2]], a = -0.34 + 0.06 * Math.sin(t * 0.0022 + sway);
    for (let i = 0; i < NJ; i++) { pts.push(p); const s = i / (NJ - 1); a += (curl * (0.04 + s ** 1.7 * 1.5) + 0.10 * Math.sin(t * 0.0035 + sway + s * 5) * s) * (0.35 + 0.65 * g) * 0.42; p = add(add(p, [0, 1, 0], Math.cos(a) * sg), side, Math.sin(a) * sg); }
    let lo = [99, 99, 99], hi = [-99, -99, -99]; for (const q of pts) for (let j = 0; j < 3; j++) { lo[j] = Math.min(lo[j], q[j]); hi[j] = Math.max(hi[j], q[j]); }
    const m = lo.map((v, j) => (v + hi[j]) / 2); return { pts, ball: [...m, Math.max(...pts.map((q) => Math.hypot(q[0] - m[0], q[1] - m[1], q[2] - m[2]))) + 1.7] };
}

export default {
    id: "film-ghost-ship", dur: 4300, hit: HIT, hold: 90, prepare: () => G.prepare(),
    /** The title, painted on the first frame (still see-through then), so no later frame waits for it. */
    word: (S) => wordPic(S, "pir", { font: "900 $px 'Caslon Antique', 'Old English Text MT', 'Palatino Linotype', P052, 'Book Antiqua', Georgia, serif", size: 162, sx: 0.9, gap: 6, big: 1.3, drop: 0.1, max: 0.8, tall: 2.2, face: [[0, "#f3ead0"], [0.4, "#c9ad74"], [0.55, "#6d5128"], [0.64, "#b48d4e"], [1, "#4a3014"]], edge: [[0, "#fff6dc"], [0.5, "#2c1c0a"], [1, "#a9844a"]], edgeW: 2.8, deep: [0, 8, 9], side: ["#4a3214", "#0a0602"], wear: 0.4 }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, beat = after >= 0 ? Math.exp(-after / 170) : 0, bob = seg(t, HIT + 300, HIT + 1100);
        const y = keys(t, [[0, -27], [420, -25], [1120, 5.4, ease.out2], [1430, 6.4, ease.out2], [HIT, -0.5, ease.in2], [2420, 0.9, ease.out2], [3000, 0.1], [4300, 0.2]]) + bob * wave(0, -8, t) * 0.5, pitch = keys(t, [[0, -1.0], [900, -0.92], [1430, -0.46, ease.inOut], [HIT, 0.17, ease.in2], [2420, -0.07, ease.out2], [3000, 0.02], [4300, -0.02]]), yaw = keys(t, [[0, 0.74], [HIT, 0.80], [4300, 0.94]]);
        const f = keys(t, [[0, -15], [420, -13], [HIT, -1], [4300, 1.2, ease.out2]]), M = turn(yaw, pitch, 0.05 * Math.sin(t * 0.0021) + 0.05 * beat), pos = [Math.sin(yaw) * f - 1.5, y, Math.cos(yaw) * f - 10];
        // the splash: first where the bow breaks out, then the great one when the hull falls
        const B = after >= -60 ? [2.5, -5, Math.max(0, after + 60) / 1000, 1] : t > 560 ? [pos[0] + 3, pos[2] + 2, (t - 560) / 1000, 0.85 * seg(t, 560, 700) * (1 - seg(t, 1500, 1880))] : [0, 0, 0, 0];
        const ga = seg(t, 2080, 2960, ease.out3), gb = seg(t, 2220, 3150, ease.out3), gc = seg(t, 2330, 3300, ease.out3);
        const A = [arm([11.2, -2.4, 9.5], [-1, 0, -0.35], 21, ga, 1.05, 0, t), arm([-16.5, -2.4, -9], [1, 0, 0.12], 25, gb, 0.95, 2, t), arm([9.5, -2.4, -21], [-1, 0, 0.2], 25, gc, 1.1, 4, t)], N = [[-1, 0, -0.35], [1, 0, 0.12], [-1, 0, 0.2]].map(norm);
        const P = keys(t, [[0, [-7, 1.7, 24]], [700, [-5, 1.9, 23]], [HIT, [0, 2.9, 22.5], ease.inOut], [4300, [3.2, 3.6, 25.5], ease.out2]]), L = keys(t, [[0, [-3, 1.0, -10]], [700, [0, 3.4, -10]], [1430, [1, 9.6, -10], ease.out2], [HIT, [0.5, 6.2, -10], ease.in2], [2700, [0, 5.4, -10]], [4300, [0, 5.3, -10]]]);
        const cam = camera([P[0] + beat * 0.25 * Math.sin(t * 0.1), P[1] + beat * 0.22 * Math.sin(t * 0.14) + 0.12 * Math.sin(t * 0.002), P[2]], L, keys(t, [[0, 1.7], [1430, 1.42], [HIT, 1.5], [4300, 1.55]]), keys(t, [[0, -0.05], [1430, 0.06], [HIT, -0.03], [4300, 0.015]]) + 0.01 * Math.sin(t * 0.0017));
        if (!G.put(S, ctx, "sea", { ...cam.vals, Sp: pos, Sm: M, Ar: A.flatMap((a) => a.pts.flat()), An: N.flat(), Ab: A.flatMap((a) => a.ball), Aw: [1.25 * ga + 0.02, 1.35 * gb + 0.02, 1.3 * gc + 0.02], Bu: B, Wt: t < 2300 ? 1 : lerp(1, 0.35, seg(t, 2300, 3600)), Fl: 0.9 * beat }, { max: 0.78e6 })) plain(S, "#04101c", "#12323a");
        // drops and spray
        const c0 = cam.toScreen([B[0], 0, B[1] + 6]), jet = (t0, n, v, seed, w) => S.sparks({ t0, n, x: c0[0], y: c0[1], speed: [v * 0.25, v], dir: -Math.PI / 2, spread: 1.15, grav: 1250, life: [500, 1500], cols: ["#9cc4c0", "#5d8f90", "#3c686c"], seed, w, drag: 0.9, trail: 34 });
        jet(610, 110, 1000, 3, 1.7); jet(HIT - 30, 180, 1350, 8, 1.9); jet(HIT + 90, 80, 900, 12, 1.5);
        for (let i = 0; i < 46 * S.I; i++) { const h = hash(i), x = ((h * 1.4 * S.w - t * 0.16 * (0.5 + hash(i + 2))) % (S.w * 1.4) + S.w * 1.4) % (S.w * 1.4) - S.hw * 1.4, yy = -520 + ((t * 0.10 * (0.5 + hash(i + 4)) + hash(i + 6) * 1040) % 1040); S.puff(ctx, x, yy, 1.5 + 4 * hash(i + 8) ** 3, "#bfe9e2", 0.32); }
        S.bloom(0.65);
        if (after > 420) this.title(S, t, after);
        S.flash(0.16 * beat, "#a9e6e0"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.04;
    },
    /** Salt-eaten metal letters that rise dripping from the sea over two crossed cutlasses. */
    title(S, t, after) {
        const { ctx, g } = S, Y = 272, out = 1 - seg(t, 4080, 4280), k = seg(after, 450, 1100, ease.out3);
        const T = this.word(S);
        band(S, Y, 215, 0.84 * seg(after, 420, 900) * out, "2,8,10");
        const sw = S.bake("cutlass", 620, 150, (c) => { const b = c.createLinearGradient(0, -20, 0, 26); b.addColorStop(0, "#eef6ee"); b.addColorStop(0.45, "#8da39c"); b.addColorStop(0.55, "#3c4b48"); b.addColorStop(1, "#aebfb6"); c.fillStyle = b; c.beginPath(); c.moveTo(-170, -13); c.bezierCurveTo(0, -10, 170, -20, 296, -58); c.bezierCurveTo(200, 18, 20, 22, -170, 14); c.closePath(); c.fill(); c.strokeStyle = "rgba(255,255,255,.55)"; c.lineWidth = 1.4; c.stroke(); c.strokeStyle = "rgba(10,20,20,.6)"; c.lineWidth = 2; c.beginPath(); c.moveTo(-165, -5); c.bezierCurveTo(0, -2, 130, -10, 240, -36); c.stroke(); const q = c.createLinearGradient(0, -40, 0, 40); q.addColorStop(0, "#f0d48c"); q.addColorStop(1, "#6b4615"); c.fillStyle = c.strokeStyle = q; c.lineWidth = 9; c.beginPath(); c.moveTo(-172, -30); c.quadraticCurveTo(-166, 0, -176, 30); c.stroke(); c.lineWidth = 7; c.beginPath(); c.moveTo(-176, 28); c.bezierCurveTo(-220, 52, -270, 34, -284, 4); c.stroke(); c.fillStyle = "#2a170b"; c.beginPath(); c.roundRect(-284, -9, 110, 20, 9); c.fill(); c.fillStyle = q; c.beginPath(); c.arc(-288, 1, 13, 0, TAU); c.fill(); });
        const s = seg(after, 560, 900, ease.outBack); if (s > 0) for (const d of [-1, 1]) { ctx.save(); ctx.globalAlpha = out * clamp(s); ctx.translate(d * lerp(-900, -40, s), Y + 16); ctx.scale(d, 1); ctx.rotate(-0.2); ctx.scale(1.25, 1.25); ctx.drawImage(sw, -310, -75, 620, 150); ctx.restore(); }
        const clang = after > 800 ? Math.exp(-(after - 800) / 110) : 0; if (clang > 0.02) S.flare(0, Y - 40, clang * 0.35, "#d9fff2", 0.5); S.sparks({ t0: HIT + 800, n: 50, x: 0, y: Y - 40, speed: [200, 800], dir: -1.57, spread: 1.6, life: [200, 600], cols: ["#ffffff", "#ffe2a0"], seed: 21, w: 2 });
        ctx.save(); ctx.beginPath(); ctx.rect(-S.hw, Y - 260, S.w, 260 + T.L.size * 0.62); ctx.clip(); ctx.globalAlpha = out; putWord(ctx, T, 0, Y + (1 - k) * 190); ctx.restore();
        g.save(); g.globalCompositeOperation = "lighter"; g.globalAlpha = out * (0.10 + 0.45 * (1 - k)) * seg(after, 450, 600); putWord(g, T, 0, Y + (1 - k) * 190); g.restore();
        for (let i = 0; i < 46; i++) { const u = hash(i + 3), p = (after * 0.0011 * (0.7 + hash(i)) + hash(i + 8)) % 1, x = (u - 0.5) * T.L.w, a = seg(after, 600, 900) * (1 - seg(after, 1500, 2200)) * (1 - p); if (a > 0.01) { ctx.globalAlpha = a * out; ctx.fillStyle = "#d8fff4"; ctx.beginPath(); ctx.ellipse(x, Y + 52 + p * p * 130, 1.7, 3 + 9 * p, 0, 0, TAU); ctx.fill(); } } ctx.globalAlpha = 1;
        S.bloom(0.6);
    },
};
