/** Alien: a wet corridor, a motion tracker that counts down, and the shape that unfolds out of the ceiling. */
import { HEAD, camera, film3d, norm } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { band, plain } from "./named_kit.mjs";

const HIT = 2150;
const SRC = `${HEAD}
uniform vec3 P[27];uniform vec4 Lt;uniform float Jaw,Inn,Strobe;uniform mat3 Hd; // P: joints; Hd: head axes
int mt;
void put(inout float r,float d,int m){if(d<r){r=d;mt=m;}}
float rib(float u,float n){return abs(sin(u*n));}
float limbs(vec3 p){float r=1e3;
 for(int s=ZERO;s<2;s++){int i=4+s*4;vec3 a=P[i],e=P[i+1],w=P[i+2],f=P[i+3];
  float d=cap(p,a,e,.052,.030);d=smin(d,length(p-mix(a,e,.35))-.052,.05);d=smin(d,length(p-e)-.044,.03);
  float u=dot(p-e,normalize(w-e));d=smin(d,cap(p,e,w,.040,.024)-.005*rib(u,75.),.025);d=smin(d,cap(p,e,e+normalize(e-a)*.13+vec3(0,.03,0),.024,.004),.02);
  vec3 z=normalize(f-w),x=normalize(cross(z,vec3(.1,.2,1.)));vec3 y=cross(x,z);vec3 q=p-w;q=vec3(dot(q,x),dot(q,z),dot(q,y));d=smin(d,ell(q-vec3(0,.045,0),vec3(.034,.055,.018)),.02);
  for(int k=ZERO;k<3;k++){float g=float(k)-1.;vec3 t0=vec3(g*.024,.08,.0),t1=vec3(g*.052,.175,.030),t2=vec3(g*.058,.285,-.012);d=smin(d,min(cap(q,t0,t1,.013,.011),cap(q,t1,t2,.011,.003)),.012);}
  d=smin(d,min(cap(q,vec3(.03,.02,0),vec3(.085,.07,.03),.013,.009),cap(q,vec3(.085,.07,.03),vec3(.095,.15,.0),.009,.002)),.012);
  r=min(r,d);}
 for(int s=ZERO;s<2;s++){int i=12+s*3;vec3 a=P[i],e=P[i+1],w=P[i+2];float d=smin(cap(p,a,e,.085,.048),cap(p,e,w,.050,.026),.04);float u=dot(p-e,normalize(w-e));d-=.005*rib(u,60.);r=min(r,d);}
 return r;}
float creature(vec3 p){mt=1;
 float r=1e3;
 // spine, chest, ribs
 vec3 A=P[0],Bb=P[1],C=P[2],N=P[3];vec3 ax=normalize(Bb-A);float u=dot(p-A,ax);
 float d=smin(cap(p,A,Bb,.155,.085),cap(p,Bb,C,.085,.110),.10);vec3 q=p-A;float rg=rib(u+.25*length(q-ax*u),34.);d-=.016*rg*smoothstep(.24,.05,abs(u));
 d=smin(d,cap(p,A-ax*.10,N,.085,.052)-.006*rib(dot(p-N,normalize(N-A)),80.),.07);
 for(int s=ZERO;s<2;s++)d=smin(d,cap(p,A-ax*.08,P[4+s*4],.07,.055),.05);
 for(int k=ZERO;k<4;k++){vec3 b=P[18+k];vec3 t=b+(b-P[22])*.0;d=smin(d,cap(p,b,P[22]+(b-P[22])*1.9+vec3(0,.10,0),.028,.018),.03);}   // pipes on the back
 put(r,d,1);put(r,limbs(p),1);
 d=cap(p,P[23],P[24],.040,.026);d=smin(d,cap(p,P[24],P[25],.026,.006),.02);d-=.007*rib(dot(p,normalize(P[25]-P[23])),70.);put(r,d,1);
 // head: long smooth dome, jaws below
 vec3 h=(p-P[26])*Hd;if(length(h-vec3(0,.02,-.16))>.62){put(r,length(h-vec3(0,.02,-.16))-.52,2);return r;}
 vec3 a=vec3(abs(h.x),h.yz);float z=h.z;float yc=.050-.55*(z+.14)*(z+.14)+.02*z;
 float dome=ell(vec3(h.x,h.y-yc*.9,z+.185),vec3(.088,.093,.345));
 float gro=.0035*smoothstep(.03,.0,abs(h.y-.012))*sin(z*95.);float sk=dome+gro;
 float ms=ell(h-vec3(0,-.035,.085),vec3(.060,.062,.085));ms=smin(ms,ell(a-vec3(.052,-.03,-.01),vec3(.026,.055,.10)),.03);
 float jd=Jaw*.55;vec3 j=h-vec3(0,-.055,-.02);j.yz=mat2(cos(jd),-sin(jd),sin(jd),cos(jd))*j.yz;
 float jw=ell(j-vec3(0,-.030,.085),vec3(.046,.026,.088));jw=smax(jw,-ell(j-vec3(0,-.004,.095),vec3(.034,.022,.075)),.006);jw=smin(jw,cap(vec3(abs(j.x),j.yz),vec3(.05,.02,-.03),vec3(.04,-.025,.05),.016,.012),.02);
 ms=smax(ms,-ell(h-vec3(0,-.082,.110),vec3(.036,.034,.075)),.008); // open mouth
 put(r,smin(sk,ms,.022),2);put(r,jw,2);
 // lips drawn back over steel teeth
 float ang=atan(h.x,h.z-.06);float tr=length(vec2(h.x*1.35,h.z-.075));float cell=ang*13.;float ci=floor(cell)+.5;float ta=ci/13.;vec2 tc=vec2(sin(ta)/1.35,cos(ta))*.072+vec2(0,.075);
 float long1=.017+.011*step(1.3,abs(ci))*step(abs(ci),2.);vec3 tq=vec3(h.x-tc.x,h.y+.068,h.z-tc.y);float td=max(length(tq.xz)-.0062*clamp((tq.y+long1)/long1,0.,1.),abs(tq.y+long1*.5)-long1*.5);if(abs(ang)<1.5)put(r,td*.8,3);
 vec2 tl=vec2(sin(ta)/1.45,cos(ta))*.068+vec2(0,.083);vec3 lq=vec3(j.x-tl.x,j.y+.018,j.z-tl.y);float ld=max(length(lq.xz)-.0056*clamp((.022-lq.y)/.022,0.,1.),abs(lq.y-.010)-.011);if(abs(ang)<1.5)put(r,ld*.8,3);
 for(int k=ZERO;k<2;k++){float s=float(k);put(r,cap(a,vec3(.030+s*.010,-.045,.105-s*.035),vec3(.027+s*.012,-.060-.075*Jaw,.095-s*.035),.0034,.0034),4);}  // tendons
 // the second mouth
 float L=.03+.20*Inn;vec3 t=h-vec3(0,-.075,.02);float tg=box(t-vec3(0,0,L*.5+.02),vec3(.015,.013,L*.5+.02),.006);tg=smin(tg,box(t-vec3(0,0,L+.04),vec3(.019,.017,.026),.007),.01);tg=smax(tg,-box(t-vec3(0,-.002,L+.066),vec3(.013,.006+.004*Inn,.02),.002),.003);put(r,tg,5);
 float tt=max(box(t-vec3(0,.0025,L+.063),vec3(.012,.0045,.0035),.001),.0018-abs(fract(t.x/.0056)-.5)*.0056);put(r,tt,3);
 return r;}
/* the corridor: ribs, pipes, grating */
float hall(vec3 p){
 float z=mod(p.z+.7,1.4)-.7;vec2 q=vec2(abs(p.x),p.y-1.25);float oct=max(max(q.x-1.12,abs(q.y)-1.25),(q.x+abs(q.y))*.7071-1.30);float d=-oct;
 float fr=max(abs(z)-.085,-(oct+.16));d=min(d,fr);d=min(d,max(abs(abs(z)-.32)-.018,-(oct+.055)));
 for(int i=ZERO;i<3;i++){float f=float(i);vec2 c=vec2(1.02-.17*f,1.02+.085*f+.02*f*f);d=min(d,length(q-c*vec2(1.,1.))-.045-.012*step(.6,abs(fract(p.z*1.7+f*.3)-.5)*2.));}
 d=min(d,length(vec2(q.x-1.05,q.y-.1))-.055);d=min(d,length(vec2(q.x-1.08,q.y+.12))-.03);d=min(d,box(vec3(q.x-1.1,q.y+.62,z-.35),vec3(.09,.20,.16),.02));
 return d;}
float map(vec3 p,bool c){float h=hall(p);if(!c)return h;float b=length(p-P[0])-1.45;float k=b>.2?b:creature(p);if(h<k)mt=0;return min(h,k);}
vec3 nrm(vec3 p,float e,bool c){vec3 n=vec3(0);for(int i=ZERO;i<4;i++){vec3 s=.5773*(2.*vec3((((i+3)>>1)&1),((i>>1)&1),(i&1))-1.);n+=s*map(p+s*e,c);}return normalize(n);}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c=vec3(0);float t=.05;int m=-1;bool hit=false;
 vec3 o=ro-P[0];float b=dot(o,rd),D=b*b-dot(o,o)+1.5*1.5;bool near=D>0.;
 for(int i=ZERO;i<92;i++){float d=map(ro+rd*t,near);if(d<.0009*t+.0003){hit=true;break;}t+=d*(near?.80:.92);if(t>17.)break;}
 vec3 haze=vec3(.007,.022,.027);
 if(hit){vec3 p=ro+rd*t;map(p,near);m=mt;vec3 n=nrm(p,m==0?.003:.0012,near&&m>0);vec3 v=-rd;vec3 al;float sp,gl;
  float gr=n3(p*vec3(9.,9.,9.)),fi=n3(p*70.);
  if(m==0){al=mix(vec3(.030,.034,.034),vec3(.075,.070,.058),gr)*(.7+.5*fi);sp=.35;gl=24.;if(p.y<.02){vec2 g=abs(fract(p.xz*vec2(9.,9.))-.5);float w=smoothstep(.30,.44,max(g.x,g.y));al*=mix(.12,1.,w);n=normalize(n+vec3(0.,0.,0.));float wet=smoothstep(.45,.62,n2(p.xz*1.7));sp=mix(.3,1.6,wet);gl=70.;al*=1.-.6*wet;}al=mix(al,vec3(.16,.055,.018)*.5,smoothstep(.55,.8,n3(p*3.3+4.))*.7);}
  else if(m==1){al=vec3(.010,.012,.013)*(.6+.8*fi);sp=.75;gl=34.;n=normalize(n+.22*(vec3(n3(p*48.),n3(p*48.+9.),n3(p*48.+21.))-.5));}
  else if(m==2){al=vec3(.007,.009,.010);sp=1.5;gl=90.;}
  else if(m==3){al=vec3(.30,.32,.32);sp=2.;gl=80.;}else if(m==4){al=vec3(.22,.20,.16);sp=1.;gl=40.;}else{al=vec3(.10,.10,.09);sp=1.5;gl=60.;}
  // lights: cold tubes far behind, a turning amber lamp, the tracker from below
  vec3 l1=vec3(0.,2.1,-7.5)-p,l2=vec3(.55,2.05,-1.2)-p,l3=Cp+vec3(.1,-.42,-.25)-p;float a1=1./(1.+dot(l1,l1)*.045),a3=1./(.35+dot(l3,l3)*1.6);
  vec3 bd=vec3(cos(T*.0052),-.28,sin(T*.0052));float bm=pow(max(dot(normalize(-l2),normalize(bd)),0.),5.);float a2=1./(.35+dot(l2,l2)*.55);
  vec3 L=normalize(l1);c+=vec3(.42,.95,1.10)*2.2*a1*(al*max(dot(n,L),0.)+sp*.22*pow(max(dot(n,normalize(L+v)),0.),gl));
  L=normalize(l2);c+=vec3(1.,.40,.06)*(7.*bm+.35)*a2*(al*max(dot(n,L),0.)+sp*.16*pow(max(dot(n,normalize(L+v)),0.),gl));
  L=normalize(l3);c+=vec3(.12,1.,.50)*Lt.w*a3*(al*max(dot(n,L),0.)+sp*.12*pow(max(dot(n,normalize(L+v)),0.),gl));
  if(m>0){vec3 Lk=normalize(vec3(-.7,.5,.65)),Lr=normalize(vec3(.65,.75,-.55)),Lq=normalize(vec3(-.8,.35,-.6));float f=pow(1.-max(dot(n,v),0.),3.5);
   c+=vec3(.62,.95,1.05)*Strobe*(al*max(dot(n,Lk),0.)*2.+sp*.50*pow(max(dot(n,normalize(Lk+v)),0.),gl));c+=vec3(.5,.9,1.05)*(al*2.*max(dot(n,Lr),0.)+sp*.5*pow(max(dot(n,normalize(Lr+v)),0.),gl*.5))*.55;c+=vec3(.45,.85,1.)*f*(.12+.42*max(dot(n,Lq),0.));
   if(m==2||m==5){vec3 R1=reflect(rd,n);float s=smoothstep(.90,1.,sin(R1.z*5.+1.2))*smoothstep(.1,.6,R1.y);c+=vec3(.55,.9,1.)*s*.22;float dr=smoothstep(.62,.7,n3(p*vec3(55.,12.,55.)+vec3(0,T*.001,0)));c+=vec3(.3,.45,.48)*dr*f*.8;}}
  c=mix(c,haze*(1.+2.5*smoothstep(3.,15.,t)),1.-exp(-t*t*(m>0?.004:.0075)));
 }else c=haze*3.;
 // steam in the light
 float st=0.;for(int i=ZERO;i<5;i++){float k=(float(i)+.5+h2(gl_FragCoord.xy)*.8)/5.*min(t,9.);vec3 p=ro+rd*k;float n=n3(p*vec3(1.5,1.1,1.1)+vec3(0.,-T*.0011,T*.0004))*n3(p*3.7+vec3(0.,-T*.002,0.));float am=pow(max(dot(normalize(p-vec3(.55,2.05,-1.2)),normalize(vec3(cos(T*.0052),-.28,sin(T*.0052)))),0.),9.);c+=n*min(t,9.)/5.*(vec3(.012,.030,.036)*(.4+k*.16)+vec3(1.,.42,.08)*am*.30/(.5+dot(p-vec3(.55,2.05,-1.2),p-vec3(.55,2.05,-1.2))));st+=n;}
 O=vec4(film(c*1.35),1.);}`;
const G = await film3d({ hall: SRC });

/* ---------- the creature: folded in the pipes, then hanging, then in our face ---------- */
const POSE = {
    up: { ch: [0.1, 2.42, -2.5], be: [0.1, 2.4, -2.95], hp: [0.05, 2.36, -3.3], nk: [0.08, 2.33, -2.24], hd: [0.05, 2.28, -2.1], look: [0.0, -0.1, 1], a: [[0.34, 2.36, -2.45], [0.62, 2.3, -2.25], [0.78, 2.12, -2.02], [0.82, 1.98, -1.9], [-0.16, 2.36, -2.45], [-0.5, 2.32, -2.2], [-0.7, 2.14, -2.05], [-0.76, 2.0, -1.94]], l: [[0.2, 2.38, -3.3], [0.6, 2.2, -3.1], [0.8, 2.3, -3.5], [-0.1, 2.38, -3.3], [-0.55, 2.2, -3.1], [-0.75, 2.3, -3.5]], t: [[0.05, 2.36, -3.4], [0.1, 2.0, -3.6], [0.0, 1.75, -3.3]] },
    arm: { ch: [0.08, 2.22, -2.15], be: [0.08, 2.36, -2.6], hp: [0.05, 2.36, -3.0], nk: [0.05, 2.02, -1.9], hd: [0.03, 1.9, -1.78], look: [-0.15, -0.65, 1], a: [[0.3, 2.14, -2.05], [0.66, 1.98, -1.85], [0.6, 1.6, -1.6], [0.56, 1.43, -1.52], [-0.18, 2.14, -2.05], [-0.52, 1.86, -1.8], [-0.58, 1.46, -1.6], [-0.56, 1.3, -1.52]], l: [[0.2, 2.36, -3.0], [0.62, 2.16, -2.75], [0.82, 2.3, -3.2], [-0.1, 2.36, -3.0], [-0.58, 2.16, -2.75], [-0.8, 2.3, -3.2]], t: [[0.05, 2.36, -3.1], [0.35, 1.8, -3.2], [0.1, 1.35, -2.8]] },
    hang: { ch: [0.02, 1.86, -1.75], be: [0.06, 2.16, -2.0], hp: [0.06, 2.4, -2.3], nk: [0.0, 1.66, -1.56], hd: [0.0, 1.55, -1.45], look: [0.0, -0.18, 1], a: [[0.25, 1.84, -1.66], [0.55, 1.6, -1.6], [0.5, 1.22, -1.35], [0.47, 1.06, -1.24], [-0.21, 1.84, -1.66], [-0.52, 1.64, -1.55], [-0.6, 1.26, -1.35], [-0.55, 1.1, -1.22]], l: [[0.2, 2.38, -2.35], [0.6, 2.1, -2.2], [0.85, 2.3, -2.6], [-0.1, 2.38, -2.35], [-0.55, 2.1, -2.2], [-0.8, 2.3, -2.6]], t: [[0.06, 2.4, -2.45], [-0.55, 1.95, -2.5], [-0.5, 1.3, -2.1]] },
    face: { ch: [0.03, 1.76, -1.25], be: [0.06, 2.1, -1.6], hp: [0.06, 2.38, -1.95], nk: [0.0, 1.62, -0.98], hd: [0.0, 1.53, -0.86], look: [0.62, -0.10, 1], a: [[0.27, 1.76, -1.14], [0.62, 1.6, -1.0], [0.62, 1.32, -0.66], [0.56, 1.22, -0.52], [-0.23, 1.76, -1.14], [-0.6, 1.62, -1.0], [-0.66, 1.4, -0.62], [-0.6, 1.34, -0.46]], l: [[0.2, 2.36, -2.0], [0.6, 2.1, -1.9], [0.85, 2.3, -2.3], [-0.1, 2.36, -2.0], [-0.55, 2.1, -1.9], [-0.8, 2.3, -2.3]], t: [[0.06, 2.4, -2.1], [0.7, 1.9, -2.1], [0.62, 1.2, -1.7]] },
};
const flat = (p) => [...p.ch, ...p.be, ...p.hp, ...p.nk, ...p.a.flat(), ...p.l.flat(), ...p.hd, ...p.look, ...p.t.flat()];
const KEYS = [[0, flat(POSE.up)], [760, flat(POSE.up)], [1250, flat(POSE.arm)], [1750, flat(POSE.hang)], [2020, flat(POSE.hang)], [HIT, flat(POSE.face), ease.in3], [3900, flat(POSE.face)]];
function creature(t) {
    const v = keys(t, KEYS), at = (i) => [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]], s = Math.sin(t * 0.004), P = new Float32Array(81), put = (i, p) => P.set(p, i * 3);
    for (let i = 0; i < 18; i++) { const p = at(i); if (i > 3 && i < 12) { p[0] += 0.008 * Math.sin(t * 0.006 + i); p[1] += 0.008 * Math.sin(t * 0.005 + i * 2); } put(i, p); }
    const z = norm([v[57] + 0.10 * Math.sin(t * 0.0023), v[58] + 0.03 * s, v[59]]), x = norm([z[2], 0, -z[0]]), y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    const ch = at(0), be = at(1); [[-0.09, 0.14], [0.09, 0.14], [-0.07, 0.06], [0.07, 0.06]].forEach(([a, b], i) => put(18 + i, [lerp(ch[0], be[0], i > 1 ? 0.35 : 0.05) + a, lerp(ch[1], be[1], i > 1 ? 0.35 : 0.05) + b, lerp(ch[2], be[2], i > 1 ? 0.35 : 0.05) - 0.08]));
    put(22, [lerp(ch[0], be[0], 0.2), lerp(ch[1], be[1], 0.2), lerp(ch[2], be[2], 0.2)]);
    for (let i = 0; i < 3; i++) { const p = [v[60 + i * 3], v[61 + i * 3], v[62 + i * 3]]; p[0] += 0.07 * i * Math.sin(t * 0.0045 + i); put(23 + i, p); }
    put(26, at(18)); return { P, Hd: [...x, ...y, ...z], hd: at(18) };
}

export default {
    id: "film-alien", dur: 3900, hit: HIT, hold: 60, prepare: () => G.prepare(),
    draw(S, t) {
        const { ctx } = S, after = t - HIT, k = creature(t), jaw = keys(t, [[1500, 0.05], [1950, 0.45], [HIT, 1, ease.in2], [2700, 0.55], [3300, 0.75], [3900, 0.4]]), inn = keys(t, [[HIT - 60, 0], [HIT + 70, 1, ease.out3], [HIT + 420, 0.85], [HIT + 900, 0.05]]);
        const b = beeps(t), jolt = after >= 0 ? Math.exp(-after / 120) : 0;
        const cam = camera([keys(t, [[0, 0.25], [1100, 0.1], [3900, -0.06]]) + 0.012 * Math.sin(t * 0.0031) + 0.03 * jolt * Math.sin(t * 0.09), 1.42 + 0.014 * Math.sin(t * 0.0052) - 0.06 * jolt, keys(t, [[0, 1.5], [1300, 0.75], [HIT, 0.02], [HIT + 160, 0.30, ease.out3], [3900, 0.16]])], keys(t, [[0, [0, 1.42, -4]], [750, [0, 1.5, -4]], [1150, [0.02, 1.95, -2.2]], [1750, [0, 1.62, -1.6]], [HIT, [0, 1.47, -0.9]], [3900, [-0.01, 1.45, -0.9]]]), keys(t, [[0, 1.5], [1750, 1.6], [HIT, 1.95], [3900, 2.05]]), 0.05 * Math.sin(t * 0.0017) + 0.05 * jolt);
        const strobe = keys(t, [[900, 0], [1300, 0.35], [2000, 0.5], [HIT, 1.5, ease.in2], [HIT + 500, 0.95], [3900, 0.75]]);
        if (!G.put(S, ctx, "hall", { ...cam.vals, P: k.P, Hd: k.Hd, Jaw: jaw, Inn: inn, Strobe: strobe, Lt: [0, 0, 0, 0.55 + 0.9 * b.k] }, { max: 0.62e6 })) plain(S, "#03100f", "#010303");
        this.drool(S, t, cam, k);
        this.tracker(S, t, b, after);
        S.bloom(0.75);
        this.title(S, t, after);
        S.flash(after >= 0 ? 0.16 * Math.exp(-after / 55) : 0, "#cff4ff"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.075;
    },
    /** Threads of slime from the jaw. */
    drool(S, t, cam, k) {
        if (t < 1650) return; const c = S.ctx, a = seg(t, 1650, 1900);
        for (let i = 0; i < 6; i++) { const m = [0, 1, 2].map((n) => k.hd[n] + k.Hd[n] * (i - 2.5) * 0.013 + k.Hd[3 + n] * -0.12 + k.Hd[6 + n] * (0.13 - 0.01 * Math.abs(i - 2.5))), p = cam.toScreen(m), L = (34 + 120 * hash(i + 3) * (0.6 + 0.4 * Math.sin(t * 0.002 + i * 2))) / Math.max(0.6, p[2]); const g = c.createLinearGradient(0, p[1], 0, p[1] + L); g.addColorStop(0, "rgba(190,230,235,0.05)"); g.addColorStop(0.8, `rgba(190,235,240,${0.4 * a})`); g.addColorStop(1, `rgba(240,255,255,${0.9 * a})`); c.strokeStyle = g; c.lineWidth = 2.2 / Math.max(0.6, p[2]); c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(p[0] + 4 * Math.sin(t * 0.004 + i), p[1] + L); c.stroke(); c.fillStyle = `rgba(235,255,255,${0.8 * a})`; c.beginPath(); c.ellipse(p[0] + 4 * Math.sin(t * 0.004 + i), p[1] + L, 2.6, 4.6, 0, 0, TAU); c.fill(); }
    },
    /** The motion tracker in our hand: green fan, distance, one blip that comes nearer. */
    tracker(S, t, b, after) {
        const up = seg(t, 60, 420, ease.out3) * (1 - seg(after, 20, 420, ease.in2)); if (up <= 0) return;
        const w = 520, h = 420, body = S.bake("tracker", w, h, paintTracker), scr = [0, -24];
        for (const [c, glow] of [[S.ctx, 0], [S.g, 1]]) {
            c.save(); c.translate(-S.hw * 0.46 + 6 * Math.sin(t * 0.0031), 262 + 480 * (1 - up) + 7 * Math.sin(t * 0.0052)); c.rotate(-0.06 + 0.012 * Math.sin(t * 0.003)); c.scale(1.1, 1.1);
            if (!glow) { c.drawImage(body, -w / 2, -h / 2, w, h); } else { c.save(); c.globalCompositeOperation = "destination-out"; c.fillStyle = "#000"; c.fillRect(-215, -190, 430, 380); c.restore(); }
            c.save(); c.beginPath(); c.roundRect(scr[0] - 168, scr[1] - 118, 336, 224, 18); c.clip(); const ox = 0, oy = 92;
            const G1 = "#35ff9a"; c.strokeStyle = rgba(G1, glow ? 0.5 : 0.75); c.lineWidth = 2; for (let r = 1; r <= 4; r++) { c.beginPath(); c.arc(ox, oy, r * 46, Math.PI * 1.12, Math.PI * 1.88); c.stroke(); } for (let i = 0; i <= 6; i++) { const a = Math.PI * (1.12 + (0.76 * i) / 6); c.globalAlpha = 0.5; c.beginPath(); c.moveTo(ox + Math.cos(a) * 20, oy + Math.sin(a) * 20); c.lineTo(ox + Math.cos(a) * 190, oy + Math.sin(a) * 190); c.stroke(); } c.globalAlpha = 1;
            const sw = 20 + 180 * b.u; const g = c.createRadialGradient(ox, oy, Math.max(0, sw - 70), ox, oy, sw + 2); g.addColorStop(0, rgba(G1, 0)); g.addColorStop(0.95, rgba(G1, 0.5 * (1 - b.u * 0.6))); g.addColorStop(1, rgba(G1, 0)); c.fillStyle = g; c.beginPath(); c.moveTo(ox, oy); c.arc(ox, oy, sw + 2, Math.PI * 1.12, Math.PI * 1.88); c.fill();
            const R = lerp(14, 172, clamp(b.dist / 11)), a = Math.PI * (1.5 + 0.16 * Math.sin(t * 0.0012 + 1)), x = ox + Math.cos(a) * R, y = oy + Math.sin(a) * R; for (let i = 0; i < 3; i++) S.puff(c, x + (hash(i + Math.floor(t / 300)) - 0.5) * 22, y + (hash(i + 5 + Math.floor(t / 300)) - 0.5) * 14, 20 + 14 * b.k, "#d8ffe9", 0.35 + 0.65 * b.k);
            c.fillStyle = rgba("#c9ffe2", 0.95); c.font = "700 34px Consolas, 'DejaVu Sans Mono', monospace"; c.textAlign = "right"; c.textBaseline = "alphabetic"; c.fillText(b.dist.toFixed(2), 158, -82); c.font = "700 15px Consolas, 'DejaVu Sans Mono', monospace"; c.textAlign = "left"; c.fillText("MOTION", -156, -94); c.fillText("M", 144, -62); c.restore();
            c.restore();
        }
    },
    /** The title builds itself out of single strokes, far apart, in a thin cold light. */
    title(S, t, after) {
        const a = seg(after, 420, 700); if (a <= 0) return; const { ctx, g } = S, out = 1 - seg(t, 3660, 3860), L = S.title(104, 4.6), Y = 290;
        band(S, Y, 190, 0.86 * a * out, "0,3,4");
        if (!L) { for (const c of [ctx, g]) { c.save(); c.translate(0, Y); c.globalAlpha = a * out; S.word(c, { size: 104, w: 10, col: "#e6fbff" }); c.restore(); } S.bloom(0.5); return; }
        const parts = []; L.glyphs.forEach((gl, i) => gl.lines.forEach((l) => { for (let j = 1; j < l.length; j++) parts.push([l[j - 1], l[j], i]); }));
        for (const c of [ctx, g]) {
            c.save(); c.translate(0, Y); c.lineCap = "butt"; c.lineWidth = c === g ? 12 : 8.5;
            parts.forEach(([p, q], i) => { const vert = Math.abs(q[0] - p[0]) < 1, t0 = 430 + (vert ? 0 : 330) + 460 * hash(i + 2), k = seg(after, t0, t0 + 260); if (k <= 0) return; c.strokeStyle = rgba(c === g ? "#59d8e8" : "#e9fcff", k * out * (c === g ? 0.55 : 1)); const ex = 3.6 / (Math.hypot(q[0] - p[0], q[1] - p[1]) || 1); c.beginPath(); c.moveTo(p[0] - (q[0] - p[0]) * ex, p[1] - (q[1] - p[1]) * ex); c.lineTo(q[0] + (q[0] - p[0]) * ex, q[1] + (q[1] - p[1]) * ex); c.stroke(); });
            c.restore();
        }
        S.bloom(0.6);
    },
};
/** The tracker's clock: faster and nearer. k = light of the last beep, u = the running ring. */
const BEEP = [180, 720, 1180, 1520, 1780, 1960, 2080];
function beeps(t) {
    let i = -1; while (i + 1 < BEEP.length && BEEP[i + 1] <= t) i++;
    const s = i < 0 ? 999 : t - BEEP[i], n = i < 0 ? 400 : (BEEP[i + 1] ?? HIT + 200) - BEEP[i];
    return { k: Math.exp(-s / 130), u: clamp(s / n), dist: [9.8, 8.31, 6.04, 4.22, 2.57, 1.36, 0.62, 0.31][i + 1] };
}
function paintTracker(c) {
    const rr = (x, y, w, h, r, f) => { c.fillStyle = f; c.beginPath(); c.roundRect(x, y, w, h, r); c.fill(); }, lg = (a, b, y0, y1) => { const g = c.createLinearGradient(0, y0, 0, y1); g.addColorStop(0, a); g.addColorStop(1, b); return g; };
    rr(-60, 90, 120, 130, 14, lg("#1b1f1e", "#050606", 90, 200)); rr(-214, -184, 428, 318, 30, lg("#4b534e", "#141716", -184, 134)); rr(-206, -177, 412, 303, 25, lg("#2c322f", "#0d0f0f", -177, 126)); rr(-184, -158, 368, 254, 24, "#050707"); rr(-172, -146, 344, 232, 20, lg("#03150d", "#010805", -146, 86));
    c.strokeStyle = "rgba(160,190,180,0.35)"; c.lineWidth = 2; c.beginPath(); c.roundRect(-184, -158, 368, 254, 24); c.stroke();
    for (const [x, y] of [[-196, -166], [196, -166], [-196, 114], [196, 114]]) { c.fillStyle = "#0a0c0b"; c.beginPath(); c.arc(x, y, 7, 0, TAU); c.fill(); c.strokeStyle = "#7c8882"; c.lineWidth = 1.4; c.beginPath(); c.moveTo(x - 4, y - 3); c.lineTo(x + 4, y + 3); c.stroke(); }
    for (let i = 0; i < 6; i++) rr(-150 + i * 34, 102, 24, 12, 3, i === 4 ? "#b7341c" : "#59625d"); rr(80, 100, 74, 17, 3, "#c79a1e"); c.fillStyle = "#16120a"; c.font = "700 11px Arial, sans-serif"; c.textAlign = "center"; c.fillText("M-314", 117, 113);
    for (let i = 0; i < 70; i++) { c.strokeStyle = `rgba(190,205,198,${0.12 * hash(i)})`; c.lineWidth = 1; const x = (hash(i + 3) - 0.5) * 400, y = hash(i + 7) > 0.5 ? -172 + hash(i) * 10 : 98 + hash(i) * 26; c.beginPath(); c.moveTo(x, y); c.lineTo(x + 18 * hash(i + 9), y + 5 * (hash(i + 5) - 0.5)); c.stroke(); }
}
