/** Avengers: Endgame: one man with a shield, alone in the dust. Then the portals open behind him, and the title comes back from dust. */
import { BODY, HEAD, LIGHT, camera, cast, film3d, perform, pose } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { band, plain, wordPic } from "./named_kit.mjs";

const HIT = 2300, NP = 7;
// place of each portal: x, height of the middle, z, radius, and when it opens
const DOORS = [[-4.6, 2.5, -9, 2.6, 700], [4.9, 2.6, -10, 2.7, 1010], [0.2, 4.1, -16, 4.6, 1230], [-11.5, 3.2, -17, 3.5, 1400], [11.8, 3.3, -18, 3.7, 1520], [-5.6, 9.6, -24, 3.2, 1660], [7.2, 10.2, -25, 3.4, 1760]];
const FIELD = `${HEAD}
#define HERO
#define BODIES 1
${BODY}${LIGHT}
uniform vec4 Dr[${NP}]; uniform float Op[${NP}]; uniform float Bt;
const vec3 OR=vec3(1.,.50,.13);
float gh(vec2 p){float r=length(p);return (.55*fbm(p*.35+3.)+.16*fbm(p*1.7)-.36)*smoothstep(.5,3.5,r)-.02+.03*fbm(p*5.);}
float rub(vec3 p){vec2 i=floor(p.xz/1.7);float d=1e3;for(int k=ZERO;k<4;k++){vec2 c=i+vec2(k&1,k>>1)-step(fract(p.xz/1.7),vec2(.5));vec2 h=vec2(h2(c),h2(c+17.));vec2 o=(c+.5+.6*(h-.5))*1.7;if(h.x<.42||length(o)<1.5||o.y>1.6)continue;vec3 q=p-vec3(o.x,gh(o)+.02,o.y);float a=h.y*6.3,b=h.x*2.-1.;q.xz=mat2(cos(a),-sin(a),sin(a),cos(a))*q.xz;q.xy=mat2(cos(b),-sin(b),sin(b),cos(b))*q.xy;float s=.10+.35*h.y*h.y;d=min(d,box(q,vec3(s*1.5,s*.45,s*.8),.02));}return d;}
float map(vec3 p){return min((p.y-gh(p.xz))*.7,p.y<1.1?rub(p)*.8:1e3);}
vec3 dust(vec3 d){vec2 q=d.xy/max(-d.z,.15);float f=fbm(q*1.6+vec2(T*.00003,0.)),g=fbm(q*4.+f*2.);vec3 c=mix(vec3(.035,.038,.055),vec3(.16,.135,.155),smoothstep(.3,.8,f+.25*g-.25*q.y));c+=vec3(.30,.16,.10)*smoothstep(.55,-.05,abs(q.y-.02))*.5;
 for(int i=ZERO;i<3;i++){float k=float(i);vec2 u=vec2(q.x*(3.+k*1.5)+k*4.1,q.y);float id=floor(u.x),w=fract(u.x);float h=.06+.26*h1(id+k*31.)*step(.35,h1(id+7.*k))+.03*step(.5,n2(vec2(u.x*9.,id)))+.05*(w-.5)*(h1(id+3.)-.5);if(q.y<h*(1.-.22*k))c=mix(c,mix(vec3(.10,.085,.095),vec3(.030,.028,.036),k*.45),.75);}
 return c;}
float man2(vec2 q,float id){float T1=T*.006+id*9.;float w=sin(T1);q.y-=.02*abs(w);float d=length(q-vec2(0,.92))-.068;vec2 a=q-vec2(0,.48),b=vec2(0,.32);float h=clamp(dot(a,b)/dot(b,b),0.,1.);d=min(d,length(a-b*h)-mix(.07,.115,h));
 for(float s=-1.;s<2.;s+=2.){vec2 f=vec2(s*(.05+.10*w*s),.0),e=q-vec2(s*.05,.5);vec2 v=f-vec2(s*.05,.5);h=clamp(dot(e,v)/dot(v,v),0.,1.);d=min(d,length(e-v*h)-mix(.052,.03,h));e=q-vec2(s*.13,.8);v=vec2(s*.09,-.30+.1*w*s);h=clamp(dot(e,v)/dot(v,v),0.,1.);d=min(d,length(e-v*h)-.04);}
 float ty=mod(id+floor(h1(id)*3.),5.);if(ty<1.5){float x=abs(q.x-.23)-.012;d=min(d,max(x,abs(q.y-.75)-.62));}else if(ty>3.5){d=min(d,max(abs(q.x)-.10-.22*(.85-q.y),abs(q.y-.42)-.42));}
 return d;}
vec3 inside(vec2 q,float k,float R0){ // another place behind the door; q in metres from its middle
 float g=-.55*R0;vec2 u=q/R0;vec3 a,b,m;int w=int(mod(k,4.));if(w==0){a=vec3(1.5,.72,.25);b=vec3(.35,.42,.75);m=vec3(.50,.24,.10);}else if(w==1){a=vec3(1.05,1.02,.9);b=vec3(.16,.42,.85);m=vec3(.15,.30,.24);}else if(w==2){a=vec3(1.7,1.0,.5);b=vec3(.55,.30,.42);m=vec3(.45,.20,.13);}else{a=vec3(.75,1.15,1.2);b=vec3(.10,.22,.5);m=vec3(.12,.22,.30);}
 vec3 c=mix(a,b,smoothstep(-.5,.95,u.y))*1.25;c+=a*1.7*exp(-length(u-vec2(.25,.12))*3.4);c=mix(c,vec3(1.15),.4*smoothstep(.5,.75,fbm(u*vec2(2.,5.)+k*3.)));
 float hl=-.28+.45*fbm(u.xx*1.8+k*5.)-.05*abs(sin(u.x*9.));if(u.y<hl)c=mix(m*1.1,a*.6,smoothstep(hl-.5,hl,u.y)*.6);if(q.y<g)c=m*(.5+.7*fbm(q*3.));
 for(int r=ZERO;r<3;r++){float f=float(r),s=.62+.36*f;vec2 p=(q-vec2(sin(k*5.+f)*.3,g-.16*f-.1))/s;p.x+=f*.37;float id=floor(p.x/.44);vec2 z=vec2(fract(p.x/.44)*.44-.22,p.y/(.9+.2*h1(id+f*7.+k)));float d=man2(z,id+f*13.+k*41.);c=mix(c,mix(m*.55,vec3(.015,.012,.018),f*.45+.1),smoothstep(.02,-.01,d));}
 return c;}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c;float t=.3;bool hit=false;for(int i=ZERO;i<84;i++){float d=map(ro+rd*t);if(d<.0012*t){hit=true;break;}t+=d;if(t>60.)break;}if(!hit)t=60.;
 Hit b=trace(ro,rd,t,vec3(0),0.,vec3(0),0.);vec3 p,n;
 if(b.t<t){t=b.t;p=ro+rd*t;n=b.n;vec3 cc=(p-J[13])*B[1],hp=(p-J[15])*B[2],al;float sp=.14,gl=14.,m=b.m;
  if(m<1.5||m>11.5){al=vec3(.028,.058,.135);vec2 s=vec2(cc.x*62.+.5*mod(floor(cc.y*70.),2.),cc.y*70.);float sc=length(fract(s)-vec2(.5,.75));if(m<1.5&&cc.y>-.06&&cc.y<.17){al*=.6+.7*smoothstep(.62,.35,sc);n=normalize(n+B[1]*vec3((fract(s.x)-.5)*.35,-.25*(fract(s.y)-.5),0.));}
   if(m<1.5&&cc.z>.0){vec2 z=cc.xy-vec2(0,.065);float a=atan(z.x,z.y),r=length(z);float k=6.28318/5.;a=mod(a+k*.5,k)-k*.5;vec2 u=r*vec2(cos(a),abs(sin(a)));float st=dot(u-vec2(.062,0.),normalize(vec2(.36,.95)));if(st<0.&&r<.07){al=vec3(.62,.64,.68);sp=.6;}}
   if(m<1.5&&cc.y<-.06&&cc.y>-.31&&abs(cc.x)<.2){float s1=step(.5,fract(cc.x*13.+.25));al=mix(vec3(.46,.46,.48),vec3(.30,.016,.022),s1);}
   if(m>11.5&&abs(hp.y-.062)<.026&&hp.z>.03){vec2 z=vec2(abs(hp.x),hp.y-.062);float A=abs(z.x-.011*(1.-z.y/.026))-.0045;A=min(A,max(abs(z.y+.004)-.0035,z.x-.012));if(A<0.&&z.x<.028)al=vec3(.7);}}
  else if(m<2.5){al=vec3(.47,.285,.205)*(.85+.25*n3(hp*90.));al*=1.-.35*smoothstep(.5,.65,n3(hp*40.+3.));sp=.3;gl=24.;}else if(m<5.9)al=vec3(.10,.06,.03);
  else if(m<6.5){al=vec3(.17,.028,.022)*(.7+.5*n3(p*40.));sp=.35;gl=26.;}
  else if(m<7.5){vec3 g=(p-J[2])*B[3]-vec3(0,-.10,-.085);float r=length(g.xy),a=atan(g.x,g.y);bool fr=g.z<.07+r*.2;vec3 rr=vec3(.40,.014,.02),w=vec3(.60,.61,.64);al=r>.285?rr:r>.205?w:r>.128?rr:vec3(.018,.055,.20);if(r<.128){float k=6.28318/5.;float q=mod(a+k*.5,k)-k*.5;vec2 u=r*vec2(cos(q),abs(sin(q)));if(dot(u-vec2(.115,0.),normalize(vec2(.36,.95)))<0.)al=vec3(.72,.73,.76);}
   float sr=n2(vec2(a*26.,r*9.))*n2(vec2(a*4.+r*30.,r*60.));al*=.72+.45*n2(vec2(r*300.,a*2.));al=mix(al,vec3(.33),step(.60,sr)*.8);if(dot(n,B[3]*vec3(0,0,1.))>.3)al=vec3(.12,.11,.10);sp=1.5;gl=38.;}
  else{al=vec3(.16,.085,.04);sp=.4;gl=24.;}
  al*=.62+.55*fbm(p.xy*6.+p.z*5.); // dust of the battle
  float a=b.a;vec3 v=-rd;c=lit(al,sp,gl,n,v,normalize(vec3(-.55,.6,.7)),vec3(.66,.75,.95)*1.9)+lit(al,sp,gl,n,v,normalize(vec3(.8,.15,.45)),vec3(.9,.55,.4)*.5);float on=0.;
  for(int i=ZERO;i<${NP};i++){vec3 L=Dr[i].xyz-p;L.y*=.6;float o=Op[i]*Dr[i].w*.28;on+=o;L=normalize(L);c+=lit(al,sp,gl,n,v,L,vec3(1.,.62,.28)*o*2.1);c+=o*OR*.55*pow(1.-max(dot(n,v),0.),3.)*max(dot(n,L)+.45,0.);}
  c=c*a+al*a*vec3(.14,.15,.20);}
 else{
  if(hit){p=ro+rd*t;n=vec3(0);for(int i=ZERO;i<4;i++){vec3 s=.5773*(2.*vec3(((i+3)>>1)&1,(i>>1)&1,i&1)-1.);n+=s*map(p+s*(.004+.002*t));}n=normalize(n);vec3 al=vec3(.085,.074,.070)*(.45+.9*fbm(p.xz*3.+p.y*4.));al*=.8+.4*n2(p.xz*40.);
   c=al*(vec3(.50,.58,.80)*1.1*max(dot(n,normalize(vec3(-.55,.6,.5))),0.)+.16);
   for(int i=ZERO;i<${NP};i++){vec3 L=Dr[i].xyz+vec3(0,-.3*Dr[i].w,.4)-p;float d2=dot(L,L);L/=sqrt(d2);c+=Op[i]*vec3(1.,.60,.25)*Dr[i].w*Dr[i].w*2.6/(1.5+d2)*(al*max(dot(n,L)*.8+.2,0.)+.016*pow(max(dot(n,normalize(L-rd)),0.),9.));}
   float fs=0.;for(int a=ZERO;a<2;a++){vec3 ft=J[8+a*3];fs=max(fs,exp(-dot((p-ft).xz,(p-ft).xz)*14.));}c*=1.-.7*fs;
   vec2 eq=p.xz*9.;float em=step(.95,h2(floor(eq)))*smoothstep(.16,.04,length(fract(eq)-.5))*step(.45,n2(p.xz*2.))*1.6;c+=OR*em*.5;}
  else c=dust(rd);
  c=mix(c,vec3(.115,.085,.090)+vec3(.10,.05,.02)*Op[2],(1.-exp(-max(t-4.,0.)*.028))*step(t,59.));
 }
 int top=${NP - 1};for(int i=ZERO;i<${NP};i++){if(Op[i]<=.001)continue;float tt=(Dr[i].z-ro.z)/rd.z;if(tt>0.&&tt<t&&length((ro+rd*tt).xy-Dr[i].xy)/Dr[i].w<Op[i]-.06){top=i;break;}} // what stands behind an open door needs no work
 for(int i=top;i>=0;i--){vec4 D=Dr[i];if(Op[i]<=.001)continue;float tt=(D.z-ro.z)/rd.z;if(tt<0.||tt>t)continue;vec2 q=(ro+rd*tt).xy-D.xy;float R0=D.w*Op[i],k=float(i),r=length(q),a=atan(q.y,q.x),s=(r-R0)/D.w;if(s>.6)continue;
  float T1=T*.004;float f=fbm(vec2(a*5.+T1*1.7+k*9.,s*5.-T1*.3))+.5*n2(vec2(a*22.+T1*6.,s*8.+k));
  if(r<R0)c=mix(c,pow(inside(q,k,D.w),vec3(1.25))*(.40+.12*Op[i]+.16*Bt),smoothstep(.0,-.05,s));
  float rim=exp(-abs(s)*44.)*2.3+exp(-abs(s)*11.)*.45*f;float sp=smoothstep(.70,1.15,f*.75+.5*n2(vec2(a*70.-T1*9.,s*20.)))*exp(-max(s,0.)*8.)*smoothstep(-.10,.02,s)*2.2;
  c+=(vec3(1.,.46,.10)*(rim+sp)+vec3(1.,.85,.5)*exp(-abs(s)*80.)*2.2)*min(1.,Op[i]*3.)+OR*exp(-max(s,0.)*2.6)*.07*smoothstep(.6,.25,s)*Op[i];}
 float ds=fbm(uv*2.2+vec2(T*.00022,-T*.00008));float da=smoothstep(.5,.85,ds)*smoothstep(.5,-1.,uv.y)*.30;if(b.t<60.)da*=.35;c=mix(c,vec3(.23,.16,.13)*(.7+Op[0]*.5),da);
 O=vec4(film(c*c*(1.28/(c+.20))),1);}`;
const G = await film3d({ field: FIELD });

const STAND_ = { fL: [0.2, 0.09, 0.16], fR: [-0.2, 0.09, -0.14], tL: [0.35, 0], tR: [-0.45, 0], curl: [0.9, 0.85] };
const CAP = [
    [0, { yaw: 0.35, hip: [0, 0.93, 0], hipT: [0, 0.12, 0], chest: [0.05, 0.36, 0.05], head: [-0.1, 0.5, 0.05], hL: [0.36, 0.86, 0.2], hR: [-0.32, 0.8, 0.14], eL: [1, -0.1, -0.5], eR: [-0.8, -0.1, -1], nL: [-0.75, 0.1, -0.7], nR: [1, 0, 0], ...STAND_ }],
    [900, { yaw: 0.35, hip: [0, 0.94, 0], hipT: [0, 0.08, 0], chest: [0.02, 0.22, 0.03], head: [-0.1, 0.24, 0.02], hL: [0.3, 1.0, 0.28], hR: [-0.32, 0.84, 0.16], eL: [1, -0.1, -0.5], eR: [-0.8, -0.1, -1], nL: [-0.6, 0.05, -0.8], nR: [1, 0, 0], ...STAND_ }],
    [1500, { yaw: 0.3, hip: [0, 0.96, 0], chest: [0.1, 0.04, 0], head: [0.5, -0.08, 0.04], hL: [0.3, 1.05, 0.3], hR: [-0.34, 0.86, 0.12], eL: [1, -0.1, -0.5], eR: [-0.8, -0.1, -1], nL: [-0.5, 0, -0.9], nR: [1, 0, 0], ...STAND_ }],
    [2000, { yaw: 0.22, hip: [0, 0.95, 0], chest: [0.1, 0.06, 0], head: [-0.2, 0.08, 0], hL: [0.26, 1.05, 0.34], hR: [-0.36, 0.92, 0.06], eL: [1, -0.1, -0.4], eR: [-0.8, 0.1, -1], nL: [-0.4, 0, -1], nR: [1, 0, 0], ...STAND_ }],
    [HIT + 60, { yaw: 0.15, hip: [0, 0.88, 0.03], hipT: [0, 0.12, 0], chest: [0.1, 0.16, 0], head: [-0.2, -0.06, 0], hL: [0.24, 1.14, 0.42], hR: [-0.44, 0.98, -0.02], eL: [1, -0.2, -0.3], eR: [-0.8, 0.1, -1], nL: [-0.25, 0, -1], nR: [1, 0, 0], fL: [0.24, 0.09, 0.3], fR: [-0.26, 0.09, -0.28], tL: [0.3, 0], tR: [-0.6, 0], curl: [0.95, 1] }],
    [4300, { yaw: 0.12, hip: [0, 0.89, 0.02], hipT: [0, 0.1, 0], chest: [0.08, 0.12, 0], head: [-0.16, -0.02, 0], hL: [0.25, 1.12, 0.4], hR: [-0.42, 0.95, 0], eL: [1, -0.2, -0.3], eR: [-0.8, 0.1, -1], nL: [-0.28, 0, -1], nR: [1, 0, 0], fL: [0.24, 0.09, 0.3], fR: [-0.26, 0.09, -0.28], tL: [0.3, 0], tR: [-0.6, 0], curl: [0.95, 1] }],
];
/** Small flyers that leave the high doors: jets and caped ones. */
const FLY = [[5, 60, 0], [6, 130, 2], [5, 300, 2], [6, 420, 0], [2, 180, 0], [6, 620, 0]];

export default {
    id: "film-portals", dur: 4300, hit: HIT, hold: 90, prepare: () => G.prepare(),
    /** The title, painted on the first frame (still see-through then), so no later frame waits for it. */
    word: (S) => wordPic(S, "end", { font: "800 $px 'Segoe UI', 'Helvetica Neue', 'Montserrat', 'IBM Plex Sans', Arial, sans-serif", size: 158, sx: 1.06, gap: 12, max: 0.84, face: [[0, "#ffffff"], [0.34, "#cfd3e6"], [0.5, "#7b6fa8"], [0.56, "#b9a9e0"], [1, "#4b3a7a"]], edge: [[0, "#f3efff"], [1, "#2a1c4c"]], edgeW: 1.8, deep: [0, 6, 7], side: ["#3a2a66", "#0c0718"], wear: 0.1 }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, beat = after >= 0 ? Math.exp(-after / 150) : 0, p = pose(perform(t, CAP), 3, 2);
        const P = keys(t, [[0, [0.55, 0.75, 3.1]], [800, [0.35, 0.8, 3.6]], [HIT, [0, 0.8, 4.5], ease.inOut], [4300, [-0.4, 0.95, 5.0], ease.out2]]), A = keys(t, [[0, [0.0, 1.42, 0]], [800, [0, 1.36, 0]], [HIT, [0, 1.42, 0]], [4300, [0, 1.28, 0]]]);
        const cam = camera([P[0] + beat * 0.05 * Math.sin(t * 0.11), P[1] + beat * 0.04 * Math.sin(t * 0.17), P[2]], A, keys(t, [[0, 3.3], [800, 2.7], [HIT, 1.95], [4300, 2.0]]), keys(t, [[0, 0.035], [HIT, -0.01], [4300, 0.01]]));
        const op = DOORS.map((d) => seg(t, d[4], d[4] + 620, (k) => 1 - (1 - k) ** 3 * Math.cos(k * 5))), Dr = DOORS.flatMap((d) => d.slice(0, 4));
        if (!G.put(S, ctx, "field", { ...cam.vals, ...cast(p), Dr, Op: op, Bt: beat }, { max: 0.78e6 })) plain(S, "#1c1a24", "#5a3a26");
        const mh = cam.toScreen(p.joint(15)), mf = cam.toScreen(p.joint(8)), me = [(mh[0] + mf[0]) / 2, (mh[1] + mf[1]) / 2, (mf[1] - mh[1]) * 0.42, (mf[1] - mh[1]) * 0.68];
        for (const [i, d] of DOORS.entries()) {               // sparks thrown off the turning rims
            const o = op[i]; if (o <= 0.01) continue; const c = cam.toScreen(d.slice(0, 3)); if (c[2] < 1) continue; const e = cam.toScreen([d[0] + d[3] * o, d[1], d[2]]), R = Math.hypot(e[0] - c[0], e[1] - c[1]), young = 1 - 0.55 * seg(t, d[4], d[4] + 1200);
            for (const k of [ctx, g]) { k.save(); k.globalCompositeOperation = "lighter"; k.lineCap = "round"; for (let j = 0; j < 44 * S.I; j++) { const h = hash(i * 91 + j), L = 260 + 420 * hash(j + i * 7), q = ((t + h * 900) % L) / L, n = Math.floor((t + h * 900) / L), a = (hash(j * 3.1 + n * 17 + i) * TAU + t * 0.0016), v = R * (0.15 + 0.6 * hash(j + n)) * young, r0 = R + v * q, tw = 1.1 * q, x = c[0] + Math.cos(a + tw) * r0, y = c[1] + Math.sin(a + tw) * r0 + 90 * q * q; k.globalAlpha = (1 - q) * Math.min(1, o * 2) * (i < 3 ? 1 : 0.6); k.strokeStyle = j % 3 ? "#ff9a36" : "#ffe3a0"; k.lineWidth = (k === g ? 3 : 1.7) * (i < 3 ? 1 : 0.6); if (Math.hypot((x - me[0]) / me[2], (y - me[1]) / me[3]) < 1) continue; const l = 10 + 26 * (1 - q); k.beginPath(); k.moveTo(x, y); k.lineTo(x - Math.cos(a + tw + 1.2) * l, y - Math.sin(a + tw + 1.2) * l); k.stroke(); } k.restore(); }
        }
        if (after > 0) for (const [i, f] of FLY.entries()) {
            const s = after - f[1]; if (s < 0) continue; const d = DOORS[f[0]], k = s / 1900, q = cam.toScreen([d[0] * (1 - k * 0.2) + (i % 2 ? 1 : -1) * k * (5 + i), d[1] + 1.6 * Math.sin(k * 3) + i * 0.3 - k, d[2] + k * 20]); if (q[2] < 2 || k > 1) continue; const z = 560 / q[2], dir = i % 2 ? 1 : -1;
            ctx.save(); ctx.globalAlpha = clamp(s / 120) * clamp((1 - k) * 4); ctx.translate(q[0], q[1]); ctx.scale(dir * z * 0.018, z * 0.018); ctx.fillStyle = "#14101a"; ctx.strokeStyle = "rgba(255,190,110,.8)"; ctx.lineWidth = 1.4;
            ctx.beginPath(); ctx.ellipse(34, -6, 5, 5.5, 0, 0, TAU); ctx.moveTo(30, -10); ctx.quadraticCurveTo(0, -12, -14, -4); ctx.lineTo(-62, 4); ctx.lineTo(-62, 9); ctx.lineTo(-12, 9); ctx.quadraticCurveTo(10, 10, 30, 2); ctx.closePath(); ctx.fill(); ctx.stroke();
            if (f[2] === 2) { ctx.fillStyle = "#5a1014"; ctx.beginPath(); ctx.moveTo(26, -9); ctx.bezierCurveTo(-10, -30, -50, -14 + 6 * Math.sin(t * 0.02), -92, -24 + 10 * Math.sin(t * 0.017)); ctx.lineTo(-84, 2); ctx.quadraticCurveTo(-20, 4, 20, -2); ctx.fill(); } ctx.restore();
            if (f[2] === 0) for (const c of [ctx, g]) { c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = clamp(s / 120) * clamp((1 - k) * 4); S.puff(c, q[0] - dir * z * 1.3, q[1], z * 0.7, "#ffb45a", 1); S.puff(c, q[0] - dir * z * 3, q[1] - z * 0.1, z * 3, "#ff8a30", 0.5, z * 0.25); c.restore(); }
        }
        for (let i = 0; i < 70 * S.I; i++) { const d = 0.4 + hash(i + 2), x = ((hash(i) * 1.2 * S.w + t * 0.09 * d) % (S.w * 1.2)) - S.hw * 1.2, y = 500 - ((t * 0.04 * d + hash(i + 5) * 1000) % 1000); S.puff(ctx, x, y, 1.5 + 4 * hash(i + 8) ** 2 * d, t > 800 && i % 2 ? "#ffa552" : "#a59a96", 0.55); }
        if (beat > 0.02) { const c = cam.toScreen(DOORS[2].slice(0, 3)); S.puff(g, c[0], c[1], 900, "#ff9a40", beat * 0.22); }
        S.bloom(0.6);
        if (after > 250) this.title(S, t, after);
        S.flash(0.13 * beat, "#ffb868"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.04;
    },
    /** Dust that remembers the letters: small pieces fly in from the right and settle. */
    title(S, t, after) {
        const { ctx, g } = S, Y = 284, out = seg(t, 4010, 4270, ease.in2);
        const T = this.word(S);
        band(S, Y, 190, 0.78 * seg(after, 250, 800) * (1 - out), "8,6,14");
        const { pic, w, h } = T, nx = 76, ny = 15, cw = pic.width / nx, ch = pic.height / ny; let solid = 0;
        for (let i = 0; i < nx; i++) {
            const t0 = 230 + (1 - i / nx) * 330, all = seg(after, t0 + 200, t0 + 560) >= 1 && out <= 0; if (all) { solid++; ctx.drawImage(pic, i * cw, 0, cw, pic.height, -w / 2 + (i * w) / nx, Y - h / 2, w / nx + 0.4, h); continue; }
            for (let j = 1; j < ny - 1; j++) {
                const n = i * ny + j, k = seg(after, t0 + 200 * hash(n), t0 + 320 + 240 * hash(n + 3), ease.out3), o = clamp(out * 2.2 - (1 - i / nx) * 1.0 - 0.2 * hash(n + 9)), q = (1 - k) + o; if (k <= 0 || o >= 1) continue;
                const a = hash(n + 5) * 5, x = -w / 2 + ((i + 0.5) * w) / nx + q * (170 + 330 * hash(n + 1)) * (o > 0 ? -0.8 : 1), y = Y - h / 2 + ((j + 0.5) * h) / ny - q * (60 + 240 * hash(n + 2)) + 34 * Math.sin(q * 5 + a), z = 1 - 0.65 * Math.min(1, q);
                ctx.globalAlpha = Math.min(1, (1 - q) * 1.7 + 0.12) * (1 - o); if (ctx.globalAlpha <= 0.01) continue; ctx.save(); ctx.translate(x, y); ctx.rotate(q * (a - 2.5)); ctx.drawImage(pic, i * cw, j * ch, cw, ch, (-w / nx / 2) * z, (-h / ny / 2) * z, (w / nx) * z + 0.4, (h / ny) * z + 0.4); ctx.restore();
            }
        }
        ctx.globalAlpha = 1;
        g.globalCompositeOperation = "lighter"; for (let i = 0; i < 160 * S.I; i++) { const u = hash(i + 70), t0 = 250 + (1 - u) * 560, k = seg(after, t0, t0 + 620, ease.out2); if (k <= 0 || k >= 1) continue; const x = -w / 2 + u * w + (1 - k) * (260 + 400 * hash(i + 1)), y = Y + (hash(i + 3) - 0.5) * h * 0.5 - (1 - k) * 220 * hash(i + 4) + 30 * Math.sin(k * 6 + i); S.puff(ctx, x, y, 2 + 4 * hash(i + 6), i % 3 ? "#b9a6ff" : "#ffc27a", 0.9 * Math.sin(Math.PI * k)); S.puff(g, x, y, 7, "#9a82ff", 0.5 * Math.sin(Math.PI * k)); }
        const sh = seg(after, 1000, 1500); if (solid && sh > 0 && sh < 1) S.puff(ctx, lerp(-w / 2, w / 2, sh), Y, 130, "#ffffff", 0.35 * Math.sin(Math.PI * sh), 60);
        S.bloom(0.6);
    },
};
