/** Everything Everywhere All at Once: the black bagel pulls the world in, until one googly eye answers it. */
import { HEAD, LIGHT, blend, camera, cast, film3d, perform, pose } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { plain, putWord, wordPic } from "./named_kit.mjs";
import { LADY, figure } from "./wild_kit.mjs";

const HIT = 1800;
const SRC = `${HEAD}
#define BODIES 3
${figure(`${LADY}
vec2 headFor(vec3 p,float kind){
 vec2 r=lady(p,1.);vec3 a=vec3(abs(p.x),p.yz);float an=atan(p.x,p.z+.02),w=.010*sin(T*.006+p.y*22.); // a loose bob, a little wild
 float st=.0030*sin(an*19.+p.y*26.+2.*sin(p.y*33.))*smoothstep(.10,-.03,p.y)+.0009*sin(an*80.-p.y*30.);
 float h=ell(p-vec3(0,.046,-.022),vec3(.084,.093,.104));h=smax(h,-ell(p-vec3(.006,-.018,.108),vec3(.062,.108,.074)),.010);
 h=smin(h,ell(p-vec3(w,-.045,-.052),vec3(.098,.105,.060)),.045);
 h=smin(h,ell(p-vec3(.049,.084,.042),vec3(.040,.034,.040)),.020);h=smin(h,ell(p-vec3(-.044,.086,.044),vec3(.043,.033,.038)),.020);
 vec3 q=a-vec3(.084+.10*max(0.,-p.y)*(p.x>0.?1.:.6)+w*.5,-.036,.016);h=smin(h,ell(q,vec3(.020,.098,.044)),.030);
 h=smax(h,-(p.y+.142+.012*sin(an*9.)),.012);
 put(r,h+st,5.);return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){
 float v=tr-.019-.007*sqrt(abs(sin(c.y*40.)))*smoothstep(.0,.03,abs(c.x)); // an open quilted vest over the shirt
 float far=min(min(length(p-J[k*16+1])-.15,length(p-J[k*16+4])-.15),min(cap(p,J[k*16+1],J[k*16+2],.08,.07),cap(p,J[k*16+4],J[k*16+5],.08,.07)));v=smax(v,-far,.012);v=smax(v,abs(c.y+.13)-.33,.01);v=smax(v,abs(c.x)-.180,.012);if(c.z>0.)v=smax(v,-(abs(c.x)-.034-.040*smoothstep(-.25,.15,c.y)-.07*smoothstep(-.2,-.45,c.y)),.01);put(r,v,9.);
 vec3 n=c-vec3(0,.200,-.004);float g=length(vec2(n.x,n.z*1.08)),cl=max(abs(g-.064-.35*max(-n.y,0.))-.005,abs(n.y)-.026);cl=max(cl,.010-abs(n.x)-(n.z<0.?1.:0.));put(r,cl*.8,1.);
 if(k>0)r.x=max(r.x,max(.105-abs(c.x),-.34-c.y));}
`).replace("mix(vec3(.142,.21,.104),vec3(.120,.2,.092),f)", "vec3(.146,.21,.112)").replace("vec3(.064,.066,.053)),.060)", "vec3(.066,.066,.050)),.090)").replace("vec3(.172,.145,.134),f)", "vec3(.180,.150,.140),f)")}${LIGHT}
uniform float Wh,Eg;uniform vec3 Bc;uniform vec4 Pu; // Wh: colour of all worlds, Eg: the hole is an eye
vec3 hue(float h){return .5+.5*cos(6.2832*(h+vec3(0.,.33,.67)));}
float tor(vec3 p){float a=atan(p.y,p.x);float r=.40+.035*sin(a*3.+.6)+.02*sin(a*7.+2.);float d=length(vec2(length(p.xy)-.94,p.z*1.12))-r;return d;}
float crust(vec3 p){float a=atan(p.y,p.x),b=atan(p.z*1.12,length(p.xy)-.94);vec2 q=vec2(a*5.,b*2.4);float s=0.;
 for(int l=ZERO;l<2;l++){vec2 g=q*(l==0?1.6:3.1)+float(l)*7.,i=floor(g),f=fract(g)-.5;float h=h2(i+float(l)*31.);f+=(vec2(h,h2(i+9.))-.5)*.5;float t=h*6.28;f=mat2(cos(t),sin(t),-sin(t),cos(t))*f;float e=length(f*vec2(1.,l==0?2.1:1.));s=max(s,smoothstep(l==0?.40:.30,.05,e)*step(.25,h)*(l==0?1.:.6));}
 return s*.030+.034*n3(p*5.)+.003*n3(p*34.);}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c;
 vec3 cc=ro+rd*((Bc.z-ro.z)/rd.z)-Bc;float rr=length(cc.xy),an=atan(cc.y,cc.x);
 // the white hall: long drapes that run into the hole
 float sw=an+.9/(rr+.35)*(1.-Wh)+T*.00035;float fold=sin(sw*26.+2.*sin(sw*5.)),f2=sin(sw*71.+1.);
 vec3 hall=mix(vec3(.27,.285,.34),vec3(.66,.66,.69),.5+.5*fold)*(.93+.07*f2);hall*=mix(1.05,.28,smoothstep(1.2,4.2,rr))*mix(.50,1.,smoothstep(1.05,2.1,rr));
 float gy=(-.0-ro.y)/rd.y;vec3 gp=ro+rd*gy;
 // all worlds at once: rings and rays of colour
 float rg=log(rr+.05)*1.5+T*.0011;vec3 k1=hue(floor(sw*12./6.2832*2.)/24.*3.+floor(rg*2.)*.17);float ck=mod(floor(sw*12./6.2832*2.)+floor(rg*2.),2.);vec3 wild=mix(k1,hue(rg*.21+.1),.35+.3*ck);wild=pow(clamp(wild,0.,1.),vec3(2.6))*(1.25-.10*rr)+.008;{vec2 tl=abs(fract(vec2(sw*12./6.2832*2.,rg*2.))-.5);float ed=max(tl.x,tl.y);wild*=.10+1.05*smoothstep(.50,.455,ed);wild*=.72+.50*fract(rg*2.);wild*=mix(.42,1.25,smoothstep(1.0,3.0,rr));wild+=vec3(1.,.82,.55)*exp(-abs(rr-1.15)*3.2)*.22;}
 float ry=pow(.5+.5*sin(an*18.-T*.0012+1.5*sin(an*5.)),6.);wild+=vec3(1.,.92,.80)*ry*.16*exp(-rr*.5);
 c=mix(hall,wild,Wh);
 float lift=exp(-rr*rr*.55);c=mix(c,vec3(.86,.83,.78),lift*(1.-Wh)*.28);
 // the floor
 if(gy>0.&&rd.y<0.&&gp.z>Bc.z-6.&&Wh<.99){float d=length(gp-ro);vec3 fl=vec3(.62,.63,.67)*(.6+.5*exp(-abs(gp.x)*.6))*smoothstep(14.,3.,d);c=mix(c,mix(fl,c,Wh),smoothstep(.0,.25,-rd.y)*.85);}
 // the bagel
 vec3 o=ro-Bc;float t=1e3,b=dot(o,rd),dd=b*b-dot(o,o)+1.96;if(dd>0.){dd=sqrt(dd);float q=-b-dd,e=-b+dd;float cs=cos(T*.0006),sn=sin(T*.0006);mat2 R2=mat2(cs,sn,-sn,cs);
  for(int i=ZERO;i<44;i++){vec3 p=o+rd*q;p.xz=mat2(.97,.24*cos(T*.001),-.24*cos(T*.001),.97)*p.xz;p.xy=R2*p.xy;float d=tor(p)-crust(p);if(d<.004){t=q;break;}q+=d*.72;if(q>e)break;}
  if(t<900.){vec3 p=o+rd*t;p.xz=mat2(.97,.24*cos(T*.001),-.24*cos(T*.001),.97)*p.xz;p.xy=R2*p.xy;vec3 n=vec3(0);for(int i=ZERO;i<4;i++){vec3 s=.5773*(2.*vec3((((i+3)>>1)&1),((i>>1)&1),(i&1))-1.);n+=s*(tor(p+s*.006)-crust(p+s*.006));}n=normalize(n);vec3 w=n;w.xy=w.xy*R2;
   float s=crust(p);vec3 al=mix(vec3(.004,.004,.006),vec3(.10,.095,.09),smoothstep(.030,.052,s));vec3 v=-rd;
   vec3 toC=normalize(vec3(-normalize(cc.xy)*.9,.2));float in1=max(dot(w,toC),0.);vec3 Lc=mix(vec3(1.,.97,.92),vec3(1.),Wh);
   c=al*(.5+.8*max(dot(w,normalize(vec3(-.5,.8,.6))),0.));c+=Lc*(pow(max(dot(w,normalize(toC+v)),0.),22.)*.9+.10*in1);c+=vec3(.75,.85,1.)*pow(max(dot(w,normalize(normalize(vec3(-.4,.9,.5))+v)),0.),40.)*.8;c+=mix(vec3(.55,.6,.7),hue(an*.16+.2),Wh)*pow(1.-max(dot(w,v),0.),3.)*.55;}}
 // the hole: light, later a white eye with a loose pupil
 if(t>900.&&rr<.9){float l=smoothstep(.75,.15,rr);c=mix(c,vec3(.92,.88,.80),l*(1.-Eg));float sp=.5+.5*sin(an*9.+14.*log(rr+.02)+T*.012);c-=vec3(.46,.45,.42)*sp*smoothstep(.75,.45,rr)*smoothstep(.08,.35,rr)*(1.-Eg);
  float ha=an+T*.00045,hr=pow(.5+.5*cos(ha*16.),5.)+.6*pow(.5+.5*cos(ha*32.+1.),9.);vec3 eye=mix(vec3(2.6,2.2,1.5),vec3(.95,.16,.03),smoothstep(.0,.62,rr));eye*=.50+1.1*hr*smoothstep(.10,.40,rr)+.6*smoothstep(.30,.05,rr);eye+=vec3(2.2,1.5,.7)*(exp(-abs(rr-.46)*90.)+.5*exp(-abs(rr-.40)*140.)); // a halo of light
  c=mix(c,eye,Eg);}
 Hit H=trace(ro,rd,30.,vec3(0),0.,vec3(0),0.);
 if(H.t<30.){vec3 p=ro+rd*H.t,n=H.n,v=-rd;float m=H.m;vec3 hp=(p-J[H.k*16+15])*B[H.k*7+2],cc1=(p-J[H.k*16+13])*B[H.k*7+1];vec3 al;float sp=.15,gl=20.;
  if(m<1.5){vec2 q=vec2(cc1.x*14.,cc1.y*11.)*3.4;float w=length(p-J[H.k*16+2]);if(min(length(p-J[H.k*16+2]),length(p-J[H.k*16+5]))<.5)q=vec2(dot(p,vec3(17.,13.,9.)),dot(p,vec3(-9.,17.,15.)));vec2 i=floor(q),f=fract(q)-.5;float an2=atan(f.y,f.x)+h2(i)*6.;float fl=smoothstep(.03,-.03,length(f)-.22-.10*cos(an2*5.));al=mix(vec3(.17,.008,.016),mix(vec3(.62,.16,.14),vec3(.58,.36,.10),step(.5,h2(i+3.))),fl)*(.8+.35*n3(p*vec3(16.,30.,16.)));if((p-J[H.k*16+12]).y<-.02)al=vec3(.03,.032,.05);}
  else if(m<2.5){al=ladyPaint(hp,vec3(.60,.385,.265),vec3(.035,.025,.02),vec3(.42,.15,.13),.28);float w=smoothstep(.0016,.0004,abs(hp.y+.034+.9*(abs(hp.x)-.026)))*step(.020,abs(hp.x))*step(abs(hp.x),.036)*step(.03,hp.z);al*=1.-.30*w;al*=1.-.25*smoothstep(.0014,.0004,abs(length(vec2(abs(hp.x)-.0315,(hp.y-.004)*1.25))-.0185))*step(hp.y,-.002)*step(.03,hp.z);sp=.18;}
  else if(m<5.9){float s1=n3(vec3(hp.x*230.,hp.y*7.,hp.z*230.));al=mix(vec3(.010,.009,.009),vec3(.050,.042,.038),s1);al=mix(al,vec3(.42,.41,.42),.75*smoothstep(.72,.86,n3(vec3(hp.x*95.+4.,hp.y*3.,hp.z*95.))));sp=.45;n=normalize(n+.35*vec3(s1-.5,0.,s1-.5));}
  else if(m<9.5&&m>8.5){al=vec3(.052,.070,.088)*(.8+.4*n3(p*vec3(14.,30.,14.)));n=normalize(n+.35*(vec3(n3(p*vec3(18.,34.,18.)),n3(p*vec3(18.,34.,18.)+9.),n3(p*vec3(18.,34.,18.)+21.))-.5));sp=.22;gl=14.;}
  else if(m<6.5)al=vec3(.05);
  else{al=eyePaint(hp,vec3(.05,.028,.018),0.);sp=1.;gl=110.;}
  vec3 Lh=normalize(vec3(Bc.x,Bc.y,Bc.z)-p);vec3 rimc=mix(vec3(1.,.98,.94),hue(an*.16)*1.3+.2,Wh);
  c=lit(al,sp,gl,n,v,normalize(vec3(-.55,.55,.75)),mix(vec3(1.75,1.70,1.62),vec3(2.0,1.8,1.75),Wh));c+=al*mix(vec3(.42,.44,.5),vec3(.55,.40,.60),Wh)*H.a*(.7+.3*n.y);c+=lit(al,sp,gl,n,v,normalize(vec3(.8,.1,.4)),mix(vec3(.3,.34,.45),vec3(1.2,.35,1.1),Wh));
  c+=rimc*(m>4.5&&m<6.?.35:1.)*(pow(1.-max(dot(n,v),0.),3.)*.9*max(dot(n,Lh)+.35,0.));}
 O=vec4(film(c*.95),1.);}`;
const G = await film3d({ bagel: SRC });

const FOOT = { fL: [0.15, 0.09, 0.05], fR: [-0.15, 0.09, 0] };
const CALM = [
    [0, { yaw: 0, hip: [0, 0.96, 0], chest: [0, 0.04, 0], head: [0.1, 0.18, 0.04], hL: [0.3, 0.82, 0.1], hR: [-0.3, 0.82, 0.1], ...FOOT }],
    [900, { yaw: 0, hip: [0, 0.95, 0], chest: [0.05, 0.06, 0], head: [0, 0.1, -0.02], hL: [0.36, 0.9, 0.16], hR: [-0.36, 0.9, 0.14], ...FOOT }],
    [1500, { yaw: 0, hip: [0, 0.93, 0], chest: [0, 0.14, 0], head: [0, 0.16, 0], hL: [0.06, 1.2, 0.30], hR: [-0.06, 1.2, 0.30], eL: [0.8, -1, 0], eR: [-0.8, -1, 0], nL: [-1, 0, 0], nR: [1, 0, 0], dL: [0.55, 1.3, -0.1], dR: [-0.55, 1.3, -0.1], curl: [0, 0], ...FOOT }],
    [HIT, { yaw: 0, hip: [0, 0.9, 0], chest: [0, 0.08, 0], head: [0, 0.04, 0], hL: [0.024, 1.26, 0.28], hR: [-0.024, 1.26, 0.28], eL: [0.8, -1, 0], eR: [-0.8, -1, 0], nL: [-1, 0, 0], nR: [1, 0, 0], dL: [0.55, 1.3, -0.1], dR: [-0.55, 1.3, -0.1], curl: [0, 0], ...FOOT }],
];
const open = (hL, hR, curl, nL = [0, 0.1, 1], nR = [0, 0.1, 1]) => ({ yaw: 0, hip: [0, 0.92, 0], chest: [0, 0.02, 0], head: [0, 0.02, 0], hL, hR, eL: [0.9, -0.8, -0.2], eR: [-0.9, -0.8, -0.2], nL, nR, curl, ...FOOT });
const ARMS = [
    { ...open([0.024, 1.27, 0.27], [-0.024, 1.27, 0.27], [0, 0], [-1, 0, 0], [1, 0, 0]), eL: [0.8, -1, 0], eR: [-0.8, -1, 0], dL: [0.55, 1.3, -0.1], dR: [-0.55, 1.3, -0.1] },
    { ...open([0.43, 1.74, 0.02], [-0.43, 1.74, 0.02], [0.12, 0.12]), at: [0, 0.03, -0.07], chest: [0, -0.04, 0], eL: [1, -0.45, 0.1], eR: [-1, -0.45, 0.1] },
    { ...open([0.57, 1.27, 0.14], [-0.57, 1.27, 0.14], [0.55, 0.55], [0, 0.9, 0.5], [0, 0.9, 0.5]), at: [0, -0.06, -0.10], chest: [0, 0, 0], eL: [0.5, -1, 0], eR: [-0.5, -1, 0] },
];

/** One craft-shop eye: cap, shadow, loose pupil. */
function googly(S, c, x, y, r, px, py, a = 1) {
    if (r < 0.5) return;
    const d = S.bake("eyeD", 200, 200, (q) => { const g = q.createRadialGradient(-22, -26, 10, 0, 0, 92); g.addColorStop(0, "#ffffff"); g.addColorStop(0.72, "#f1f2f6"); g.addColorStop(1, "#a9adba"); q.fillStyle = "rgba(0,0,0,0.35)"; q.beginPath(); q.arc(4, 7, 92, 0, TAU); q.fill(); q.fillStyle = g; q.beginPath(); q.arc(0, 0, 90, 0, TAU); q.fill(); q.strokeStyle = "rgba(40,44,60,0.75)"; q.lineWidth = 4; q.stroke(); });
    const g = S.bake("eyeG", 200, 200, (q) => { q.strokeStyle = "rgba(255,255,255,0.85)"; q.lineWidth = 9; q.lineCap = "round"; q.beginPath(); q.arc(0, 0, 72, Math.PI * 1.08, Math.PI * 1.42); q.stroke(); q.beginPath(); q.arc(0, 0, 72, Math.PI * 1.5, Math.PI * 1.55); q.stroke(); });
    const k = r / 90, l = Math.hypot(px, py), m = l > 1 ? 1 / l : 1; c.globalAlpha = a; c.drawImage(d, x - 100 * k, y - 100 * k, 200 * k, 200 * k);
    c.fillStyle = "#060608"; c.beginPath(); c.arc(x + px * m * r * 0.40, y + py * m * r * 0.40, r * 0.52, 0, TAU); c.fill(); c.drawImage(g, x - 100 * k, y - 100 * k, 200 * k, 200 * k); c.globalAlpha = 1;
}
/** A loose pupil after a knock at time 0 (seconds): swings and settles at the bottom. */
const loose = (s, i) => { const a = Math.PI / 2 + (hash(i) - 0.5) * 5.5 * Math.exp(-s * 1.9) * Math.cos(s * (9 + 5 * hash(i + 4)) + i); return [Math.cos(a) * 0.98, Math.sin(a) * 0.98]; };

export default {
    id: "film-everything-bagel", dur: 4250, hit: HIT, hold: 70, prepare: () => G.prepare(),
    word: (S) => wordPic(S, "bagel", { font: "900 $px 'Arial Rounded MT Bold', 'Arial Black', 'Segoe UI Black', 'DejaVu Sans', Arial, sans-serif", size: 168, sx: 0.92, gap: 6, max: 0.84, face: [[0, "#ffffff"], [1, "#ffffff"]], edge: [[0, "#0b0a10"], [1, "#0b0a10"]], edgeW: 11, join: "round", deep: [0, 12, 8], side: ["#0b0a10", "#0b0a10"] }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, s = after / 1000, wh = seg(after, 0, 260, ease.out3), eg = seg(after, 30, 200, ease.out2);
        const b = after < 0 ? pose(perform(t, CALM), 31, 0, 0.02) : null, fan = seg(after, 0, 420, ease.outBack), base = { ...perform(HIT, CALM) };
        const list = b ? [b, pose({ at: [0, -90, 0] }, 31), pose({ at: [0, -90, 0] }, 31)] : ARMS.map((a) => pose(blend(base, a, fan), 31, 0, 0.02));
        const P = keys(t, [[0, [0.3, 1.9, 2.1]], [900, [0.12, 1.45, 3.1], ease.inOut], [HIT - 60, [0, 1.46, 2.3], ease.in2], [HIT + 160, [0, 1.38, 2.95], ease.out3], [4250, [0, 1.42, 2.7], ease.out2]]), A = keys(t, [[0, [0, 1.92, -1.5]], [900, [0, 1.5, 0]], [HIT, [0, 1.44, 0]], [4250, [0, 1.40, 0]]]);
        const cam = camera(P, A, keys(t, [[0, 1.7], [900, 2.1], [HIT, 2.1]]), 0.06 * Math.sin(t * 0.0016) * (after < 0 ? 1 : Math.exp(-s * 2)) + 0.05 * Math.exp(-Math.max(0, s) * 6) * (after >= 0 ? 1 : 0));
        const BC = [0, 1.72, -1.5], pu = loose(Math.max(0, s), 2.7), puR = 0.27;
        if (!G.put(S, ctx, "bagel", { ...cam.vals, ...cast(...list), Wh: wh, Eg: eg, Bc: BC, Pu: [pu[0] * 0.24, -pu[1] * 0.24, puR * lerp(1.8, 1, eg), 0] }, { max: 0.9e6 })) plain(S, "#e9e9ee", "#8d8d99");
        const hole = cam.toScreen(BC); this.paper(S, t, hole, cam);
        if (after < 0) { const k = seg(t, 200, 1500); S.puff(g, hole[0], hole[1], 380, "#fff6e6", 0.10 + 0.16 * k); S.bloom(0.8); }
        if (after >= 0) {
            const hd = list[0].joint(15), f = cam.toScreen([hd[0], hd[1] + 0.058, hd[2] + 0.1]), r = (0.043 / f[2]) * cam.vals.F * 500, pop = seg(after, -10, 170, ease.outBack);
            this.eyes(S, after, f); const q = loose(s, 9); googly(S, ctx, f[0], f[1], r * lerp(5, 1, clamp(pop)), q[0], q[1], clamp(after / 40 + 0.2));
        }
        this.title(S, t, after);
        S.flash(after >= 0 ? 0.28 * Math.exp(-after / 60) : 0, "#fff8ff"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.035;
    },
    /** Receipts, forms and small things spiral into the hole; after the hit they fly out again as confetti. */
    paper(S, t, hole) {
        const c = S.ctx, after = t - HIT;
        for (let i = 0; i < 64; i++) {
            const h = hash(i + 1), L = 900 + 700 * hash(i + 7), u = ((t + h * L) % L) / L, out = after > 0 ? ease.out3(clamp(after / 900)) : 0, R0 = S.hw * (0.9 + 0.5 * hash(i + 3));
            const k = after > 0 ? lerp((1 - u) ** 1.6, 1.5, out) : (1 - u) ** 1.6, R = 18 + R0 * k, a = h * TAU + 2.4 * (1 - k) + t * 0.0006, x = hole[0] + Math.cos(a) * R, y = hole[1] + Math.sin(a) * R * 0.82 + (after > 0 ? 420 * (after / 1000) ** 2 : 0), z = 0.12 + 1.15 * k; if (Math.abs(y) > 560 || Math.abs(x) > S.hw + 60) continue;
            if (Math.hypot((x - 0) / 170, (y - 60) / 330) < 1) continue;                            // not over her
            const fl = Math.cos(t * 0.008 * (0.6 + h) + i), w = 34 * z, hh = (i % 3 ? 48 : 92) * z; c.save(); c.translate(x, y); c.rotate(a + t * 0.003 * (h - 0.5) * 4); c.transform(1, 0.25 * fl, 0, 0.25 + 0.75 * Math.abs(fl), 0, 0); c.globalAlpha = clamp(u * 6) * (after > 0 ? 1 - clamp((after - 900) / 600) : 1);
            const sh = 0.72 + 0.28 * fl, col = after > 0 ? ["#ff3b7a", "#ffd21f", "#22d3ff", "#7cff5a", "#b45cff", "#ffffff"][i % 6] : i % 9 === 0 ? "#f3a6bd" : i % 7 === 0 ? "#cfe6ff" : "#ffffff"; c.fillStyle = col; c.fillRect(-w / 2, -hh / 2, w, hh); c.fillStyle = `rgba(20,24,44,${0.35 * (1 - sh) + 0.04})`; c.fillRect(-w / 2, -hh / 2, w, hh);
            if (after <= 0 && z > 0.35) { c.fillStyle = "rgba(60,64,84,0.6)"; for (let l = 0; l < 6; l++) c.fillRect(-w * 0.36, -hh * 0.38 + (l * hh * 0.76) / 6, w * (0.3 + 0.42 * hash(i * 7 + l)), Math.max(1, hh * 0.035)); } c.restore();
        }
    },
    eyes(S, after, f) {
        for (let i = 0; i < 52; i++) {
            const t0 = 60 + 620 * hash(i + 11) ** 1.4, k = seg(after, t0, t0 + 200, ease.outBack); if (k <= 0) continue;
            const x = (hash(i + 2) - 0.5) * 2 * (S.hw - 30), y = (hash(i + 5) - 0.5) * 820, r = 14 + 58 * hash(i + 8) ** 2.4; if (Math.hypot(x - f[0], (y - f[1] - 60) * 0.8) < 330 + r || (y > 130 && Math.abs(x) < S.hw * 0.88)) continue;
            const s = (after - t0) / 1000, p = loose(s, i); googly(S, S.ctx, x, y, r * k, p[0], p[1]);
        }
    },
    title(S, t, after) {
        const { ctx } = S, T = this.word(S), out = 1 - seg(t, 4050, 4240); if (after < 480) return;

        T.L.list.forEach((l, i) => { // each letter comes from its own world
            const k = seg(after, 480 + i * 45, 760 + i * 45, ease.outBack); if (k <= 0) return; const a = (l.x - 8 + T.w / 2) / T.w, b = (l.x + l.w + 8 + T.w / 2) / T.w, y = 240 + (1 - k) * 260 * (i % 2 ? 1 : -1) * 0.6 + 5 * Math.sin(t * 0.004 + i), cx = l.x + l.w / 2, rot = (hash(i + 3) - 0.5) * 0.12 * k + (1 - k) * (i % 2 ? 1 : -1);
            ctx.save(); ctx.globalAlpha = clamp(k * 1.6) * out; ctx.translate(cx, y); ctx.rotate(rot); ctx.scale(clamp(k, 0.01, 2), clamp(k, 0.01, 2)); ctx.translate(-cx, 0); putWord(ctx, T, 0, 0, a, b); if (/[O0DQP]/.test(l.ch)) { const p = loose((after - 620 - i * 45) / 1000, i + 30), o = /[O0Q]/.test(l.ch), r = T.L.size * (o ? 0.30 : l.ch === "P" ? 0.165 : 0.2); googly(S, ctx, cx - (l.ch === "D" ? l.w * 0.03 : 0), T.L.size * (l.ch === "P" ? -0.16 : -0.035), r, p[0], p[1], out); } ctx.restore();
        });

    },
};
