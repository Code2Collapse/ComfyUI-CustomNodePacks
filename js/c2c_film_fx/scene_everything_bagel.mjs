/** Everything Everywhere All at Once: the black bagel pulls the world in, until one googly eye answers it. */
import { HEAD, LIGHT, blend, camera, cast, film3d, perform, pose } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { plain, putWord, wordPic } from "./named_kit.mjs";
import { figure } from "./wild_kit.mjs";

const HIT = 1800;
const SRC = `${HEAD}
#define BODIES 3
${figure(`
vec2 headFor(vec3 p,float kind){
 vec2 r=headOf(p,3.);vec3 a=vec3(abs(p.x),p.yz);put(r,smin(r.x+.004,cap(a,vec3(.013,.034,.091),vec3(.046,.037,.073),.0038,.0022),.004),5.2);
 float an=atan(p.x,p.z+.02),st=.0012*sin(an*44.+p.y*12.+3.*sin(p.y*9.))+.0006*sin(an*121.-p.y*21.);
 float h=ell(p-vec3(0,.046,-.022),vec3(.087,.093,.104));h=smax(h,-ell(p-vec3(0,-.022,.107),vec3(.063,.112,.079)),.018);
 float w=.014*sin(T*.011+p.y*30.);h=smin(h,ell(p-vec3(w,-.055,-.062),vec3(.093,.125,.055)),.05);
 h=smin(h,cap(a,vec3(.012,.132,.035),vec3(.074,.055,.056),.013,.016),.022);h=smin(h,cap(a,vec3(.074,.055,.056),vec3(.092+w*.6,-.085,.020),.016,.010),.018);
 put(r,h+st,5.);return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){
 float ky=clamp((.10-q.y)/.30,0.,1.);float v=tr-.016-.006*abs(sin(c.y*46.))*smoothstep(.0,.03,abs(c.x)); // quilted vest
 float far=min(min(length(p-J[k*16+1])-.15,length(p-J[k*16+4])-.15),min(cap(p,J[k*16+1],J[k*16+2],.08,.07),cap(p,J[k*16+4],J[k*16+5],.08,.07)));v=smax(v,-far,.012);v=smax(v,abs(c.y+.10)-.31,.01);if(c.z>0.)v=smax(v,-(abs(c.x)-.026-.16*max(0.,c.y-.02)),.01);put(r,v,9.);}
`)}${LIGHT}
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
 vec3 hall=mix(vec3(.60,.62,.68),vec3(.93,.93,.95),.5+.5*fold)*(.93+.07*f2);hall*=mix(1.05,.28,smoothstep(1.2,4.2,rr))*mix(.50,1.,smoothstep(1.05,2.1,rr));
 float gy=(-.0-ro.y)/rd.y;vec3 gp=ro+rd*gy;
 // all worlds at once: rings and rays of colour
 float rg=log(rr+.05)*1.5+T*.0011;vec3 k1=hue(floor(sw*12./6.2832*2.)/24.*3.+floor(rg*2.)*.17);float ck=mod(floor(sw*12./6.2832*2.)+floor(rg*2.),2.);vec3 wild=mix(k1,hue(rg*.21+.1),.35+.3*ck);wild=pow(wild,vec3(1.5))*(1.05-.12*rr)+.04;wild*=.85+.15*smoothstep(.0,.06,abs(fract(rg*2.)-.5));
 c=mix(hall,wild,Wh);
 float lift=exp(-rr*rr*.55);c=mix(c,vec3(1.02,1.0,.97),lift*(1.-Wh)*.35);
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
 if(t>900.&&rr<.9){float l=smoothstep(.75,.15,rr);c=mix(c,vec3(1.25,1.22,1.15),l*(1.-Eg));float sp=.5+.5*sin(an*9.+14.*log(rr+.02)+T*.012);c-=vec3(.30)*sp*smoothstep(.75,.45,rr)*smoothstep(.08,.35,rr)*(1.-Eg);
  vec2 pq=cc.xy-Pu.xy;float pu=smoothstep(Pu.z+.008,Pu.z-.008,length(pq));vec3 eye=mix(vec3(.96,.96,.98)*(1.-.25*smoothstep(.25,.62,rr)),vec3(.006),pu);eye+=vec3(1.)*smoothstep(.075,.06,length(pq-vec2(-.10,.12)*Pu.z*3.))*pu;eye+=.9*smoothstep(.10,.0,abs(length(cc.xy-vec2(.02,-.03))-.43))*smoothstep(.2,.45,dot(normalize(cc.xy),vec2(-.6,.8))-.4)*.5;c=mix(c,eye,Eg);}
 Hit H=trace(ro,rd,30.,vec3(0),0.,vec3(0),0.);
 if(H.t<30.){vec3 p=ro+rd*H.t,n=H.n,v=-rd;float m=H.m;vec3 hp=(p-J[H.k*16+15])*B[H.k*7+2],cc1=(p-J[H.k*16+13])*B[H.k*7+1];vec3 al;float sp=.15,gl=20.;
  if(m<1.5){vec2 q=vec2(atan(cc1.x,cc1.z)*3.+cc1.x*9.,cc1.y*11.)*1.6;float w=length(p-J[H.k*16+2]);if(min(length(p-J[H.k*16+2]),length(p-J[H.k*16+5]))<.5)q=vec2(dot(p,vec3(9.,7.,5.)),dot(p,vec3(-5.,9.,8.)));vec2 i=floor(q),f=fract(q)-.5;float an2=atan(f.y,f.x)+h2(i)*6.;float fl=smoothstep(.03,-.03,length(f)-.22-.10*cos(an2*5.));al=mix(vec3(.26,.018,.035),mix(vec3(.85,.35,.30),vec3(.85,.65,.25),step(.5,h2(i+3.))),fl);if((p-J[H.k*16+12]).y<-.02)al=vec3(.03,.032,.05);}
  else if(m<2.5){al=vec3(.64,.42,.30);al*=.9+.14*n3(hp*80.);al=mix(al,vec3(.48,.14,.11),.6*smoothstep(.013,.006,length((hp-vec3(0,-.062,.088))*vec3(.5,1.2,.2))));al=mix(al,vec3(.10,.06,.05),.7*smoothstep(.011,.004,abs(length((vec2(abs(hp.x),hp.y)-vec2(.0305,.011))*vec2(.72,1.4))-.013))*step(.02,hp.z));sp=.25;}
  else if(m<5.9){al=m>5.1?vec3(.02,.017,.015):mix(vec3(.012,.010,.010),vec3(.10,.095,.09),smoothstep(.6,.8,n3(hp*vec3(120.,6.,120.))));sp=.5;}
  else if(m<9.5&&m>8.5){al=vec3(.055,.075,.085);sp=.35;}
  else if(m<6.5)al=vec3(.05);
  else{vec3 e=hp-vec3(sign(hp.x)*.0305,.011,.0725);float r=length(e.xy);al=mix(vec3(.7,.69,.67),vec3(.03,.018,.012),smoothstep(.0074,.006,r));sp=1.4;gl=110.;}
  vec3 Lh=normalize(vec3(Bc.x,Bc.y,Bc.z)-p);vec3 rimc=mix(vec3(1.,.98,.94),hue(an*.16)*1.3+.2,Wh);
  c=lit(al,sp,gl,n,v,normalize(vec3(-.55,.55,.75)),vec3(2.5,2.4,2.3));c+=al*mix(vec3(.42,.44,.5),vec3(.55,.40,.60),Wh)*H.a*(.7+.3*n.y);c+=lit(al,sp,gl,n,v,normalize(vec3(.8,.1,.4)),mix(vec3(.3,.34,.45),vec3(1.2,.35,1.1),Wh));
  c+=rimc*(pow(1.-max(dot(n,v),0.),3.)*.9*max(dot(n,Lh)+.35,0.));}
 O=vec4(film(c*.95),1.);}`;
const G = await film3d({ bagel: SRC });

const FOOT = { fL: [0.15, 0.09, 0.05], fR: [-0.15, 0.09, 0] };
const CALM = [
    [0, { yaw: 0, hip: [0, 0.96, 0], chest: [0, 0.04, 0], head: [0.1, 0.18, 0.04], hL: [0.3, 0.82, 0.1], hR: [-0.3, 0.82, 0.1], ...FOOT }],
    [900, { yaw: 0, hip: [0, 0.95, 0], chest: [0.05, 0.06, 0], head: [0, 0.1, -0.02], hL: [0.36, 0.9, 0.16], hR: [-0.36, 0.9, 0.14], ...FOOT }],
    [1500, { yaw: 0, hip: [0, 0.93, 0], chest: [0, 0.14, 0], head: [0, 0.16, 0], hL: [0.06, 1.2, 0.34], hR: [-0.06, 1.16, 0.36], eL: [1, -0.5, 0], eR: [-1, -0.5, 0], nL: [-1, 0, 0], nR: [1, 0, 0], curl: [0, 0], ...FOOT }],
    [HIT, { yaw: 0, hip: [0, 0.9, 0], chest: [0, 0.08, 0], head: [0, 0.04, 0], hL: [0.05, 1.22, 0.36], hR: [-0.05, 1.22, 0.36], eL: [1, -0.5, 0], eR: [-1, -0.5, 0], nL: [-1, 0, 0], nR: [1, 0, 0], curl: [0, 0], ...FOOT }],
];
const open = (hL, hR, curl, nL = [0, 0.1, 1], nR = [0, 0.1, 1]) => ({ yaw: 0, hip: [0, 0.92, 0], chest: [0, 0.02, 0], head: [0, 0.02, 0], hL, hR, eL: [0.9, -0.8, -0.2], eR: [-0.9, -0.8, -0.2], nL, nR, curl, ...FOOT });
const ARMS = [open([0.14, 1.28, 0.42], [-0.22, 1.16, 0.46], [0, 0.05], [-0.7, 0.1, 0.7], [0.1, 0.1, 1]), open([0.6, 1.62, 0.1], [-0.6, 1.62, 0.1], [0.05, 0.05]), open([0.66, 1.22, 0.16], [-0.66, 1.22, 0.16], [0.6, 0.6])];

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
    id: "film-everything-bagel", dur: 3900, hit: HIT, hold: 70, prepare: () => G.prepare(),
    word: (S) => wordPic(S, "bagel", { font: "900 $px 'Arial Rounded MT Bold', 'Arial Black', 'Segoe UI Black', 'DejaVu Sans', Arial, sans-serif", size: 168, sx: 0.92, gap: 6, max: 0.84, face: [[0, "#ffffff"], [1, "#ffffff"]], edge: [[0, "#0b0a10"], [1, "#0b0a10"]], edgeW: 11, join: "round", deep: [0, 12, 8], side: ["#0b0a10", "#0b0a10"] }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, s = after / 1000, wh = seg(after, 0, 260, ease.out3), eg = seg(after, 30, 200, ease.out2);
        const b = after < 0 ? pose(perform(t, CALM), 31, 0, 0.02) : null, fan = seg(after, 0, 420, ease.outBack), base = { ...perform(HIT, CALM) };
        const list = b ? [b, pose({ at: [0, -90, 0] }, 31), pose({ at: [0, -90, 0] }, 31)] : ARMS.map((a) => pose(blend(base, a, fan), 31, 0, 0.02));
        const P = keys(t, [[0, [0.3, 1.9, 2.1]], [900, [0.12, 1.45, 3.1], ease.inOut], [HIT - 60, [0, 1.46, 2.3], ease.in2], [HIT + 160, [0, 1.38, 2.95], ease.out3], [3900, [0, 1.42, 2.7], ease.out2]]), A = keys(t, [[0, [0, 1.92, -1.5]], [900, [0, 1.5, 0]], [HIT, [0, 1.44, 0]], [3900, [0, 1.40, 0]]]);
        const cam = camera(P, A, keys(t, [[0, 1.7], [900, 2.1], [HIT, 2.1]]), 0.06 * Math.sin(t * 0.0016) * (after < 0 ? 1 : Math.exp(-s * 2)) + 0.05 * Math.exp(-Math.max(0, s) * 6) * (after >= 0 ? 1 : 0));
        const BC = [0, 1.72, -1.5], pu = loose(Math.max(0, s), 2.7), puR = 0.27;
        if (!G.put(S, ctx, "bagel", { ...cam.vals, ...cast(...list), Wh: wh, Eg: eg, Bc: BC, Pu: [pu[0] * 0.24, -pu[1] * 0.24, puR * lerp(1.8, 1, eg), 0] }, { max: 0.9e6 })) plain(S, "#e9e9ee", "#8d8d99");
        const hole = cam.toScreen(BC); this.paper(S, t, hole, cam);
        if (after < 0) { const k = seg(t, 200, 1500); S.puff(g, hole[0], hole[1], 380, "#fff6e6", 0.10 + 0.16 * k); S.bloom(0.8); }
        if (after >= 0) {
            const hd = list[0].joint(15), f = cam.toScreen([hd[0], hd[1] + 0.052, hd[2] + 0.1]), r = (0.034 / f[2]) * cam.vals.F * 500, pop = seg(after, -10, 170, ease.outBack);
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
        const { ctx } = S, T = this.word(S), out = 1 - seg(t, 3680, 3870); if (after < 480) return;
       
        T.L.list.forEach((l, i) => { // each letter comes from its own world
            const k = seg(after, 480 + i * 45, 760 + i * 45, ease.outBack); if (k <= 0) return; const a = (l.x - 8 + T.w / 2) / T.w, b = (l.x + l.w + 8 + T.w / 2) / T.w, y = 262 + (1 - k) * 260 * (i % 2 ? 1 : -1) * 0.6 + 5 * Math.sin(t * 0.004 + i), cx = l.x + l.w / 2, rot = (hash(i + 3) - 0.5) * 0.12 * k + (1 - k) * (i % 2 ? 1 : -1);
            ctx.save(); ctx.globalAlpha = clamp(k * 1.6) * out; ctx.translate(cx, y); ctx.rotate(rot); ctx.scale(clamp(k, 0.01, 2), clamp(k, 0.01, 2)); ctx.translate(-cx, 0); putWord(ctx, T, 0, 0, a, b); if (/[O0DQP]/.test(l.ch)) { const p = loose((after - 620 - i * 45) / 1000, i + 30), o = /[O0Q]/.test(l.ch), r = T.L.size * (o ? 0.30 : l.ch === "P" ? 0.165 : 0.2); googly(S, ctx, cx - (l.ch === "D" ? l.w * 0.03 : 0), T.L.size * (l.ch === "P" ? -0.16 : -0.035), r, p[0], p[1], out); } ctx.restore();
        });

    },
};
