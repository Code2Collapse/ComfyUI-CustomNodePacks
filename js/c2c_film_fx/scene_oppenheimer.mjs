/** Oppenheimer: a man in a flat hat, the desert at night, one silent white point, and then the fire that fills the sky. */
import { HEAD, LIGHT, camera, cast, film3d, perform, pose } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { band, plain, putWord, wordPic } from "./named_kit.mjs";
import { figure } from "./wild_kit.mjs";

const HIT = 1450, WAVE = 2350, FIRE = [13.5, 0, -62];
const SKY = `${HEAD}
uniform vec4 Fp;uniform vec3 Fc;uniform float Ex; // Fp: size, height of the cap, stem, light
float fb(vec3 p){return n3(p)*.55+n3(p*2.07+3.1)*.28+n3(p*4.3+7.7)*.17;}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv);
 vec3 c=mix(vec3(.020,.022,.034),vec3(.002,.003,.008),smoothstep(-.02,.5,rd.y));vec2 st=uv*90.;vec2 si=floor(st);float sh=h2(si);c+=vec3(.7,.8,1.)*step(.985,sh)*smoothstep(.22,.0,length(fract(st)-.5))*.5*(1.-Ex);
 vec3 fd=normalize(Fc+vec3(0,Fp.y,0)-ro);float g=max(dot(rd,fd),0.);vec3 warm=vec3(1.,.42,.10);
 c+=warm*Fp.w*(.016*pow(g,3.)+.15*pow(g,18.));                                               // air lit by the fire
 float cl=fbm(rd.xz/max(abs(rd.y)+.12,.05)*1.1+3.);c+=warm*Fp.w*.11*smoothstep(.45,.8,cl)*smoothstep(.02,.25,rd.y)*pow(g,2.);
 // the fire: marched through a cap, its rolling collar and a stem
 float S=Fp.x;vec3 o=(ro-Fc)/S;float H=Fp.y/S;float al=0.;vec3 em=vec3(0);
 if(S>.05){vec3 cc=vec3(0,H*.5,0);vec3 w=o-cc;float BR=1.55+H*.5;float b=dot(w,rd),D=b*b-dot(w,w)+BR*BR;
  if(D>0.){D=sqrt(D);float a=max(-b-D,0.),e=-b+D;if(rd.y<0.)e=min(e,-o.y/rd.y);float dt=(e-a)/30.,t=a+dt*.7*h2(gl_FragCoord.xy+T);
   for(int i=ZERO;i<30;i++){if(t>e||al>.97)break;vec3 p=o+rd*t;vec3 q=p-vec3(0,H,0);float lr=length(q.xz);
    float d=length(q*vec3(1.,1.18,1.))-.98;float ro2=length(vec2(lr-.74,q.y+.34))-.40;d=smin(d,ro2,.25);float sm=max(lr-mix(.20,.34,smoothstep(.0,.8,abs(p.y/max(H,.01)-.45)*1.4)),p.y-H);d=smin(d,sm,.22);d=smin(d,length(p*vec3(.55,2.6,.55))-.62,.2);
    if(d<.42){vec2 rl=vec2(lr-.62,q.y+.1);float ra=atan(rl.y,rl.x)-T*.0011;vec3 np=p*3.3-vec3(0,T*.0015,0);
     np+=.35*vec3(sin(ra),cos(ra),0.);float n=fb(np+vec3(T*.0002));float den=clamp((-d+(n-.47)*1.15)*4.2,0.,1.);
     if(den>.01){float n4=n3(np*5.1+vec3(0,-T*.0016,0));float heat=clamp(mix(.86,.30,Ex)+(n-.48)*3.6+(n4-.5)*.45-d*.5-.22*q.y*Ex-.25*smoothstep(.2,1.,lr)*Ex,0.,1.6);vec3 col=mix(vec3(.10,.006,.001),vec3(1.0,.17,.012),smoothstep(.12,.50,heat));col=mix(col,vec3(1.,.56,.12),smoothstep(.42,.85,heat));col=mix(col,vec3(1.,.93,.68)*1.5,smoothstep(.80,1.3,heat));
      col*=mix(.35,1.,smoothstep(-.9,.5,q.y+.6*heat))*(1.+1.2*(1.-Ex));float A=den*(1.-exp(-dt*9.));em+=(1.-al)*A*col*mix(1.9,1.05,Ex);al+=(1.-al)*A;}
     t+=dt;}else t+=max(dt,(d-.40)*.8);}
  }}
 c=c*(1.-al)+em;
 // low hills and the desert floor
 float az=atan(rd.x,-rd.z);float hl=.018+.030*n2(vec2(az*9.,1.))+.010*n2(vec2(az*34.,4.));if(rd.y<hl&&rd.y>=0.){c=mix(c*.18,vec3(.004,.004,.006)+warm*Fp.w*.012*pow(g,4.),smoothstep(.0,.004,hl-rd.y));}
 if(rd.y<0.){float t=-ro.y/rd.y;vec3 p=ro+rd*t;vec3 l=Fc+vec3(0,Fp.y*.7+.5,0)-p;float d2=dot(l,l);float n=fbm(p.xz*.8)*.7+.5*n2(p.xz*5.);float gz=max(l.y,0.)/sqrt(d2);float rip=.6+.8*n;
  c=vec3(.010,.010,.014)*(.5+n)+vec3(1.,.48,.16)*Fp.w*rip*(.10+2.2*gz)*900./(900.+d2)*.16;float ref=pow(max(dot(normalize(vec3(rd.x,-rd.y*.35,rd.z)),normalize(l)),0.),30.);c+=warm*Fp.w*ref*.20*n;
  float R1=Fp.x*0.+Ex*0.;c=mix(c,warm*Fp.w*.10,1.-exp(-t*.006));}
 O=vec4(film(c*1.15),1.);}`;
const MAN = `${HEAD}
#define BODIES 1
${figure(`
vec2 headFor(vec3 p,float kind){vec2 r=headOf(p,1.);
 vec3 q=p-vec3(0,.084,-.012);q.yz=mat2(.988,-.15,.15,.988)*q.yz;float ra=length(q.xz*vec2(1.07,.95));float br=max(abs(q.y+.006-.30*ra*ra)-.0042,ra-.158);br=min(br,length(vec2(ra-.157,q.y+.004-.30*ra*ra))-.0062);
 float cr=max(length(q.xz*vec2(1.12,.93))-.094+.10*q.y,abs(q.y-.047)-.052)-.004;cr=smax(cr,-ell(q-vec3(0,.108,0),vec3(.066,.018,.082)),.012);put(r,min(br,cr)*.9,9.);
 put(r,cap(p,vec3(.018,-.064,.085),vec3(.034,-.078,.170),.0042,.0048),4.);vec3 b=p-vec3(.036,-.066,.184);float bw=max(length(b.xz)-.0165,abs(b.y)-.021);bw=smax(bw,-max(length(b.xz)-.011,.0-b.y),.003);put(r,bw,4.);   // the pipe
 return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){
 float ky=clamp((.10-q.y)/.42,0.,1.),an=atan(q.x,q.z);float fl=.016*ky*sin(T*.016+q.y*9.+an*2.)*K[0].w;float s=(length(vec2(q.x,q.z*1.28))-mix(.152,.222,ky)-.007*ky*sin(an*9.)-fl)*.78;s=smax(s,max(q.y-.10,-q.y-.17),.02);if(q.z>0.)s=smax(s,-(abs(q.x)-.01-.35*max(0.,-q.y-.04)),.012);
 float jk=smin(tr-.013,s,.09);jk=max(jk,-q.y-.18);put(r,jk,8.);vec3 n=c-vec3(0,.195,-.012);float g=length(vec2(n.x,n.z*1.1)),w=abs(g-.074-.30*max(-n.y,0.))-.006;w=max(w,abs(n.y-.012)-.034);put(r,w*.8,n.y>.028?3.:8.);}
`)}${LIGHT}
uniform vec3 Fl;uniform vec4 Fi; // place of the fire; colour, strength
void main(){vec3 ro=Cp,rd=rayAt(uvAt());Hit H=trace(ro,rd,40.,vec3(0),0.,vec3(0),0.);if(H.t>30.){O=vec4(0);return;}
 vec3 p=ro+rd*H.t,n=H.n,v=-rd,al;float m=H.m,sp=.12,gl=14.;vec3 hp=(p-J[15])*B[2];
 if(m<1.5)al=vec3(.055,.050,.046);else if(m<2.5){al=vec3(.46,.29,.21);al=mix(al,vec3(.35,.14,.1),.5*smoothstep(.013,.005,length((hp-vec3(0,-.062,.09))*vec3(.5,1.2,.3))));sp=.3;}else if(m<3.5)al=vec3(.55,.54,.50);else if(m<4.5){al=vec3(.05,.022,.010);sp=1.;gl=50.;}else if(m<5.9)al=vec3(.03,.022,.016);else if(m<6.5){al=vec3(.02);sp=.6;}else if(m<8.5){al=vec3(.085,.072,.058);al*=.88+.24*sin(dot(p,vec3(700.,500.,600.)));}else if(m<9.5){al=vec3(.12,.095,.065);al=mix(al,vec3(.025),smoothstep(.004,.0,abs(hp.y-.098)-.010)*step(length(hp.xz),.125));}
 else{vec3 e=hp-vec3(sign(hp.x)*.0305,.011,.0725);al=mix(vec3(.7),vec3(.10,.22,.34),smoothstep(.0074,.006,length(e.xy)));sp=1.4;gl=110.;}
 vec3 L=normalize(Fl-p);float wr=clamp((dot(n,L)+.30)/1.30,0.,1.);float f=pow(1.-max(dot(n,v),0.),3.);
 vec3 c=Fi.rgb*Fi.w*(al*wr*2.4+sp*.4*pow(max(dot(n,normalize(L+v)),0.),gl)*step(0.,dot(n,L))+pow(1.-max(dot(n,v),0.),2.4)*.85*max(dot(n,L)+.62,0.))*mix(.5,1.,H.a);
 c+=al*Fi.rgb*Fi.w*.16*max(-n.y*.6+.5,0.)*H.a;                                                              // light from the sand
 c+=lit(al,sp,gl,n,v,normalize(vec3(-.6,.6,.55)),vec3(.34,.42,.60)*.85)*H.a+al*vec3(.030,.036,.055)*H.a+f*vec3(.10,.13,.20)*.35*max(n.y+.3,0.);
 if(m>3.5&&m<4.5&&length(hp-vec3(.036,-.045,.184))<.016&&n.y>.5)c+=vec3(1.,.25,.04)*.9;
 O=vec4(film(c),1.);}`;
const G = await film3d({ sky: SKY, man: MAN });

const W = Math.PI;
const STAND = { hip: [0, 0.97, 0], fL: [0.16, 0.09, 0.02], fR: [-0.16, 0.09, -0.03], tL: [0.35, 0], tR: [-0.35, 0] };
const AKIMBO = { hL: [0.25, 1.02, 0.02], hR: [-0.25, 1.02, 0.02], eL: [1, 0, -0.5], eR: [-1, 0, -0.5], nL: [-0.8, 0, -0.5], nR: [0.8, 0, -0.5], curl: [0.35, 0.35] };
const ROBERT = [
    [0, { ...STAND, yaw: W + 0.1, hipT: [0, 0.02, 0.02], chest: [0, 0.05, 0], head: [0.75, 0.06, 0], ...AKIMBO }],
    [900, { ...STAND, yaw: W + 0.1, chest: [0, 0.04, 0], head: [0.55, 0.0, 0], ...AKIMBO }],
    [HIT, { ...STAND, yaw: W + 0.1, chest: [0, 0.03, 0], head: [0.4, -0.04, 0], ...AKIMBO }],
    [HIT + 330, { ...STAND, yaw: W + 0.1, chest: [0.1, -0.06, 0], head: [0.3, -0.12, 0.03], ...AKIMBO, hR: [-0.22, 1.36, 0.34], eR: [-1, -0.3, 0], nR: [0.2, 0, -1], curl: [0.35, 0.1] }],
    [WAVE - 60, { ...STAND, yaw: W + 0.1, chest: [0.05, -0.03, 0], head: [0.5, -0.1, 0], ...AKIMBO }],
    [WAVE + 140, { ...STAND, yaw: W + 0.1, hip: [0, 0.95, -0.03], chest: [0.05, -0.13, 0], head: [0.65, -0.04, 0], ...AKIMBO }],
    [3000, { ...STAND, yaw: W + 0.12, chest: [0.05, 0.02, 0], head: [1.15, 0.0, 0], ...AKIMBO }],
    [4000, { ...STAND, yaw: W + 0.12, chest: [0.08, 0.04, 0], head: [1.3, 0.04, 0], ...AKIMBO }],
];

export default {
    id: "film-oppenheimer", dur: 4000, hit: HIT, hold: 110, prepare: () => G.prepare(),
    word: (S) => wordPic(S, "opp", { font: "700 $px 'Gill Sans MT', 'Gill Sans', 'Franklin Gothic Medium', 'Liberation Sans', Arial, sans-serif", size: 124, sx: 0.94, gap: 30, max: 0.84, face: [[0, "#fffaf0"], [0.55, "#ffe9c8"], [1, "#e0a566"]], wear: 0.25 }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, s = after / 1000, boom = after < 0 ? 0 : 1 - Math.exp(-s * 2.1), wave = t > WAVE ? Math.exp(-(t - WAVE) / 260) : 0;
        const P = keys(t, [[0, [-0.75, 1.5, 2.0]], [HIT, [-0.28, 1.36, 2.65]], [4000, [0.1, 1.12, 3.15], ease.out2]]), A = keys(t, [[0, [-0.42, 1.5, 0]], [HIT, [0.12, 1.50, 0]], [4000, [0.30, 1.46, 0]]]);
        const j = (k) => 0.018 * wave * Math.sin(t * k), cam = camera([P[0] + j(0.07), P[1] + j(0.093), P[2]], [A[0] + j(0.081), A[1] + j(0.06), A[2]], keys(t, [[0, 2.2], [HIT, 2.0], [4000, 1.95]]), 0.012 * Math.sin(t * 0.0011) + j(0.05));
        const size = after < 0 ? 0 : 1.2 + 10.5 * boom + 1.5 * Math.max(0, s), rise = after < 0 ? 0 : 1 + 12.5 * ease.inOut(clamp(s / 1.8)) + 2.2 * s, light = after < 0 ? 0.02 : lerp(3.2, 1.25, clamp(s / 1.1)) + 0.08 * Math.sin(t * 0.021);
        if (!G.put(S, ctx, "sky", { ...cam.vals, Fp: [size, rise, 0, light], Fc: FIRE, Ex: clamp(s / 1.6) }, { max: 0.42e6 })) plain(S, "#12080a", "#5a1c04");
        this.atoms(S, t, cam);
        const f = cam.toScreen([FIRE[0], rise, FIRE[2]]);
        if (after >= 0) { S.puff(g, f[0], f[1], 700, "#ff8a2a", 0.30 * Math.exp(-s * 0.7)); const k = Math.exp(-after / 240); S.flare(f[0], f[1] + 40, k * 0.9, "#ffe2b0", 1.3); }
        S.bloom(0.75);
        this.dust(S, t, cam);
        this.embers(S, t);
        const b = pose(perform(t, ROBERT), 1, t > WAVE ? 0.35 + wave : 0.12, 0.12);
        G.put(S, ctx, "man", { ...cam.vals, ...cast(b), Fl: [FIRE[0], rise + 6, FIRE[2]], Fi: [1, after < 0 ? 0.6 : lerp(0.92, 0.5, clamp(s / 0.5)), after < 0 ? 0.35 : lerp(0.78, 0.16, clamp(s / 0.5)), after < 0 ? 0.05 : light * 0.95] }, { max: 0.75e6 });
        this.title(S, t, after);
        S.flash(after >= 0 ? 0.72 * Math.exp(-after / 150) : 0, "#fff6e4"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.06;
    },
    /** What he sees before: threads and sparks that circle, then all fall into one point. */
    atoms(S, t, cam) {
        const on = seg(t, 80, 420) * (1 - seg(t, HIT - 40, HIT + 10)); if (on <= 0) return;
        const p = cam.toScreen([FIRE[0], 0.6, FIRE[2]]), k = seg(t, 620, HIT - 30, ease.in3), c0 = [lerp(330, p[0], ease.inOut(seg(t, 300, HIT - 30))), lerp(-60, p[1], k)], R = lerp(1, 0.012, k);
        for (const c of [S.ctx, S.g]) {
            c.save(); c.globalCompositeOperation = "lighter"; c.lineCap = "round";
            for (let i = 0; i < 26; i++) {
                const h = hash(i + 1), rx = (70 + 330 * h) * R, ry = rx * (0.12 + 0.5 * hash(i + 4)), tilt = h * TAU + t * 0.0004, ph = t * 0.0075 * (0.6 + hash(i + 7)) * (1 + 2.2 * k) + i * 2.1, span = 0.9 + 2 * hash(i + 9), cs = Math.cos(tilt), sn = Math.sin(tilt); let q = null;
                for (let j = 0; j <= 16; j++) { const a = ph - (span * j) / 16, wob = 1 + 0.07 * Math.sin(a * 7 + t * 0.02), x = Math.cos(a) * rx * wob, y = Math.sin(a) * ry * wob, n = [c0[0] + x * cs - y * sn, c0[1] + x * sn + y * cs]; if (q) { c.strokeStyle = rgba(i % 3 ? "#ffb45a" : "#8fc4ff", on * (1 - j / 16) ** 1.5 * (c === S.g ? 0.5 : 0.85)); c.lineWidth = (c === S.g ? 5 : 1.7) * (1 - j / 18); c.beginPath(); c.moveTo(q[0], q[1]); c.lineTo(n[0], n[1]); c.stroke(); } else S.puff(c, n[0], n[1], 9, "#fff2d8", on); q = n; }
            }
            S.puff(c, c0[0], c0[1], 30 + 60 * k, "#fff1d0", on * (0.35 + 0.65 * k)); c.restore();
        }
    },
    /** The ring of dust runs over the plain and reaches us. */
    dust(S, t, cam) {
        const u = seg(t, HIT + 120, WAVE + 60, ease.in2), after = t - WAVE, c = S.ctx; if (u <= 0) return;
        const z = lerp(-55, 1.2, u), y = cam.toScreen([FIRE[0] * (1 - u), 0, Math.min(z, 0.6)])[1], h = 10 + 620 * u ** 3, a = after > 0 ? Math.exp(-after / 620) : 0.75 * clamp(u * 5);
        for (let i = 0; i < 30; i++) { const x = (i / 29 - 0.5) * S.w * 1.25 + 60 * Math.sin(i * 3 + t * 0.002), r = h * (0.55 + 0.6 * hash(i + 2)) + 12; S.puff(c, x, Math.min(y, 470) - h * 0.22 * hash(i + 8), r * 1.7, i % 3 ? "#7a4320" : "#c2713a", a * 0.8, r); }
    },
    embers(S, t) {
        if (t < WAVE - 80) return; const s0 = t - WAVE + 80;
        for (const c of [S.ctx, S.g]) { c.save(); c.globalCompositeOperation = "lighter"; c.strokeStyle = "#ffb061"; for (let i = 0; i < 80; i++) { const L = 600 + 900 * hash(i), q = (s0 + L * hash(i + 4)) % L, u = q / L; if (s0 < L * hash(i + 4) * 0.5) continue; const d = 0.35 + hash(i + 7), x = f0(i) * S.hw * (0.2 + 1.2 * u), y = -20 + (hash(i + 9) - 0.35) * 900 * (0.15 + u), v = 18 * d * (1 + 2 * u); const l = Math.hypot(x, y) || 1; c.globalAlpha = Math.sin(Math.PI * u) * 0.8; c.lineWidth = 2.6 * d; c.beginPath(); c.moveTo(x, y); c.lineTo(x + (x / l) * v, y + (y / l) * v); c.stroke(); } c.restore(); }
    },
    title(S, t, after) {
        const a = seg(after, 1050, 1750, ease.inOut); if (a <= 0) return; const { ctx, g } = S, T = this.word(S), out = 1 - seg(t, 3760, 3960), Y = 290, z = lerp(1.05, 1, ease.out3(a));
        band(S, Y, 180, 0.72 * a * out, "8,3,1"); for (const c of [ctx, g]) { c.save(); c.globalAlpha = a * out * (c === g ? 0.35 : 1); c.translate(0, Y); c.scale(z, z); putWord(c, T, 0, 0, 0, 1); c.restore(); } S.bloom(0.5);
    },
};
const f0 = (i) => (hash(i + 13) - 0.5) * 2;
