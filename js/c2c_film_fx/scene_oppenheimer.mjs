/** Oppenheimer: a man in a flat hat, the desert at night, one silent white point, and then the fire that fills the sky. */
import { HEAD, LIGHT, add, camera, cast, film3d, mul, perform, pose, turn } from "./body3d.mjs";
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
 // the fire: a cap that rolls over its own collar, a burning stem, and the skirt of dust it drags from the ground
 float S=Fp.x;vec3 o=(ro-Fc)/S;float H=Fp.y/S,up=smoothstep(.9,1.9,H);float al=0.;vec3 em=vec3(0);
 if(S>.05){vec3 cc=vec3(0,H*.5,0);vec3 w=o-cc;float BR=1.35+H*.5;float b=dot(w,rd),D=b*b-dot(w,w)+BR*BR;
  if(D>0.){D=sqrt(D);float a=max(-b-D,0.),e=-b+D;if(rd.y<0.)e=min(e,-o.y/rd.y);float dt=(e-a)/32.,t=a+dt*.7*h2(gl_FragCoord.xy+T);
   for(int i=ZERO;i<35;i++){if(t>e||al>.98)break;vec3 p=o+rd*t;vec3 q=p-vec3(0,H,0);float lr=length(q.xz);vec2 rl=vec2(lr-.66,q.y+.16);
    float d=ell(q-vec3(0,.04,0),vec3(.92,mix(.92,.58,up),.92));d=smin(d,length(rl*vec2(1.,1.1))-.36,.14);
    float sr=mix(.17,.30,smoothstep(.35,.0,p.y/H))+.20*smoothstep(.62,.95,p.y/H);float st=max(lr-sr,max(q.y,-p.y));d=smin(d,st,.16);
    float sk=length(vec2(lr-.55*up-.15,p.y-.06)*vec2(.62,1.7))-.20-.10*up;d=min(d,sk);bool low=sk<d+.02||p.y<.28;
    if(d<.26){float ra=atan(rl.y,rl.x)-T*.0016,an=atan(p.z,p.x);vec3 np=mix(p*3.2-vec3(0,T*.0012,0),vec3(rl*3.4+vec2(sin(ra),cos(ra))*.8,an*2.6),.55*up);
     float n=fb(np),bl=abs(n3(np*2.3+5.)-.5)*2.;float den=clamp((-d+(n-.50)*.42+.10*(bl-.5))*7.,0.,1.);
     if(den>.01){float n4=n3(np*6.1+vec3(0,-T*.0016,0)),depth=clamp(-d*3.2,0.,1.);float under=smoothstep(.15,-.45,q.y);
      float heat=mix(1.25,.12+.42*depth+.34*under,Ex)+(n-.5)*1.9+(bl-.5)*.75+(n4-.5)*.35-(low?.34*Ex:0.)-.25*smoothstep(.1,.6,q.y)*Ex;
      vec3 smoke=vec3(.115,.055,.030)*(.45+.9*n)+vec3(.30,.10,.02)*under*.5;vec3 col=mix(smoke,vec3(.85,.13,.010),smoothstep(.22,.55,heat));col=mix(col,vec3(1.1,.50,.08),smoothstep(.50,.85,heat));col=mix(col,vec3(1.5,1.25,.80),smoothstep(.86,1.35,heat));
      float A=den*(1.-exp(-dt*13.));em+=(1.-al)*A*col*mix(2.2,1.15,Ex);al+=(1.-al)*A;}
     t+=dt;}else t+=max(dt,(d-.24)*.8);}
  }
  float ty=(H*.50-o.y)/rd.y;if(ty>0.){vec3 p=o+rd*ty;float l=length(p.xz)-(.75+.55*Ex);float rg=exp(-l*l*260.)*smoothstep(.2,.9,Ex)*(1.-.5*Ex);c+=vec3(1.,.72,.45)*rg*.20*(.5+n2(p.xz*5.))*(1.-al);}}
 c=c*(1.-al)+em;
 // low hills and the desert floor
 float az=atan(rd.x,-rd.z);float hl=.018+.030*n2(vec2(az*9.,1.))+.010*n2(vec2(az*34.,4.));if(rd.y<hl&&rd.y>=0.){c=mix(c*.18,vec3(.004,.004,.006)+warm*Fp.w*.012*pow(g,4.),smoothstep(.0,.004,hl-rd.y));}
 if(rd.y<0.){float t=-ro.y/rd.y;vec3 p=ro+rd*t;vec3 l=Fc+vec3(0,Fp.y*.7+.5,0)-p;float d2=dot(l,l);float n=fbm(p.xz*.8)*.7+.5*n2(p.xz*5.);float gz=max(l.y,0.)/sqrt(d2);float rip=.6+.8*n;
  float gr=n2(p.xz*vec2(2.1,1.3))*.6+.4*h2(floor(vec2(rd.x/-rd.y,t)*vec2(90.,14.)));
  c=vec3(.017,.015,.017)*(.55+.6*gr)+vec3(1.,.46,.15)*Fp.w*(.55+.55*gr)*(.08+1.9*gz)*900./(900.+d2)*.15;
  float R1=Fp.x*0.+Ex*0.;c=mix(c,warm*Fp.w*.10,1.-exp(-t*.006));}
 O=vec4(film(c*1.15),1.);}`;
const MAN = `${HEAD}
#define BODIES 1
${figure(`
vec2 headFor(vec3 p,float kind){vec2 r=headOf(p,3.);vec3 a=vec3(abs(p.x),p.yz);
 float hr=ell(p-vec3(0,.036,-.022),vec3(.0800,.095,.1015));hr=smax(hr,-ell(p-vec3(0,-.045,.098),vec3(.072,.125,.085)),.010);hr=smax(hr,-(p.y+.052+.25*p.z),.010);hr=smax(hr,-(length(a-vec3(.079,-.004,-.006))-.030),.006);put(r,hr,5.);
 vec3 q=p-vec3(0,.066,-.010);q.yz=mat2(.985,-.17,.17,.985)*q.yz;float ra=length(q.xz*vec2(1.08,.93)),by=q.y-.75*q.x*q.x+.9*q.z*abs(q.z)*.8+.010;
 float br=max(abs(by)-.0034,ra-.172);br=min(br,length(vec2(ra-.171,by))-.0052);
 float cr=max(length(q.xz*vec2(1.13,.92))-.097+.13*q.y,abs(q.y-.048)-.058)-.006;cr=smax(cr,-ell(q-vec3(0,.122,.0),vec3(.034,.030,.088)),.018);
 put(r,min(br,cr)*.8,9.);
 put(r,cap(p,vec3(-.012,-.064,.088),vec3(-.034,-.082,.165),.0042,.0048),4.);vec3 b=p-vec3(-.037,-.068,.180);float bw=max(length(b.xz)-.0165,abs(b.y)-.022);bw=smax(bw,-max(length(b.xz)-.011,-b.y),.003);put(r,bw,4.);   // the pipe
 return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){
 float ky=clamp((.10-q.y)/.42,0.,1.),an=atan(q.x,q.z);float fl=.016*ky*sin(T*.016+q.y*9.+an*2.)*K[0].w;float s=(length(vec2(q.x,q.z*1.30))-mix(.132,.186,ky)-.004*ky*sin(an*7.)-fl)*.78;s=smax(s,max(q.y-.10,-q.y-.21),.012);if(q.z>0.)s=smax(s,-(abs(q.x)-.01-.35*max(0.,-q.y-.04)),.012);
 else s=smax(s,-(abs(q.x)-.0030-.030*max(0.,-q.y-.02)+max(0.,q.y+.02)),.004); // the vent
 float sh=min(cap(p,J[0],J[14]-vec3(0,.030,0),.050,.046),cap(p,J[3],J[14]-vec3(0,.030,0),.050,.046));
 float jk=smin(min(tr,sh)-.010,s,.07);jk=max(jk,-q.y-.215);put(r,jk,8.);
 vec3 n=c-vec3(0,.205,-.014);float g=length(vec2(n.x,n.z*1.1)),w=abs(g-.067-.42*max(.012-n.y,0.))-.0055;w=max(w,abs(n.y+.002)-.038);w=max(w,n.z-.03);put(r,w*.8,n.y>.024?3.:8.1);}
`).replace("vec3(.185,.235,.118)", "vec3(.160,.235,.104)").replace("vec3(.092,.074,.052)", "vec3(.078,.074,.044)").replace("mix(.070,.051,f),mix(.054,.041,f)", ".056,.046").replace("mix(.052,.041,f),mix(.040,.031,f)", ".045,.036").replace("mix(vec3(.142,.21,.104)", "mix(vec3(.122,.21,.092)").replace("mix(vec3(.166,.15,.130)", "mix(vec3(.146,.15,.112)")}${LIGHT}
uniform vec3 Fl;uniform vec4 Fi; // place of the fire; colour, strength
void main(){vec3 ro=Cp,rd=rayAt(uvAt());Hit H=trace(ro,rd,40.,vec3(0),0.,vec3(0),0.);if(H.t>30.){O=vec4(0);return;}
 vec3 p=ro+rd*H.t,n=H.n,v=-rd,al;float m=H.m,sp=.12,gl=14.;vec3 hp=(p-J[15])*B[2];
 if(m<1.5)al=vec3(.055,.050,.046);else if(m<2.5){al=vec3(.46,.29,.21);al=mix(al,vec3(.35,.14,.1),.5*smoothstep(.013,.005,length((hp-vec3(0,-.062,.09))*vec3(.5,1.2,.3))));sp=.3;}else if(m<3.5)al=vec3(.55,.54,.50);else if(m<4.5){al=vec3(.05,.022,.010);sp=1.;gl=50.;}else if(m<5.9)al=vec3(.03,.022,.016);else if(m<6.5){al=vec3(.02);sp=.6;}else if(m<8.5){al=vec3(.040,.034,.029);vec3 q1=(p-J[12])*B[0],c1=(p-J[13])*B[1];al*=.86+.28*step(.5,fract(dot(p,vec3(190.,0.,190.))))*.5+.10*sin(p.y*900.);
  float seam=step(abs(c1.x),.0016)*step(c1.z,0.);vec3 aL=p-J[0],aR=p-J[3];float sl=min(abs(length(aL-vec3(0,.01,0))-.066),abs(length(aR-vec3(0,.01,0))-.066));seam=max(seam,smoothstep(.0030,.001,sl)*step(c1.z,.06)*step(-.02,c1.y-.10));al*=1.-.7*seam;if(m>8.05)al*=1.35;
  float f1=n3(p*vec3(10.,20.,10.)+2.),f2=n3(p*vec3(26.,44.,26.));n=normalize(n+.42*(vec3(n3(p*vec3(13.,24.,13.)+7.),f1,f2)-.5));al*=.78+.40*f1;sp=.06;}
 else if(m<9.5){al=vec3(.105,.080,.055)*(.85+.3*n3(p*90.));al=mix(al,vec3(.025),smoothstep(.004,.0,abs((hp.y-.066)*.985+(hp.z+.010)*.17-.012)-.011)*step(length(hp.xz),.111));}
 else{vec3 e=hp-vec3(sign(hp.x)*.0305,.011,.0725);al=mix(vec3(.7),vec3(.10,.22,.34),smoothstep(.0074,.006,length(e.xy)));sp=1.4;gl=110.;}
 vec3 L=normalize(Fl-p);float wr=clamp((dot(n,L)+.30)/1.30,0.,1.);float f=pow(1.-max(dot(n,v),0.),3.);
 vec3 c=Fi.rgb*Fi.w*(al*wr*2.4+sp*.4*pow(max(dot(n,normalize(L+v)),0.),gl)*step(0.,dot(n,L))+pow(1.-max(dot(n,v),0.),2.4)*.85*max(dot(n,L)+.62,0.))*mix(.5,1.,H.a);
 c+=al*Fi.rgb*Fi.w*.16*max(-n.y*.6+.5,0.)*H.a;                                                              // light from the sand
 c+=lit(al,sp,gl,n,v,normalize(vec3(-.6,.6,.55)),vec3(.34,.42,.60)*.72)*H.a+al*vec3(.030,.036,.055)*H.a+f*vec3(.10,.13,.20)*.35*max(n.y+.3,0.);
 if(m>3.5&&m<4.5&&length(hp-vec3(.036,-.045,.184))<.016&&n.y>.5)c+=vec3(1.,.25,.04)*.9;
 O=vec4(film(c),1.);}`;
const G = await film3d({ sky: SKY, man: MAN });

const W = Math.PI;
const STAND = { hip: [0, 0.97, 0], fL: [0.12, 0.09, 0.02], fR: [-0.14, 0.09, -0.03], tL: [0.25, 0], tR: [-0.35, 0], hL: [0.225, 0.90, 0.055], eL: [0.8, 0, -0.9], nL: [-1, 0, 0.1], curl: [0.6, 0.62] };
const ROBERT = [
    [0, { ...STAND, yaw: W - 0.16, chest: [0, 0.07, 0.02], head: [-0.2, 0.14, 0.02] }],
    [900, { ...STAND, yaw: W - 0.16, chest: [0, 0.06, 0.02], head: [-0.55, 0.02, 0] }],
    [HIT, { ...STAND, yaw: W - 0.16, chest: [0, 0.05, 0.02], head: [-0.7, -0.02, 0] }],
    [HIT + 330, { ...STAND, yaw: W - 0.16, hip: [0, 0.965, -0.01], chest: [-0.04, 0.0, 0.02], head: [-0.62, -0.10, 0.02] }],
    [WAVE - 60, { ...STAND, yaw: W - 0.16, chest: [-0.04, 0.03, 0.02], head: [-0.74, -0.10, 0] }],
    [WAVE + 140, { ...STAND, yaw: W - 0.16, hip: [0, 0.955, -0.03], chest: [-0.04, -0.06, 0.02], head: [-0.70, -0.02, 0] }],
    [3000, { ...STAND, yaw: W - 0.15, chest: [-0.05, 0.05, 0.02], head: [-0.92, -0.03, 0] }],
    [4000, { ...STAND, yaw: W - 0.15, chest: [-0.06, 0.06, 0.02], head: [-1.0, 0.0, 0] }],
];
/** His right hand holds the bowl of the pipe, wherever the head turns. */
function robert(t, wind) {
    const p = perform(t, ROBERT), inv = turn(-p.yaw), a = pose(p, 1), hd = mul(inv, a.joint(15)), h = turn(p.head[0], p.head[1], p.head[2]);
    p.hR = add(add(hd, mul(h, [-0.037, -0.085, 0.178])), [-0.012, -0.085, -0.012]); p.eR = [-0.75, -1, -0.1]; p.nR = mul(h, [0.75, 0.1, -0.55]); return pose(p, 1, wind, 0.12);
}

export default {
    id: "film-oppenheimer", dur: 4000, hit: HIT, hold: 110, prepare: () => G.prepare(),
    word: (S) => wordPic(S, "opp", { font: "700 $px 'Gill Sans MT', 'Gill Sans', 'Franklin Gothic Medium', 'Liberation Sans', Arial, sans-serif", size: 124, sx: 0.94, gap: 30, max: 0.84, face: [[0, "#fffaf0"], [0.55, "#ffe9c8"], [1, "#e0a566"]], wear: 0.25 }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, s = after / 1000, boom = after < 0 ? 0 : 1 - Math.exp(-s * 2.1), wave = t > WAVE ? Math.exp(-(t - WAVE) / 260) : 0;
        const P = keys(t, [[0, [-0.10, 1.52, 1.75]], [HIT, [0.0, 1.46, 2.05]], [4000, [0.14, 1.36, 2.5], ease.out2]]), A = keys(t, [[0, [0.10, 1.50, 0]], [HIT, [0.30, 1.48, 0]], [4000, [0.42, 1.45, 0]]]);
        const j = (k) => 0.018 * wave * Math.sin(t * k), cam = camera([P[0] + j(0.07), P[1] + j(0.093), P[2]], [A[0] + j(0.081), A[1] + j(0.06), A[2]], keys(t, [[0, 2.35], [HIT, 2.0], [4000, 1.9]]), 0.012 * Math.sin(t * 0.0011) + j(0.05));
        const size = after < 0 ? 0 : 1.4 + 7.4 * boom + 0.9 * Math.max(0, s), rise = after < 0 ? 0 : 1.5 + 12.3 * ease.inOut(clamp(s / 1.7)) + 1.3 * s, light = after < 0 ? 0.02 : lerp(3.2, 1.25, clamp(s / 1.1)) + 0.08 * Math.sin(t * 0.021);
        if (!G.put(S, ctx, "sky", { ...cam.vals, Fp: [size, rise, 0, light], Fc: FIRE, Ex: clamp(s / 1.6) }, { max: 0.36e6 })) plain(S, "#12080a", "#5a1c04");
        this.atoms(S, t, cam);
        const f = cam.toScreen([FIRE[0], rise, FIRE[2]]);
        if (after >= 0) { S.puff(g, f[0], f[1], 700, "#ff8a2a", 0.30 * Math.exp(-s * 0.7)); const k = Math.exp(-after / 240); S.flare(f[0], f[1] + 40, k * 0.9, "#ffe2b0", 1.3); }
        S.bloom(0.75);
        this.desert(S, t, cam, f, after);
        this.dust(S, t, cam);
        if (after >= 0) { const k = 0.94 * Math.exp(-after / 170); ctx.save(); ctx.globalAlpha = k; ctx.fillStyle = "#fff3dc"; ctx.fillRect(-S.hw, -500, S.w, 1000); ctx.restore(); }      // the light: everything goes white, only he stays black
        this.embers(S, t);
        const b = robert(t, t > WAVE ? 0.35 + wave : 0.12);
        G.put(S, ctx, "man", { ...cam.vals, ...cast(b), Fl: [FIRE[0], rise + 6, FIRE[2]], Fi: [1, after < 0 ? 0.6 : lerp(0.92, 0.5, clamp(s / 0.5)), after < 0 ? 0.35 : lerp(0.78, 0.16, clamp(s / 0.5)), after < 0 ? 0.05 : light * 0.95] }, { max: 0.6e6 });
        this.title(S, t, after);
        S.flash(after >= 0 ? 0.16 * Math.exp(-after / 150) : 0, "#fff6e4"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.06;
    },
    /** What he sees before: threads and sparks that circle, then all fall into one point. */
    atoms(S, t, cam) {
        const on = seg(t, 80, 420) * (1 - seg(t, HIT - 40, HIT + 10)); if (on <= 0) return;
        const p = cam.toScreen([FIRE[0], 0.6, FIRE[2]]), M = 22, k = seg(t, 620, HIT - 30, ease.in3), c0 = [lerp(330, p[0], ease.inOut(seg(t, 300, HIT - 30))), lerp(-60, p[1], k)], R = lerp(1, 0.012, k);
        for (const c of [S.ctx, S.g]) {
            c.save(); c.globalCompositeOperation = "lighter"; c.lineCap = "round";
            for (let i = 0; i < 26; i++) {
                const h = hash(i + 1), rx = (70 + 330 * h) * R, ry = rx * (0.12 + 0.5 * hash(i + 4)), tilt = h * TAU + t * 0.0004, ph = t * 0.0075 * (0.6 + hash(i + 7)) * (1 + 2.2 * k) + i * 2.1, span = 0.9 + 2 * hash(i + 9), cs = Math.cos(tilt), sn = Math.sin(tilt); let q = null;
                for (let j = 0; j <= M; j++) { const a = ph - (span * j) / M, wob = 1 + 0.07 * Math.sin(a * 7 + t * 0.02), x = Math.cos(a) * rx * wob, y = Math.sin(a) * ry * wob, n = [c0[0] + x * cs - y * sn, c0[1] + x * sn + y * cs]; if (q) { c.strokeStyle = rgba(i % 3 ? "#ffb45a" : "#8fc4ff", on * (1 - j / M) ** 1.5 * (c === S.g ? 0.5 : 0.85)); c.lineWidth = (c === S.g ? 5 : 1.7) * (1 - j / (M + 3)); c.beginPath(); c.moveTo(q[0], q[1]); c.lineTo(n[0], n[1]); c.stroke(); } else S.puff(c, n[0], n[1], 9, "#fff2d8", on); q = n; }
            }
            S.puff(c, c0[0], c0[1], 30 + 60 * k, "#fff1d0", on * (0.35 + 0.65 * k)); c.restore();
        }
    },
    /** Scrub on the plain with long shadows away from the fire, and the steel tower that stands there until the light. */
    desert(S, t, cam, f, after) {
        const c = S.ctx, lit = after < 0 ? 0 : 1;
        for (let i = 0; i < 80; i++) {
            const z = -3.5 - 50 * hash(i + 3) ** 1.7, x = (hash(i + 1) - 0.42) * (6 - z * 1.15), q = cam.toScreen([x, 0, z]), r = (cam.vals.F * 500 * (0.14 + 0.24 * hash(i + 6))) / q[2]; if (q[2] < 1 || Math.abs(q[0]) > S.hw + 80) continue;
            const dx = q[0] - f[0], dl = Math.hypot(dx, 160) || 1, L = r * 5;
            if (lit) { c.fillStyle = "rgba(10,4,2,0.42)"; c.beginPath(); c.moveTo(q[0] - r, q[1]); c.lineTo(q[0] + r, q[1]); c.lineTo(q[0] + (dx / dl) * L + r * 1.3, q[1] + L * 0.34); c.lineTo(q[0] + (dx / dl) * L - r * 1.3, q[1] + L * 0.34); c.fill(); }
            const tuft = S.bake(`tuft${i % 5}${lit}`, 240, 160, (b) => { // a low bush of many thin blades
                for (let j = 0; j < 190; j++) { const u = hash(j * 3 + i) * 2 - 1, a = u * 1.25 + (hash(j + 7 + i) - 0.5) * 0.5, l = (52 + 46 * hash(j * 5 + i)) * (1 - 0.35 * u * u), x0 = u * 46; b.strokeStyle = lit ? (j > 130 ? "#8a4a1e" : j % 2 ? "#2a150a" : "#170b06") : j > 130 ? "#1c1d25" : "#0a0a0e"; b.lineWidth = 2.6; b.beginPath(); b.moveTo(x0, 60); b.quadraticCurveTo(x0 + Math.sin(a) * l * 0.4, 60 - l * 0.6, x0 + Math.sin(a) * l, 62 - Math.cos(a) * l * 0.85); b.stroke(); }
            });
            c.drawImage(tuft, q[0] - r * 1.5, q[1] - r * 1.38, r * 3, r * 2);
        }
        if (after < 60) {
            const P = (x, y, z = 0) => cam.toScreen([FIRE[0] + x, y, FIRE[2] + z]), T = 5.6, ln = (a, b, w) => { c.lineWidth = w; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); };
            c.strokeStyle = "#5b6070"; for (const s of [-1, 1]) ln(P(s * 0.75, 0), P(s * 0.42, T), 2.4); for (let i = 0; i < 6; i++) { const y = (T * i) / 6, y1 = (T * (i + 1)) / 6, w = lerp(0.75, 0.42, i / 6), w1 = lerp(0.75, 0.42, (i + 1) / 6); ln(P(-w, y), P(w1, y1), 1.2); ln(P(w, y), P(-w1, y1), 1.2); ln(P(-w1, y1), P(w1, y1), 1.2); }
            const a = P(-0.7, T + 1.15), b = P(0.7, T); c.fillStyle = "#3b3e4a"; c.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); S.puff(c, (a[0] + b[0]) / 2, a[1] - 4, 16, "#ffcf8a", 0.8);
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
        const a = seg(after, 1050, 1750, ease.inOut); if (a <= 0) return; const { ctx, g } = S, T = this.word(S), out = 1 - seg(t, 3760, 3960), Y = 262, z = lerp(1.05, 1, ease.out3(a));
        band(S, Y, 180, 0.72 * a * out, "8,3,1"); for (const c of [ctx, g]) { c.save(); c.globalAlpha = a * out * (c === g ? 0.35 : 1); c.translate(0, Y); c.scale(z, z); putWord(c, T, 0, 0, 0, 1); c.restore(); } S.bloom(0.5);
    },
};
const f0 = (i) => (hash(i + 13) - 0.5) * 2;
