/** Doctor Strange: the city bends up and closes over us like a kaleidoscope while he draws circles of light. */
import { BODY, HEAD, LIGHT, add, camera, cast, film3d, mul, perform, pose, turn } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, rng, seg } from "./lib.mjs";
import { band, plain, putWord, wordPic } from "./named_kit.mjs";

const HIT = 2150;
const CITY = `${HEAD}
#define HERO
#define BODIES 1
${BODY}${LIGHT}
uniform float An, Tw, Gz, Kl; uniform vec4 M1, M2; // bend of the city, twist, way along the street, mirror pieces; two lights at the hands
const float S=6.,H=8.2,W=4.734;
const vec3 OR=vec3(1.,.47,.10);
vec4 cityP(vec3 p){ // place -> street coordinates of the piece it stands on
 p/=S;float a=Tw*p.z*.035;p.xy=mat2(cos(a),-sin(a),sin(a),cos(a))*p.xy;p.y+=H;float cx=cos(An),sx=sin(An),hx=cos(An*.5),hy=sin(An*.5),k=0.;vec2 q=vec2(abs(p.x),p.y);
 for(int i=ZERO;i<3;i++){vec2 r=q-vec2(W,0.);if(dot(r,vec2(hx,hy))>0.){q=vec2(cx*r.x+sx*r.y,-sx*r.x+cx*r.y)-vec2(W,0.);k+=1.;}else break;}
 return vec4(abs(q.x),q.y,p.z-Gz,k);}
vec4 tall(vec2 c){vec2 h=vec2(h2(c*1.7+3.),h2(c+31.));float b=1.3+4.2*h.x*h.x+.9*h.y;if(h2(c+7.)>.93)b+=1.3;return vec4(b,h,0.);}
const float C=W*.5;
vec2 city(vec3 p,out vec4 q,out vec2 id){q=cityP(p);if(q.y>7.6){id=vec2(0);return vec2(q.y-7.2,0.);}float gx=q.x/C;id=vec2(floor(gx),floor(q.z/C));vec2 f=vec2(fract(gx)-.5,fract(q.z/C)-.5)*C;vec4 b=tall(id);float d=q.y,m=30.;
 vec2 hw=vec2(C*.5-.34);float lo=b.x*(.55+.3*b.y),d1=box(vec3(f.x,q.y-lo*.5,f.y),vec3(hw.x,lo*.5,hw.y),.02);float d2=box(vec3(f.x,q.y-b.x*.5,f.y),vec3(hw.x*(.55+.25*b.z),b.x*.5,hw.y*(.62+.2*b.y)),.02);
 float d3=length(f)-.013;d3=max(d3,q.y-b.x-.9*step(.6,b.z));d3=min(d3,max(abs(f.x)-.22,max(abs(f.y)-.22,q.y-b.x-.25)));
 float e=min(min(d1,d2),d3);if(e<d){d=e;m=31.;}
 vec2 g=C*.5-abs(f);float lim=min(g.x,g.y)+.31;return vec2(min(d,lim),d<=lim?m:0.);}
vec3 sky(vec3 d){float y=d.y;vec3 c=mix(vec3(1.25,.62,.30),vec3(.10,.17,.34),smoothstep(-.12,.62,y));c=mix(c,vec3(1.,.62,.46),.6*smoothstep(.45,.75,fbm(d.xy*vec2(2.2,6.)+3.))*smoothstep(.7,.0,y));return c+vec3(1.,.62,.3)*.9*pow(max(dot(d,normalize(vec3(-.28,.10,-1.))),0.),24.);}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd0=rayAt(uv);vec2 uw=uv;
 if(Kl>.001){float r=length(uv),a=atan(uv.y,uv.x),n=6.28318/10.,b=mod(a+T*.00006+n*.5,n)-n*.5;vec2 k=r*vec2(cos(abs(b)-.12),sin(abs(b)-.12));float pr=r*cos(b);float e=step(.70,pr)*step(.5,Kl);if(pr>1.12){b=mod(a-T*.00005,n)-n*.5;k=r*.8*vec2(sin(abs(b)+.3),cos(abs(b)+.3));}uw=mix(uv,k,e);}
 vec3 rd=normalize(Cm*vec3(uw,F)),c;float t=.3;vec4 q;vec2 id;bool hit=false;float m=0.;
 Hit b=trace(ro,rd0,60.,vec3(0),0.,vec3(0),0.);
 if(b.t>60.){for(int i=ZERO;i<110;i++){vec2 h=city(ro+rd*t,q,id);if(h.y>0.&&h.x<.0016*t/S){hit=true;m=h.y;break;}t+=max(h.x,.004)*S*.93;if(t>330.)break;}
  vec3 hz=mix(vec3(.62,.30,.15),vec3(.13,.19,.36),smoothstep(-.45,.6,rd.y));if(!hit){c=mix(hz,sky(rd),smoothstep(150.,330.,t)*smoothstep(-.05,.01,rd.y));t=330.;}
  else{vec3 p=ro+rd*t;vec2 f=vec2(fract(q.x/C)-.5,fract(q.z/C)-.5)*C;vec3 al=vec3(.2),em=vec3(0);vec4 z;vec2 y;float e=.02*S*(.5+t*.01);vec3 n;n=vec3(0);for(int i=ZERO;i<4;i++){vec3 s=2.*vec3(((i+3)>>1)&1,(i>>1)&1,i&1)-1.;n+=s*city(p+s*e*.2,z,y).x;}n=normalize(n);
   vec4 tb=tall(id);vec2 hw=vec2(C*.5-.34);if(q.y>tb.x*(.55+.3*tb.y)-.02)hw*=vec2(.55+.25*tb.z,.62+.2*tb.y);vec2 sd=abs(f)-hw;bool ro1=m>30.5&&max(sd.x,sd.y)<-.02;
   if(m<30.5){float l=min(abs(f.x),abs(f.y));vec2 g=C*.5-abs(f);float rx=min(g.x,g.y);al=vec3(.045)+.14*step(.22,rx);al+=.30*step(abs(rx-.004),.006)*step(.5,fract((g.x<g.y?q.z:q.x)*5.));float lane=g.x<g.y?q.z:q.x;float car=step(.80,h2(vec2(floor(lane*4.+T*.0012*(g.x<g.y?1.:-1.)),id.x+id.y*3.)))*smoothstep(.05,.03,abs(rx-.11));em+=car*mix(vec3(1.,.85,.6),vec3(1.,.12,.05),step(.5,h2(id+2.)))*1.4;}
   else{vec2 u=vec2(sd.x>sd.y?f.y:f.x,q.y);vec2 cell=vec2(8.,9.);vec2 g=fract(u*cell)-.5,i2=floor(u*cell);float fl=step(abs(g.x),.30)*step(abs(g.y),.34);float st=tall(id).y;vec3 wall=st<.35?vec3(.40,.30,.22):st<.7?vec3(.30,.17,.12):vec3(.22,.24,.28);wall*=.75+.4*n2(u*22.)+.1*step(.45,abs(g.y));float gr=1.-smoothstep(60.,170.,t);
    float lt=step(.66,h2(i2+id*17.));vec3 gl=mix(vec3(.035,.05,.07),vec3(1.1,.62,.22)*(.5+.8*h2(i2+5.)),lt);al=mix(wall*.72,mix(wall,gl*.25,fl),gr);em+=fl*lt*gl*.75*gr+(1.-gr)*vec3(.22,.12,.05)*.5;em+=fl*(1.-lt)*sky(reflect(rd,n))*.16*gr;if(ro1){al=vec3(.16,.14,.13)*(.6+.6*n2(f*9.));em*=0.;}}
   vec3 L=normalize(vec3(-.5,.35,-.55));float ht=clamp(q.y/4.,0.,1.);vec3 L2=normalize(vec3(.45,.5,.7));c=al*(vec3(1.5,.82,.42)*1.7*max(dot(n,L),0.)*(.35+.65*ht)+vec3(.40,.55,.85)*.95*max(dot(n,L2),0.)*(.4+.6*ht)+vec3(.26,.27,.36)*(.35+.65*ht))+em;
   vec3 m1=M1.xyz-p;c+=al*OR*(M1.w+M2.w)*160./(80.+dot(m1,m1));
   c*=.35+.65*smoothstep(.0,1.6,q.y);float a=1.-exp(-max(t-45.,0.)*.0075);c=mix(c,hz,a);}
  if(Kl>.001&&uw!=uv)c*=1.06; float r=length(uv),bb=mod(atan(uv.y,uv.x)+T*.00006+.314,.62832)-.314;float ed=r*cos(bb);float e2=smoothstep(.007,.0,abs(ed-.70))+smoothstep(.004,.0,abs(bb)*r)*step(.70,ed)*step(ed,1.12)*.7+smoothstep(.006,.0,abs(ed-1.12));c+=Kl*e2*vec3(1.,.75,.5)*.5;c*=1.-.35*Kl*smoothstep(.06,.0,ed-.70)*step(.70,ed);
 }else{t=b.t;vec3 p=ro+rd0*t,n=b.n,cc=(p-J[13])*B[1],hp=(p-J[15])*B[2],qq=(p-J[12])*B[0],al;float sp=.14,gl=16.;m=b.m;vec3 em=vec3(0);
  if(m<1.5){al=vec3(.022,.060,.098)*(.7+.5*n3(p*36.));float st=smoothstep(.004,.0,abs(abs(cc.x)-.034-.10*max(cc.y+.02,0.)))*step(0.,cc.z);al=mix(al,vec3(.18,.10,.04),st);if(qq.y<-.0)al*=.8+.35*step(.5,fract(atan(qq.x,qq.z)*4.));float e=length(cc.xy-vec2(0,.045));if(e<.036&&cc.z>0.){al=vec3(.55,.34,.07);sp=1.3;gl=40.;if(abs(cc.y-.045)<.011*(1.-pow(cc.x/.03,2.)))em=vec3(.12,1.,.35)*1.5;}}
  else if(m<2.5){al=vec3(.50,.31,.225)*(.88+.2*n3(hp*90.));al=mix(al,vec3(.36,.15,.12),smoothstep(.02,.0,length((hp-vec3(0,-.061,.094))*vec3(.8,1.6,1.)))*.6);sp=.28;gl=24.;}
  else if(m<5.9){al=vec3(.028,.022,.020);if(m<5.1&&hp.y<.035&&abs(hp.x)>.055)al=vec3(.20,.20,.21);sp=.45;gl=28.;}
  else if(m<6.5){al=vec3(.12,.065,.035);sp=.4;}else if(m<8.5){al=vec3(.17,.085,.035)*(.6+.6*step(.3,fract(qq.y*38.)));sp=.4;}
  else{float bk=dot(n,normalize(vec3(cc.x,0.,cc.z+.0001)*mat3(1)));al=vec3(.36,.012,.018)*(.75+.5*n3(p*18.));vec3 o=B[1]*normalize(vec3(cc.x,0.,cc.z-.02));if(dot(n,o)<0.){al=vec3(.20,.012,.05);vec2 ch=floor(vec2(atan(cc.x,cc.z)*26.,cc.y*26.));al*=.65+.6*mod(ch.x+ch.y,2.);}float bd=smoothstep(.055,.045,min(cc.y+1.12,1e3));al=mix(al,vec3(.50,.30,.07),bd);sp=.22;gl=12.;}
  float a=b.a;vec3 v=-rd0;c=lit(al,sp,gl,n,v,normalize(vec3(-.6,.45,-.5)),vec3(1.5,.82,.45)*2.4)+lit(al,sp,gl,n,v,normalize(vec3(.4,.8,.7)),vec3(.62,.74,1.)*1.5);
  vec3 l=M1.xyz+vec3(0,0,.25)-p;c+=lit(al,sp,gl,n,v,normalize(l),OR*1.5*M1.w/(.18+dot(l,l)));l=M2.xyz+vec3(0,0,.25)-p;c+=lit(al,sp,gl,n,v,normalize(l),OR*1.5*M2.w/(.18+dot(l,l)));
  c+=vec3(1.,.6,.3)*.5*pow(1.-max(dot(n,v),0.),3.5);c=c*a+al*a*vec3(.26,.27,.36)+em;}
 O=vec4(film(c*c*(1.3/(c+.24))),1);}`;
const G = await film3d({ city: CITY });

const AIR = { fL: [0.1, 0.16, -0.05], fR: [-0.12, 0.34, -0.22], kL: [0.2, 0, 1], kR: [-0.3, 0.1, 1], tL: [0.2, 0.7], tR: [-0.2, 0.9] };
const MAGE = [
    [0, { at: [0.2, 1.1, 0], yaw: 0.5, hip: [0, 1.0, 0], hipT: [0, 0.1, 0], chest: [0.1, 0.1, 0], head: [-0.2, 0.15, 0], hL: [0.45, 0.95, 0.1], hR: [-0.45, 0.95, 0.1], eL: [1, 0, -0.5], eR: [-1, 0, -0.5], nL: [0, 0, 1], nR: [0, 0, 1], curl: [0.2, 0.2], ...AIR }],
    [500, { at: [0.08, 0.1, 0], yaw: 0.35, hip: [0, 0.98, 0], chest: [0.05, 0.08, 0], head: [-0.2, 0.1, 0], hL: [0.5, 1.2, 0.35], hR: [-0.34, 1.35, 0.4], eL: [1, -0.4, 0], eR: [-1, -0.4, 0], nL: [0, 0, 1], nR: [0, 0, 1], dL: [0, 0.6, 0], dR: [0, 0.6, 0], curl: [0.1, 0.1], ...AIR }],
    [1000, { at: [0, 0.0, 0], yaw: -0.2, hip: [0, 0.98, 0], chest: [-0.1, 0.05, 0.1], head: [0, 0.05, 0], hL: [0.34, 1.62, 0.36], hR: [-0.52, 1.12, 0.36], eL: [1, 0, 0], eR: [-1, -0.2, 0], nL: [0, 0, 1], nR: [0, 0, 1], dL: [0, 0.6, 0], dR: [0, 0.6, 0], curl: [0.1, 0.1], ...AIR }],
    [1550, { at: [0, 0.05, 0], yaw: 0.2, hip: [0, 0.98, 0], chest: [0.1, 0.1, -0.08], head: [0, 0.08, 0], hL: [0.5, 1.15, 0.34], hR: [-0.36, 1.6, 0.34], eL: [1, -0.2, 0], eR: [-1, 0, 0], nL: [0, 0, 1], nR: [0, 0, 1], dL: [0, 0.6, 0], dR: [0, 0.6, 0], curl: [0.1, 0.1], ...AIR }],
    [1960, { at: [0, 0.1, 0], yaw: 0, hip: [0, 0.97, 0], chest: [0, 0.2, 0], head: [0, -0.05, 0], hL: [0.14, 1.24, 0.3], hR: [-0.14, 1.28, 0.32], eL: [1, -0.5, -0.2], eR: [-1, -0.5, -0.2], nL: [0, 0, 1], nR: [0, 0, 1], dL: [0, 0.8, 0], dR: [0, 0.8, 0], curl: [0.15, 0.15], ...AIR }],
    [HIT, { at: [0, 0.08, 0], yaw: 0, hip: [0, 0.98, 0], chest: [0, -0.05, 0], head: [0, 0.02, 0], hL: [0.6, 1.34, 0.28], hR: [-0.6, 1.34, 0.28], eL: [0.6, -1, -0.4], eR: [-0.6, -1, -0.4], nL: [0, 0, 1], nR: [0, 0, 1], dL: [0, 0.9, 0], dR: [0, 0.9, 0], curl: [0.05, 0.05], ...AIR }],
    [4300, { at: [0, 0.16, 0], yaw: 0.05, hip: [0, 0.98, 0], chest: [0, 0, 0], head: [0, 0.06, 0], hL: [0.56, 1.28, 0.3], hR: [-0.56, 1.3, 0.3], eL: [0.6, -1, -0.4], eR: [-0.6, -1, -0.4], nL: [0, 0, 1], nR: [0, 0, 1], dL: [0, 0.9, 0], dR: [0, 0.9, 0], curl: [0.1, 0.1], ...AIR }],
];
/** Two drawings that turn against each other: part 0 = outer rings with signs, 1 = squares and star. */
const wheel = (S, part) => S.bake("wheel" + part, 420, 420, (c) => {
    const r = rng(9 + part), ring = (R, w) => { c.lineWidth = w; c.beginPath(); c.arc(0, 0, R, 0, TAU); c.stroke(); }, gon = (n, R, a, w) => { c.lineWidth = w; c.beginPath(); for (let i = 0; i <= n; i++) c.lineTo(Math.cos(a + (i / n) * TAU) * R, Math.sin(a + (i / n) * TAU) * R); c.closePath(); c.stroke(); };
    c.globalCompositeOperation = "lighter"; for (const [col, k] of [["rgba(255,96,12,.38)", 4], ["#ffa03c", 1.5], ["#fff0b8", 0.55]]) {
        c.strokeStyle = col; const q = rng(31);
        if (part === 0) { ring(202, 2.4 * k); ring(190, 1 * k); ring(160, 1.8 * k); for (let i = 0; i < 40; i++) { c.save(); c.rotate((i / 40) * TAU); c.translate(0, -175); c.lineWidth = 1.2 * k; c.beginPath(); for (let j = 0; j < 4; j++) { const x = (q() - 0.5) * 14, y = (q() - 0.5) * 18; j ? c.lineTo(x, y) : c.moveTo(x, y); } c.stroke(); c.restore(); } for (let i = 0; i < 8; i++) { c.save(); c.rotate((i / 8) * TAU); c.lineWidth = 1.3 * k; c.beginPath(); c.arc(0, -160, 17, 0, Math.PI); c.stroke(); c.restore(); } }
        else { gon(4, 158, 0, 1.6 * k); gon(4, 158, Math.PI / 4, 1.6 * k); ring(112, 1.4 * k); gon(3, 112, 0.2, 1.1 * k); gon(3, 112, 0.2 + Math.PI, 1.1 * k); ring(56, 1.6 * k); ring(48, 0.8 * k); gon(6, 48, 0, 1 * k); for (let i = 0; i < 12; i++) { const a = (i / 12) * TAU; c.lineWidth = 1 * k; c.beginPath(); c.moveTo(Math.cos(a) * 57, Math.sin(a) * 57); c.lineTo(Math.cos(a) * 111, Math.sin(a) * 111); c.stroke(); } ring(14, 1.4 * k); }
    } r();
}, 1.2);

export default {
    id: "film-mirror-city", dur: 4300, hit: HIT, hold: 90, prepare: () => G.prepare(),
    /** The title, painted on the first frame (still see-through then), so no later frame waits for it. */
    word: (S) => wordPic(S, "str", { font: "600 $px 'Trajan Pro', 'Cinzel', 'Palatino Linotype', P052, Georgia, serif", size: 136, sx: 1.04, gap: 26, max: 0.84, face: [[0, "#fff6d4"], [0.4, "#f2c463"], [0.52, "#9a5a14"], [0.6, "#e8ad4a"], [1, "#8a4c10"]], edge: [[0, "#fff3cc"], [1, "#4a2406"]], edgeW: 2, deep: [0, 6, 6], side: ["#5c300a", "#140802"] }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); wheel(S, 0); wheel(S, 1); }
        const { ctx, g } = S, after = t - HIT, beat = after >= 0 ? Math.exp(-after / 150) : 0, p = pose(perform(t, MAGE), 4, 0, 0.62);
        const P = keys(t, [[0, [1.2, 2.6, 7.5]], [600, [0.9, 0.9, 6.0], ease.out2], [HIT, [0, 0.72, 4.0], ease.inOut], [4300, [-0.2, 1.0, 4.6], ease.out2]]), A = keys(t, [[0, [0, 1.5, 0]], [600, [0, 1.15, 0]], [HIT, [0, 1.22, 0]], [2900, [0, 0.92, 0]], [4300, [0, 0.9, 0]]]);
        const cam = camera([P[0] + beat * 0.04 * Math.sin(t * 0.11), P[1] + beat * 0.04 * Math.sin(t * 0.17), P[2]], A, keys(t, [[0, 2.3], [700, 1.8], [HIT, 1.6], [4300, 1.95]]), keys(t, [[0, 0.16], [700, 0.02], [1500, -0.07], [HIT, 0], [4300, 0.08]]));
        const lg = seg(t, 480, 900, ease.out2), h = [p.joint(2), p.joint(5)].map((q, i) => add(add(q, [p.B[(3 + i) * 9 + 6], p.B[(3 + i) * 9 + 7], p.B[(3 + i) * 9 + 8]], 0.16), [0, 0.06, 0.06]));
        const bend = (Math.PI / 3) * (seg(t, 350, 1900, ease.inOut) * 0.9 + 0.1 * seg(t, 1980, HIT + 40, ease.in2) + 0.02 * Math.sin(after * 0.012) * beat);
        if (!G.put(S, ctx, "city", { ...cam.vals, ...cast(p), An: bend, Tw: keys(t, [[0, 0], [900, 0], [HIT, 0.35], [4300, 1.3, ease.out2]]), Gz: t * 0.0012 + 2.6 * seg(t, HIT, 4300, ease.out2) + 1, Kl: seg(t, HIT, HIT + 160), M1: [...h[0], lg * (1 + beat)], M2: [...h[1], lg * (1 + beat)] })) plain(S, "#26365e", "#d58a4c");
        // circles of light in the air
        const disc = (at, R, yaw, pitch, k, a, sp) => {
            if (k <= 0 || a <= 0) return; const m = turn(yaw, pitch), o = cam.toScreen(at), x = cam.toScreen(add(at, mul(m, [R, 0, 0]))), y = cam.toScreen(add(at, mul(m, [0, R, 0]))); if (o[2] < 0.3) return;
            for (const c of [ctx, g]) { c.save(); c.globalCompositeOperation = "lighter"; c.transform((x[0] - o[0]) / 200, (x[1] - o[1]) / 200, (y[0] - o[0]) / -200, (y[1] - o[1]) / -200, o[0], o[1]); for (const part of [0, 1]) { const q = clamp(k * 1.5 - part * 0.4); if (q <= 0) continue; c.save(); c.rotate((part ? -1 : 0.7) * sp * t * 0.001); if (q < 1) { c.beginPath(); c.moveTo(0, 0); c.arc(0, 0, 230, -Math.PI / 2, -Math.PI / 2 + TAU * q); c.closePath(); c.clip(); } c.globalAlpha = a * (c === g ? 0.5 : 1) * (0.9 + 0.1 * Math.sin(t * 0.03 + part)); c.drawImage(wheel(S, part), -210, -210, 420, 420); c.restore(); } c.restore(); }
        };
        const k1 = seg(t, 480, 1050), k2 = seg(t, 620, 1200);
        disc(h[0], 0.36 + 0.05 * beat, 0.25, 0, k1, 0.95, 2.2); disc(h[1], 0.36 + 0.05 * beat, -0.25, 0, k2, 0.95, -2.2);
        if (after > -60) { const q = seg(after, -60, 420, ease.out3); S.beam((c) => c.ellipse(0, -60, 80 + q * 1150, 80 + q * 1150, 0, 0, TAU), "#ff8a2a", 9 * (1 - q) + 0.5, 0.85 * (1 - q), "#fff0c8"); }
        for (const [i, q] of h.entries()) { const s = cam.toScreen(q); for (const c of [ctx, g]) { c.save(); c.globalCompositeOperation = "lighter"; c.lineCap = "round"; for (let j = 0; j < 60 * S.I * lg; j++) { const L = 300 + 300 * hash(j + i * 50), u = ((t + hash(j) * 800) % L) / L, n = Math.floor((t + hash(j) * 800) / L), a = hash(j * 7 + n + i) * TAU, R = (0.36 * 500 * 1.6) / s[2], x = s[0] + Math.cos(a) * R * (1 + u * 0.8), y = s[1] + Math.sin(a) * R * (1 + u * 0.8) + 60 * u * u, d = a + (i ? -1.4 : 1.4); c.globalAlpha = (1 - u) * 0.9; c.strokeStyle = j % 3 ? "#ff8f2e" : "#ffe6a8"; c.lineWidth = c === g ? 3 : 1.8; c.beginPath(); c.moveTo(x, y); c.lineTo(x - Math.cos(d) * 16 * (1 - u), y - Math.sin(d) * 16 * (1 - u)); c.stroke(); } c.restore(); } }
        S.bloom(0.65);
        if (after > 260) this.title(S, t, after);
        S.flash(0.14 * beat, "#ffb060"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.035;
    },
    /** Wide gold letters; each one unfolds like a mirror from the middle. */
    title(S, t, after) {
        const { ctx, g } = S, Y = 290, out = 1 - seg(t, 4080, 4280);
        const T = this.word(S);
        band(S, Y, 180, 0.84 * seg(after, 260, 700) * out, "7,5,12"); const L = T.L, n = L.list.length;
        L.list.forEach((l, i) => {
            const d = Math.abs(i - (n - 1) / 2), k = seg(after, 320 + d * 70, 780 + d * 70, ease.out3); if (k <= 0) return; const a = (l.x - 12 + T.w / 2) / T.w, b = (l.x + l.w + 12 + T.w / 2) / T.w, cx = l.x + l.w / 2, fx = Math.cos((1 - k) * Math.PI * 1.5);
            for (const c of [ctx, g]) { c.save(); c.globalAlpha = out * k * (c === g ? 0.15 + 0.6 * (1 - k) : 1); if (c === g) c.globalCompositeOperation = "lighter"; c.translate(cx, Y); c.scale(fx || 0.01, 1); c.translate(-cx, 0); putWord(c, T, 0, 0, a, b); if (k < 1 && c === ctx) for (const s of [-1, 1]) { c.globalAlpha = out * 0.3 * (1 - k) * k * 3; c.save(); c.scale(1, -1); putWord(c, T, 0, s * 70 * (1 - k), a, b); c.restore(); } c.restore(); }
        });
        const w = L.w / 2 + 70, k = seg(after, 500, 1100, ease.out3); for (const s of [-1, 1]) for (const c of [ctx, g]) { c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = out * k * (c === g ? 0.4 : 0.9); c.translate(s * w, Y); c.rotate(t * 0.0012 * s); for (const q of [0, 1]) { c.drawImage(wheel(S, q), -48, -48, 96, 96); c.rotate(-t * 0.003 * s); } c.restore(); }
        S.bloom(0.65);
    },
};
