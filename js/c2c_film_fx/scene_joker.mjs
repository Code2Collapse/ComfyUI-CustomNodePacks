/** Joker: the dance on the long stairs, coloured smoke, and a hand of cards that deals the title. */
import { BODY, HEAD, LIGHT, camera, cast, film3d, perform, pose } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { band, plain, pulse } from "./named_kit.mjs";

const HIT = 2050;
const STAIRS = `${HEAD}
#define BODIES 1
${BODY}${LIGHT}
uniform float Bu; // the burst of smoke, 0..1
const vec3 SUN=vec3(-.36,.50,-.79);
float grd(float z){return z>.95?-(z-.95)*.5333:z<-.95?(-z-.95)*.5333+.0:0.;}
float steps(vec2 p){ // p = height, depth. Every step is a corner that fills everything below and behind it
 float u=p.y>0.?.95-p.y:-p.y-.95,o=p.y>0.?0.:.16,d=1e3;float k=floor(u/.3);if(p.y<=0.&&u<0.)d=p.x;
 for(int i=ZERO;i<4;i++){float j=k+float(i)-.0;if(p.y>0.)j=min(j,0.);else j=max(j,0.);vec2 q=max(vec2(j*.3-u,p.x-(.16*j+o)),0.);d=min(d,length(q)>0.?length(q):max(j*.3-u,p.x-(.16*j+o)));}
 return d;}
float rail(vec3 p){float g=grd(p.z),h=p.y-g,ax=abs(p.x)-2.02;float d=length(vec2(ax,(h-.98)*.88))-.03;d=min(d,length(vec2(ax,(h-.52)*.88))-.016);float z=mod(p.z+.75,1.5)-.75;d=min(d,max(length(vec2(ax,z))-.022,h-.98));
 vec3 l=p-vec3(1.72,.53,-3.);return d;}
vec2 world(vec3 p){vec2 r=vec2(steps(p.yz),20.);r.x-=.002;
 float ax=abs(p.x),g=grd(p.z);
 float cb=max(2.2-ax,p.y-g-.34);put(r,cb*.85,21.);                             // curb that follows the stairs
 float wl=2.62-ax;if(p.x>0.)wl=max(wl,p.y-g-2.6+.0);wl=max(wl,p.x>0.?-1e3:p.y-30.);put(r,wl*.9,p.x>0.?22.:23.);   // right: stone wall; left: brick house
 if(p.x>0.)put(r,max(4.4-p.x,-1e3),24.);
 put(r,rail(p),25.);
 vec3 q=p-vec3(-2.02,grd(-4.2),-4.2);float lp=max(length(q.xz)-.04,q.y-3.3);lp=min(lp,cap(q,vec3(0,3.3,0),vec3(.62,3.62,0),.03,.025));lp=min(lp,ell(q-vec3(.66,3.55,0),vec3(.2,.08,.13)));put(r,lp,26.);
 return r;}
vec3 worldN(vec3 p){vec3 n=vec3(0);for(int i=ZERO;i<4;i++){vec3 s=.5773*(2.*vec3(((i+3)>>1)&1,(i>>1)&1,i&1)-1.);n+=s*world(p+s*.002).x;}return normalize(n);}
vec3 sky(vec3 d){float s=max(dot(d,SUN),0.);vec3 c=mix(vec3(1.05,.62,.25),vec3(.20,.30,.36),smoothstep(.05,.75,d.y));c=mix(c,vec3(.52,.50,.40),fbm(d.xy*vec2(3.,7.)+T*.00003)*.7);return c*.7+vec3(1.,.66,.26)*(.35*pow(s,5.)+.9*pow(s,48.));}
vec3 brick(vec2 u,vec3 a,vec3 b){vec2 q=u*vec2(4.4,13.);q.x+=.5*mod(floor(q.y),2.);vec2 i=floor(q),f=fract(q);float m=smoothstep(.0,.07,min(f.x,1.-f.x)*.8)*smoothstep(.0,.14,min(f.y,1.-f.y));return mix(vec3(.12,.115,.10),mix(a,b,h2(i))*(.7+.5*n2(u*30.)),m);}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c;float t=.2,m=0.;bool hit=false;
 for(int i=ZERO;i<110;i++){vec2 h=world(ro+rd*t);if(h.x<.0008*t){hit=true;m=h.y;break;}t+=h.x*.92;if(t>46.)break;}
 float tw=hit?t:60.;vec3 L=SUN,wn=hit?worldN(ro+rd*t):vec3(0,1,0);bool ask=hit&&(wn.y>.2||m>24.5);Hit b=trace(ro,rd,tw,L,8.,ro+rd*t+wn*.01,ask?1.:0.);
 if(b.t<tw){t=b.t;m=b.m;vec3 p=ro+rd*t,n=b.n,hp=(p-J[15])*B[2],q=(p-J[13])*B[1];vec3 al;float sp=.12,gl=16.;
  if(m<1.5){al=vec3(.215,.0095,.013);float tw1=sin((p.x+p.y)*900.);al*=.86+.10*tw1;al*=.8+.4*n3(p*22.);n=normalize(n+.10*(vec3(n3(p*55.),n3(p*55.+9.),n3(p*55.+21.))-.5));}
  else if(m<2.5){bool hd=length(hp-vec3(0,0,.01))<.135;al=vec3(.46,.28,.2);if(hd&&hp.z>-.035){ // white paint, blue diamonds, the red smile
    al=vec3(.80,.78,.73)*(.82+.3*n3(hp*60.));vec2 e=vec2(abs(hp.x)-.0305,hp.y-.013);float dm=abs(e.x)/.0165+abs(e.y)/.037;al=mix(al,vec3(.02,.11,.23),smoothstep(1.08,.92,dm)*step(0.,hp.z));
    float sx=abs(hp.x),sm=length(vec2(sx*.8,hp.y+.0615-sx*sx*11.))-mix(.0125,.0065,smoothstep(.01,.07,sx));sm=max(sm,sx-.07);al=mix(al,vec3(.46,.012,.014),smoothstep(.0022,-.001,sm)*step(0.,hp.z));
    al=mix(al,vec3(.52,.02,.02),smoothstep(.021,.016,length(hp-vec3(0,-.028,.104))));}sp=.28;gl=24.;}
  else if(m<3.5)al=vec3(.045,.20,.14)*(.9+.25*step(.5,fract(q.x*28.)));
  else if(m<4.5){al=mix(vec3(.10,.16,.10),vec3(.40,.26,.09),step(.5,fract((q.x+q.y)*18.)));sp=.4;}
  else if(m<5.1){al=mix(vec3(.02,.14,.045),vec3(.05,.27,.085),n3(hp*vec3(160.,20.,60.)));sp=.7;gl=34.;}
  else if(m<5.9){al=vec3(.48,.012,.014);}
  else if(m<6.5){al=vec3(.075,.032,.018);sp=.8;gl=46.;}
  else if(m<8.5){al=vec3(.56,.31,.028)*(.85+.25*n3(p*40.));}
  else if(m<9.5){al=vec3(.17,.009,.012)*(.85+.3*n3(p*30.));}
  else{vec3 e=hp-vec3(sign(hp.x)*.0305,.011,.0725);al=mix(vec3(.6),vec3(.03,.10,.05),smoothstep(.0068,.006,length(e.xy)));sp=1.5;gl=100.;}
  float a=b.a;vec3 v=-rd;c=lit(al,sp,gl,n,v,L,vec3(1.,.66,.30)*4.4)*(.35+.65*b.s);c+=lit(al,sp,gl,n,v,normalize(vec3(.55,.55,.75)),vec3(.62,.84,.92)*1.75);c+=lit(al,sp,gl,n,v,normalize(vec3(-.9,.25,.45)),vec3(1.,.72,.42)*.95);
  c+=pow(1.-max(dot(n,v),0.),3.5)*vec3(1.,.62,.28)*.45*smoothstep(-.4,.5,dot(n,L));c=c*a+al*a*(vec3(.20,.25,.26)*(.6+.4*n.y));
 }else if(hit){vec3 p=ro+rd*t,n=wn;vec3 al;float g=grd(p.z),wet=0.,em=0.;
  if(m<20.5){al=vec3(.215,.20,.175)*(.55+.6*fbm(p.xz*3.+p.y)+.25*n2(p.xz*60.));al*=mix(1.,.55,smoothstep(.035,.0,abs(fract((p.z>0.?.95-p.z:-p.z-.95)/.3)-.0)*.3)*step(.5,n.y)*step(.95,abs(p.z)));al*=1.-.45*smoothstep(1.2,2.2,abs(p.x));wet=smoothstep(.48,.66,fbm(p.xz*1.3+4.))*step(.5,n.y);
    float gm=h2(floor(p.xz*9.));al=mix(al,vec3(.30,.27,.2),step(.985,gm)*step(.5,n.y));}
  else if(m<21.5)al=vec3(.25,.235,.205)*(.5+.7*fbm(p.zy*2.6));
  else if(m<22.5){vec2 q=vec2(p.z,p.y)*vec2(1.5,2.4);q.x+=.5*mod(floor(q.y),2.);vec2 f=fract(q);al=vec3(.23,.215,.18)*(.6+.5*h2(floor(q)))*(.55+.7*fbm(p.zy*5.));al*=.35+.65*smoothstep(0.,.07,min(min(f.x,1.-f.x)*.8,min(f.y,1.-f.y)));
    float gr=smoothstep(.012,.0,abs(abs(fbm(p.zy*1.7+3.)-.5)-.06)-.012)*step(abs(p.y-g-1.35),.7);al=mix(al,mix(vec3(.08,.25,.32),vec3(.42,.10,.16),step(.5,n2(p.zy*.8))),gr*.75);if(n.y>.5)al=vec3(.2,.19,.16);}
  else if(m<24.5){al=brick(p.zy,vec3(.27,.105,.065),vec3(.17,.075,.055));float yy=p.y-floor(g/3.2)*0.,wz=p.z/2.7;vec2 w=vec2((fract(wz)-.5)*2.7,(fract((p.y-.6)/3.)-.5)*3.);vec2 id=vec2(floor(wz),floor((p.y-.6)/3.));float fr=max(abs(w.x)-.56,abs(w.y)-.86);
    if(p.y>g+1.4&&m<23.5||m>23.5){if(fr<.1){al=vec3(.30,.27,.21)*.8;if(fr<0.){float on=step(.60,h2(id+3.));float bar=step(.03,abs(w.x))*step(.03,abs(w.y));al=vec3(.02,.028,.03);em=on*bar*(.35+.65*n2(w*3.+id*7.))*step(h2(floor(w*vec2(3.,1.))+id),.8);c=sky(reflect(rd,n))*.25;wet=.5*(1.-on);}}}}
  else if(m<25.5){al=vec3(.055,.085,.075);wet=.35;}else{al=vec3(.04);em=step(p.y,grd(-4.2)+3.53)*step(.4,-n.y)*6.;}
  float s=b.s;float sun=smoothstep(-.6,.8,p.x*.35-p.z*.22+.35);   // the house keeps the left side dark
  c=al*(vec3(1.,.64,.29)*4.2*max(dot(n,L),0.)*s*mix(.28,1.,sun)*(1.-.65*smoothstep(6.,11.,t)*step(m,20.5))+vec3(.30,.40,.44)*(.55+.45*n.y)+vec3(.55,.42,.28)*.35*max(n.z,0.));
  if(n.y>.5){float oc=1.;for(int a=ZERO;a<2;a++){vec3 ft=J[8+a*3];oc*=1.-.7*exp(-dot((p-ft).xz,(p-ft).xz)*20.)*smoothstep(.45,.06,ft.y-p.y);}c*=oc;}
  c+=wet*(.03+.6*pow(1.-max(dot(n,-rd),0.),4.))*sky(reflect(rd,normalize(n+.05*(n2(p.xz*14.)-.5))))*1.3;c+=em*vec3(1.,.60,.22)*1.25;
 }else{c=sky(rd);float a=rd.x/-rd.z,h=rd.y/-rd.z;for(int i=ZERO;i<2;i++){float k=float(i),q=a*(9.-4.*k)+k*3.;float H=.50-.04*k+.16*h1(floor(q)+k*9.)+.02*step(.5,h1(floor(q*4.)));if(h<H)c=mix(c,mix(vec3(.45,.33,.2),vec3(.15,.16,.15),k*.7),.85);}t=40.;}
 c=mix(c,vec3(.62,.43,.24)*(.5+1.1*pow(max(dot(rd,SUN),0.),3.)),(1.-exp(-max(t-6.5,0.)*.026))*.85);
 // smoke: thin sheets in front of and behind him
 vec4 sm=vec4(0);for(int i=ZERO;i<9;i++){float k=float(i),z=1.5-k*.62,tt=(z-ro.z)/rd.z;if(tt<0.||tt>t)continue;vec3 p=ro+rd*tt;float g=grd(p.z),h=p.y-g,T1=T*.00035;vec2 q=vec2(p.x*.75+k*7.3,h*.62-T1*(1.2+.3*k)-Bu*1.1);q+=.55*vec2(n2(q*1.4+T1),n2(q*1.4+9.-T1));float d=fbm(q*1.25);
  float side=abs(p.x+.1*sin(k)),R0=mix(1.5,.95,Bu);float dn=smoothstep(.40,.78,d)*smoothstep(R0-.75,R0+.5,side)*smoothstep(mix(1.3,3.7,Bu),.1,h)*mix(.3,1.,Bu);if(z>.3)dn*=.5;
  vec3 s=mix(vec3(.60,.05,.05),vec3(.05,.34,.22),smoothstep(-.5,.5,p.x+.6*sin(k*2.)));s=mix(s,vec3(.95,.60,.28),.32*smoothstep(.5,.8,d))*(.55+1.1*d);float a=clamp(dn*.75,0.,1.);sm.rgb+=(1.-sm.a)*a*s;sm.a+=(1.-sm.a)*a;}
 c=c*(1.-sm.a)+sm.rgb;
 float gd=pow(max(dot(rd,SUN),0.),3.);vec2 sd=uv-vec2(-.75,1.5);float ry=fbm(vec2(sd.x/sd.y*9.,T*.00012));c+=vec3(1.,.62,.28)*smoothstep(.35,.75,ry)*.16*smoothstep(-.9,.8,uv.y)*(1.-.5*sm.a);
 O=vec4(film(c*c*(1.05/(c+.28))*1.5),1);}`;
const G = await film3d({ stairs: STAIRS });

const DANCE = [
    [0, { at: [0.12, 0, 0.1], yaw: -0.55, hip: [-0.05, 0.96, 0], hipT: [-0.1, 0, 0.1], chest: [-0.15, 0.02, -0.14], head: [0.4, -0.15, 0.15], hL: [0.62, 1.35, 0.1], hR: [-0.6, 1.2, 0.1], eL: [0.5, -1, -0.5], eR: [-0.5, -1, -0.5], nL: [0, -1, 0.2], nR: [0, -1, 0.2], fL: [0.2, 0.12, 0.2], fR: [-0.12, 0.09, -0.02], tL: [0.4, 0.3], tR: [-0.4, 0], curl: [0.2, 0.25] }],
    [430, { at: [0.08, 0, 0.1], yaw: -0.2, hip: [-0.1, 0.93, 0], hipT: [0, -0.1, 0.18], chest: [0.1, -0.08, -0.3], head: [0.1, -0.2, 0.2], hL: [0.5, 1.75, 0.15], hR: [-0.64, 1.02, 0.15], eL: [0.8, -0.6, -0.4], eR: [-0.5, -0.6, -1], nL: [-0.4, 0, 1], nR: [0, -1, 0.3], fL: [0.36, 0.52, 0.62], fR: [-0.1, 0.09, -0.02], kL: [0.7, 0.6, 1], tL: [0.5, 0.5], tR: [-0.4, 0], curl: [0.15, 0.3] }],
    [820, { at: [0, 0, 0.12], yaw: 0.5, hip: [0.05, 0.9, 0], hipT: [0, 0.05, -0.14], chest: [-0.2, 0.12, 0.22], head: [-0.3, 0.16, -0.2], hL: [0.66, 1.1, 0.18], hR: [-0.3, 1.8, 0.2], eL: [0.4, -0.8, -1], eR: [-1, -0.4, -0.2], nL: [0, -1, 0.3], nR: [0.2, 0, 1], fL: [0.14, 0.09, 0.15], fR: [-0.26, 0.12, -0.22], tL: [0.4, 0], tR: [-0.5, 0.5], curl: [0.25, 0.15] }],
    [1250, { at: [-0.04, 0, 0.12], yaw: 3.0, hip: [0, 0.97, 0], chest: [0.2, 0.0, 0.06], head: [0.4, -0.05, 0], hL: [0.46, 1.3, 0.28], hR: [-0.46, 1.36, 0.26], eL: [1, -0.4, -0.3], eR: [-1, -0.4, -0.3], nL: [-0.6, -0.8, 0], nR: [0.6, -0.8, 0], fL: [0.08, 0.14, 0.05], fR: [-0.08, 0.16, 0.0], tL: [0.3, 0.6], tR: [-0.3, 0.6], curl: [0.3, 0.3] }],
    [1650, { at: [0, 0, 0.1], yaw: 5.6, hip: [0.02, 0.9, 0], chest: [0.1, 0.25, 0.1], head: [0.3, 0.2, 0], hL: [0.4, 1.0, 0.3], hR: [-0.4, 1.0, 0.3], eL: [1, -0.2, -0.5], eR: [-1, -0.2, -0.5], nL: [-0.6, -0.6, 0.3], nR: [0.6, -0.6, 0.3], fL: [0.14, 0.09, 0.1], fR: [-0.14, 0.14, -0.14], tL: [0.4, 0], tR: [-0.4, 0.5], curl: [0.4, 0.4] }],
    [HIT, { at: [0, 0, 0.1], yaw: 6.22, hip: [-0.07, 0.96, 0.05], hipT: [0, -0.22, 0.12], chest: [0.05, -0.36, -0.12], head: [0.05, -0.42, -0.1], hL: [0.7, 1.72, 0.0], hR: [-0.72, 1.6, 0.0], eL: [0.5, -1, -0.3], eR: [-0.5, -1, -0.3], nL: [0, 0.5, 1], nR: [0, 0.5, 1], fL: [0.22, 0.5, 0.42], fR: [-0.12, 0.09, 0], kL: [0.5, 0.7, 1], tL: [0.4, 0.75], tR: [-0.4, 0], curl: [0.08, 0.08] }],
    [2700, { at: [0, 0, 0.1], yaw: 6.2, hip: [-0.06, 0.95, 0.03], hipT: [0, -0.12, 0.08], chest: [0.05, -0.24, -0.1], head: [0.02, -0.16, -0.12], hL: [0.74, 1.6, 0.05], hR: [-0.75, 1.5, 0.05], eL: [0.5, -1, -0.3], eR: [-0.5, -1, -0.3], nL: [0, 0.4, 1], nR: [0, 0.4, 1], fL: [0.24, 0.36, 0.36], fR: [-0.12, 0.09, 0], kL: [0.5, 0.5, 1], tL: [0.4, 0.6], tR: [-0.4, 0], curl: [0.1, 0.1] }],
    [4100, { at: [0, 0, 0.1], yaw: 6.36, hip: [-0.04, 0.96, 0.02], hipT: [0, -0.06, 0.06], chest: [-0.05, -0.12, -0.14], head: [-0.1, 0.06, -0.1], hL: [0.72, 1.42, 0.12], hR: [-0.73, 1.48, 0.1], eL: [0.5, -1, -0.4], eR: [-0.5, -1, -0.4], nL: [0, 0.2, 1], nR: [0, 0.2, 1], fL: [0.22, 0.15, 0.24], fR: [-0.12, 0.09, 0], tL: [0.4, 0.3], tR: [-0.4, 0], curl: [0.15, 0.15] }],
];

const RED = "#9c1016", INK = "#17120f", SUITS = ["♠", "♥", "♣", "♦"];
const paper = (c, w, h, seed) => { const g = c.createLinearGradient(-w / 2, -h / 2, w / 2, h / 2); g.addColorStop(0, "#fbf3dc"); g.addColorStop(0.6, "#eadbb6"); g.addColorStop(1, "#c9b184"); c.fillStyle = g; c.beginPath(); c.roundRect(-w / 2, -h / 2, w, h, w * 0.075); c.fill(); c.save(); c.clip(); for (let i = 0; i < 60; i++) { c.fillStyle = rgba(i % 2 ? "#6b4a22" : "#2b1c10", 0.10 * hash(i + seed)); c.beginPath(); c.ellipse((hash(i * 3 + seed) - 0.5) * w, (hash(i * 5 + seed) - 0.5) * h, 2 + 22 * hash(i + 2) ** 3, 1 + 9 * hash(i + 4) ** 3, hash(i) * 3, 0, TAU); c.fill(); } c.restore(); c.strokeStyle = "rgba(60,38,16,.6)"; c.lineWidth = 1.6; c.beginPath(); c.roundRect(-w / 2, -h / 2, w, h, w * 0.075); c.stroke(); };
/** One card, w x h units: kind -1 = back, -2 = our own laughing face, otherwise a letter. */
function card(S, key, w, h, kind, ch, seed) {
    return S.bake(key, w + 6, h + 6, (c) => {
        paper(c, w, h, seed); const red = seed % 2, col = red ? RED : INK, s = SUITS[seed % 4];
        if (kind === -1) { c.save(); c.beginPath(); c.roundRect(-w * 0.42, -h * 0.44, w * 0.84, h * 0.88, w * 0.05); c.clip(); c.fillStyle = "#7c0d18"; c.fillRect(-w, -h, w * 2, h * 2); c.strokeStyle = "#e7c47a"; c.lineWidth = w * 0.012; for (let i = -20; i < 20; i++) for (const d of [-1, 1]) { c.beginPath(); c.moveTo(i * w * 0.09, -h); c.lineTo(i * w * 0.09 + d * h * 2, h); c.stroke(); } c.fillStyle = "#0f4632"; c.beginPath(); c.ellipse(0, 0, w * 0.26, w * 0.34, 0, 0, TAU); c.fill(); c.lineWidth = w * 0.02; c.stroke(); c.restore(); return; }
        c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = col;
        for (const q of [1, -1]) { c.save(); c.scale(q, q); c.font = `700 ${w * 0.17}px Georgia, 'Times New Roman', serif`; c.fillText(kind === -2 ? "J" : ch, -w * 0.385, -h * 0.415); c.font = `${w * 0.17}px 'Segoe UI Symbol', 'DejaVu Sans', serif`; c.fillText(s, -w * 0.385, -h * 0.315); c.restore(); }
        if (kind === -2) { // a painted smile on the card
            c.fillStyle = "#1f6d3a"; c.beginPath(); for (let i = 0; i < 15; i++) { const a = Math.PI + (i / 14) * Math.PI, R = w * (i % 2 ? 0.36 : 0.27); c.lineTo(Math.cos(a) * R, -h * 0.07 + Math.sin(a) * R * 1.1); } c.fill(); c.fillStyle = "#fffaf0"; c.beginPath(); c.ellipse(0, -h * 0.03, w * 0.235, w * 0.3, 0, 0, TAU); c.fill(); c.fillStyle = "#12416c"; for (const q of [-1, 1]) { c.beginPath(); c.moveTo(q * w * 0.095, -h * 0.15); c.lineTo(q * w * 0.135, -h * 0.07); c.lineTo(q * w * 0.095, h * 0.005); c.lineTo(q * w * 0.055, -h * 0.07); c.fill(); } c.fillStyle = INK; for (const q of [-1, 1]) { c.beginPath(); c.arc(q * w * 0.095, -h * 0.07, w * 0.017, 0, TAU); c.fill(); } c.strokeStyle = RED; c.lineWidth = w * 0.042; c.lineCap = "round"; c.beginPath(); c.moveTo(-w * 0.19, h * 0.0); c.quadraticCurveTo(0, h * 0.165, w * 0.19, h * 0.0); c.stroke(); c.fillStyle = RED; c.beginPath(); c.arc(0, -h * 0.015, w * 0.035, 0, TAU); c.fill(); return; }
        c.font = `900 ${w * 0.98}px 'Bodoni MT Black', 'Playfair Display', 'Bitstream Charter', Georgia, 'Times New Roman', serif`; const m = c.measureText(ch).width, k = Math.min(1, (w * 0.8) / m); c.save(); c.translate(0, h * 0.015); c.scale(k, 1.12); c.fillText(ch, 0, 0); c.restore();
    }, 1.15);
}

const cardW = (S, n) => Math.min(138, (S.w * 0.86) / n - 8);

export default {
    id: "film-joker", dur: 4000, hit: HIT, hold: 90, prepare: () => G.prepare(),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; for (let i = 0; i < 4; i++) card(S, "cf" + i, 110, 154, 0, "AKQ7"[i], i); card(S, "cb", 110, 154, -1, "", 1); card(S, "cj", 110, 154, -2, "J", 2); const n = [...S.text].length, w = cardW(S, n); [...S.text.toUpperCase()].forEach((ch, i) => card(S, "t" + i + ch, w, w * 1.4, 0, ch, i)); card(S, "tb", w, w * 1.4, -1, "", 1); }
        const { ctx, g } = S, after = t - HIT, p = pose(perform(t, DANCE), 2, 0);
        const P = keys(t, [[0, [1.5, 0.1, 6.6]], [1250, [0.7, 0.35, 5.8]], [HIT, [-0.15, 0.4, 5.0], ease.in2], [4000, [-0.5, 0.75, 5.6], ease.out2]]), A = keys(t, [[0, [0.05, 0.95, 0]], [HIT, [0, 0.95, 0]], [2800, [0, 0.62, 0]], [4000, [0, 0.6, 0]]]);
        const beat = after >= 0 ? Math.exp(-after / 130) : 0, cam = camera([P[0] + 0.03 * beat * Math.sin(t * 0.11), P[1] + 0.02 * beat * Math.sin(t * 0.17), P[2]], A, keys(t, [[0, 3.1], [HIT, 3.0], [2800, 2.7], [4000, 2.85]]), keys(t, [[0, 0.05], [1200, -0.04], [HIT, 0.03], [4000, -0.015]]));
        if (!G.put(S, ctx, "stairs", { ...cam.vals, ...cast(p), Bu: after >= 0 ? ease.out3(clamp(after / 900)) : 0.12 * seg(t, 1400, HIT) })) plain(S, "#c98b3c", "#26302c");
        // cards thrown from both hands
        const hands = [cam.toScreen(p.joint(2)), cam.toScreen(p.joint(5))];
        const toss = (i, far) => {
            const t0 = i % 5 ? HIT - 40 + 260 * hash(i + 31) : 350 + i * 40, s = (t - t0) / 1000; if (s < 0 || s > 2.4) return;
            const h = hash(i + 1), side = i % 2, big = far ? 1 : 1 + hash(i + 8) ** 5 * 3.2, dir = (side ? 1 : -1) * (-0.2 + 1.9 * hash(i + 3)), v = (300 + 620 * hash(i + 5)) * big, q = (1 - Math.exp(-1.5 * s)) / 1.5;
            const b = hands[1 - side], x = b[0] + Math.sin(dir) * v * q * 1.2 + Math.sin(s * 5 + i) * 26, y = b[1] - Math.cos(dir * 0.8) * v * q * 1.15 + 430 * big ** 0.5 * s * s; if (y > 620 || Math.abs(x) > S.hw + 120) return;
            const w = 46 * big * (far ? 0.6 : 1), sp = s * (5 + 8 * h) + i, fx = Math.cos(sp), fr = Math.cos(sp) > 0, K = i % 7 === 0 ? card(S, "cj", 110, 154, -2, "J", 2 + (i % 2)) : fr ? card(S, "cf" + (i % 4), 110, 154, 0, "AKQ7"[i % 4], i % 4) : card(S, "cb", 110, 154, -1, "", 1);
            ctx.save(); ctx.translate(x, y); ctx.rotate(h * 6 + s * (h - 0.5) * 7); ctx.transform(Math.max(0.1, Math.abs(fx)), 0.22 * Math.sin(sp), 0, 1, 0, 0); ctx.globalAlpha = clamp((2.4 - s) * 3); ctx.drawImage(K, -w / 2, -w * 0.7, w, w * 1.4); ctx.globalAlpha *= 0.42 * (1 - Math.abs(fx)) + 0.1; ctx.fillStyle = fx > 0 ? "#1a0d05" : "#ffd9a0"; ctx.beginPath(); ctx.roundRect(-w / 2, -w * 0.7, w, w * 1.4, w * 0.07); ctx.fill(); ctx.restore();
        };
        for (let i = 0; i < 64 * S.I; i++) toss(i, i % 3 === 0);
        for (let i = 0; i < 40; i++) { const x = ((hash(i) * S.w + t * 0.03 * (hash(i + 4) - 0.2)) % S.w) - S.hw, y = 500 - ((t * 0.05 * (0.4 + hash(i + 2)) + hash(i + 7) * 1000) % 1000); S.puff(ctx, x, y, 2 + 4 * hash(i + 3), "#ffd79a", 0.5); }
        if (after > 150) this.deal(S, t, after);
        S.bloom(0.6); S.flash(after >= 0 ? 0.14 * Math.exp(-after / 90) : 0, "#ffcf8a"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.05;
    },
    /** The title: one card for each letter, dealt from the left. */
    deal(S, t, after) {
        const { ctx } = S, chars = [...S.text.toUpperCase()], n = chars.length, out = 1 - seg(t, 3780, 3980), w = cardW(S, n), h = w * 1.4, gap = w + 8, Y = 268;
        band(S, Y, 190, 0.6 * seg(after, 150, 500) * out, "8,5,3");
        chars.forEach((ch, i) => {
            if (ch === " ") return; const k = seg(after, 200 + i * 62, 620 + i * 62, ease.out3), x = lerp(-S.hw - 260, (i - (n - 1) / 2) * gap, k), y = Y + lerp(-260, 0, ease.out2(k)) + Math.sin(i * 2.1) * 7 + Math.sin(t * 0.002 + i) * 2, flip = clamp((after - 480 - i * 62) / 200), fx = Math.cos(Math.PI * (1 - flip)), r = lerp(-5, (hash(i + 11) - 0.5) * 0.14, k);
            if (k <= 0) return; const pic = fx > 0 ? card(S, "t" + i + ch, w, h, 0, ch, i) : card(S, "tb", w, h, -1, "", 1);
            ctx.save(); ctx.globalAlpha = out; ctx.translate(x, y - 26 * Math.sin(Math.PI * flip)); ctx.rotate(r); ctx.save(); ctx.globalAlpha = 0.5 * out; ctx.fillStyle = "#000"; ctx.filter = "none"; ctx.beginPath(); ctx.roundRect(-w / 2 + 6, -h / 2 + 9, w, h, w * 0.075); ctx.fill(); ctx.restore(); ctx.scale(Math.max(0.03, Math.abs(fx)), 1); ctx.drawImage(pic, -w / 2 - 3, -h / 2 - 3, w + 6, h + 6); ctx.restore();
        });
    },
};
