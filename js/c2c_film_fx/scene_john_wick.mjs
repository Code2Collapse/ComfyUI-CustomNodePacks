/** John Wick: a fight in a hall of mirrors and neon, one shot into the glass, and a gold coin that becomes part of the title. */
import { BODY, HEAD, LIGHT, camera, cast, film3d, perform, pose } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, rng, seg } from "./lib.mjs";
import { band, canvas, plain, pulse, putWord, wordPic } from "./named_kit.mjs";

const HIT = 2000, SHOTS = [470, 1180, HIT];
const HALL = `${HEAD}
#define BODIES 3
${BODY}${LIGHT}
uniform vec3 Jn;uniform vec4 Mz; // the muzzle: place, light
const vec3 CY=vec3(.06,.62,1.),MA=vec3(1.,.07,.42),AM=vec3(1.,.5,.12);
vec3 tube(float i){float h=h1(i);return h<.5?CY:h<.86?MA:AM;}
vec3 bodyCol(vec3 p,vec3 rd,Hit H){
 vec3 n=H.n;float m=H.m;int k=H.k;vec3 q=(p-J[k*16+13])*B[k*7+1],hp=(p-J[k*16+15])*B[k*7+2];
 vec3 al=vec3(.018,.019,.024);float sp=.16,gl=18.;bool w=k==0;
 if(m<1.5){al=w?vec3(.012,.0125,.016):vec3(.05,.052,.062);float tw=sin(p.y*900.+q.x*600.);al*=1.+.12*tw;float fo=n3(p*vec3(11.,23.,11.)+3.);n=normalize(n+.62*(vec3(n3(p*vec3(13.,27.,13.)),fo,n3(p*vec3(13.,27.,13.)+21.))-.5)+.05*(vec3(n3(p*70.),n3(p*70.+9.),n3(p*70.+21.))-.5));al*=.75+.5*fo;sp=.12;gl=10.;}
 else if(m<2.5){al=vec3(.50,.30,.215);float r=n3(p*95.);al*=.86+.22*r;al=mix(al,vec3(.36,.15,.12),smoothstep(.02,.0,length((hp-vec3(0,-.061,.094))*vec3(.8,1.6,1.)))*.6);al=mix(al,al*vec3(.42,.36,.34),.8*smoothstep(-.026,-.050,hp.y+.25*abs(hp.x)-.35*max(0.,.04-abs(hp.x))*step(hp.y,-.05)*0.)*smoothstep(.40,.60,n3(hp*vec3(230.,150.,230.)))*(w?1.:.45)*step(length(hp),.2));al*=1.-.4*smoothstep(.03,.0,length((vec3(abs(hp.x),hp.yz)-vec3(.032,.012,.08))*vec3(1.,1.4,1.)));
  if(w){al=mix(al,vec3(.24,.02,.015),.8*smoothstep(.5,.62,n3(hp*vec3(60.,24.,60.)+4.))*smoothstep(.01,.04,hp.x)*smoothstep(.06,-.02,hp.y));}sp=.3;gl=26.;}
 else if(m<3.5){al=w?vec3(.62,.62,.66):vec3(.06,.06,.075);}
 else if(m<4.5){al=vec3(.014,.013,.016);sp=.4;gl=34.;}
 else if(m<5.9){float s1=n3(vec3(hp.x*210.,hp.y*9.,hp.z*210.));al=(w?vec3(.026,.018,.014):vec3(.03,.026,.024))*(.45+1.1*s1);n=normalize(n+.45*vec3(s1-.5,0.,s1-.5));sp=.28;gl=14.;}
 else if(m<6.5){al=vec3(.008);sp=1.;gl=70.;}
 else if(m<7.5){al=vec3(.02,.021,.024);sp=1.4;gl=60.;}
 else if(m<9.5)al=w?vec3(.011,.0115,.015):vec3(.035,.036,.045);
 else{vec3 e=hp-vec3(sign(hp.x)*.0305,.011,.0725);float r=length(e.xy);al=mix(vec3(.24,.23,.22),vec3(.03,.015,.01),smoothstep(.0072,.006,r));al*=smoothstep(.0145,.010,abs(e.y)*1.5);sp=1.6;gl=110.;}
 float a=H.a;vec3 c=vec3(0);
 vec3 L[4];L[0]=normalize(vec3(-.9,.28,.42));L[1]=normalize(vec3(.95,.2,.12));L[2]=normalize(vec3(.1,.95,.45));L[3]=normalize(vec3(.1,.4,-1.));
 vec3 I[4];I[0]=CY*1.75+.12;I[1]=MA*3.0+.1;I[2]=vec3(.74,.8,1.)*1.15;I[3]=vec3(.5,.75,1.)*2.2;if(m>1.5&&m<2.5){I[0]*=.72;I[2]=vec3(1.,.86,.74);}
 float fr=pow(1.-max(dot(n,-rd),0.),4.);
 for(int i=ZERO;i<4;i++){float d=max((dot(n,L[i])+.12)/1.12,0.);vec3 h=normalize(L[i]-rd);c+=I[i]*(al*d+sp*pow(max(dot(n,h),0.),gl)*.5*max(dot(n,L[i])+.1,0.)+fr*.12*max(dot(n,L[i])+.3,0.));}
 vec3 l=Mz.xyz-p;float d2=dot(l,l);c+=vec3(1.,.72,.36)*Mz.w*(al*max(dot(n,normalize(l))*.8+.2,0.)+.02)*.9/(.06+d2);
 return c*a+al*vec3(.10,.12,.19)*a;}
vec3 sky(vec3 p,out float gl){ // light tubes of one wall: they stand in the joints of the mirrors
 float z=p.z/1.5,i=floor(z+.5),d=abs(z-i)*1.5;vec3 c=tube(i+sign(p.x)*17.);float on=smoothstep(.02,.1,p.y)*smoothstep(3.14,3.05,p.y);
 gl=0.;vec3 e=c*(5.*smoothstep(.021,.012,d)+.17*exp(-d*13.)+.05*exp(-d*3.5))*on+smoothstep(.011,.006,d)*on*3.;
 float y=min(abs(p.y-3.13),abs(p.y-.05));e+=CY*(3.2*smoothstep(.017,.008,y)+.11*exp(-y*9.));return e;}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c=vec3(0),th=vec3(1);float far=0.;
 for(int b=ZERO;b<5;b++){
  float tx=((rd.x>0.?2.5:-2.5)-ro.x)/rd.x,ty=((rd.y>0.?3.2:0.)-ro.y)/rd.y,tz=((rd.z>0.?9.:-13.)-ro.z)/rd.z;float tp=min(tx,min(ty,tz)),t;
  Hit H=trace(ro,rd,tp,vec3(0),0.,vec3(0),0.);t=H.t;
  float e=min(t,tp);vec3 w=Mz.xyz-ro;float g=dot(w,rd);if(Mz.w>.01&&g>0.&&g<e+.12){float d=length(w-rd*g);c+=th*Mz.w*(vec3(1.,.62,.24)*.012/(.004+d*d*2.2)+vec3(1.,.9,.7)*.0016/(.0004+d*d*d*6.));}
  far+=e;vec3 fog=mix(vec3(.035,.05,.12),vec3(.11,.02,.085),.5+.5*sin(ro.z*.4+rd.x*2.));float f=1.-exp(-e*.035);c+=th*fog*f;th*=1.-f*.75;
  if(t<tp){c+=th*bodyCol(ro+rd*t,rd,H);break;}
  vec3 p=ro+rd*tp,n;float gl;
  if(tp==tx){ // mirror: each sheet of glass hangs a little differently
   c+=th*sky(p,gl);float i=floor(p.z/1.5);if(b==0&&i<-.5){vec3 pc=vec3(p.x,1.2,i*1.5+sign(p.z)*0.),tg=vec3(Jn.x,1.2,Jn.z);pc.z=(floor(p.z/1.5)+.5)*1.5;n=normalize(normalize(tg-pc)-normalize(pc-Cp));n=normalize(vec3(n.x,0.,n.z));th*=1.25;}else n=normalize(vec3(-sign(rd.x),.006*(h1(i+3.)-.5),.10*(h1(i+sign(p.x)*9.)-.5)));
   th*=vec3(.66,.74,.82)*(.94+.06*smoothstep(.0,.03,abs(fract(p.z/1.5)-.5)));
  }else if(tp==ty){n=vec3(0,-sign(rd.y),0);
   if(rd.y<0.){vec2 q=abs(fract(p.xz/1.25)-.5);float j=smoothstep(.494,.499,max(q.x,q.y));float F0=pow(1.+rd.y,5.);
    float sh=1.;for(int k=ZERO;k<3;k++){for(int a=ZERO;a<2;a++){vec3 ft=J[k*16+8+a*3];sh*=1.-.75*exp(-dot((p-ft).xz,(p-ft).xz)*16.)*smoothstep(.5,.06,ft.y);}}
    c+=th*(vec3(.012,.014,.022)*sh+.02*j);vec2 wv=vec2(n2(p.xz*9.),n2(p.xz*9.+31.))-.5;n=normalize(vec3(wv.x*.012,1.,wv.y*.012));th*=(.30+.65*F0)*sh*(1.-.6*j);
   }else{vec2 q=p.xz/vec2(2.5,3.);q.y=fract(q.y)-.5;float d=abs(max(abs(q.x)*1.2,abs(q.y)*2.1)-.75)*1.4;c+=th*(vec3(.8,.9,1.)*2.6*smoothstep(.03,.012,d)+.1*CY*exp(-d*8.));th*=.22;}
  }else{ // the end of the hall: a ring of light in mist
   vec2 q=p.xy-vec2(0,1.62);float r=length(q);if(rd.z<0.){c+=th*(vec3(.16,.34,.6)*.55*exp(-r*r*.5)+vec3(1.,.12,.2)*(5.*smoothstep(.06,.035,abs(r-1.2))+.5*exp(-abs(r-1.2)*6.))+vec3(.7,.85,1.)*(2.2*smoothstep(1.0,.95,r)*(.35+.65*smoothstep(-1.,1.,q.y))));}
   else c+=th*vec3(.02,.02,.035);break;}
  ro=p+n*.002;rd=reflect(rd,n);if(max(th.x,max(th.y,th.z))<.03)break;}
 O=vec4(film(c*1.25),1);}`;

/* the coin: the relief comes from a painted height picture */
const COIN = `${HEAD}
uniform sampler2D emb;uniform vec2 An;
float hgt(vec2 q){return texture(emb,q*.5+.5).r;}
vec3 hall(vec3 d){float a=atan(d.x,-d.z);vec3 c=vec3(.03,.035,.06)+vec3(1.,.82,.55)*1.5*smoothstep(.35,.9,d.y)+vec3(.1,.6,1.)*.9*smoothstep(.84,1.,sin(a*3.+1.))*smoothstep(-.5,.1,d.y)+vec3(1.,.12,.4)*.7*smoothstep(.86,1.,sin(a*2.-1.4));c+=1.8*smoothstep(.05,.0,abs(d.y-.18+.25*d.x));return c+.12*fbm(d.xy*6.);}
void main(){vec2 uv=uvAt()*1.06;float cy=cos(An.x),sy=sin(An.x),cx=cos(An.y),sx=sin(An.y);mat3 M=mat3(cy,0.,-sy,0.,1.,0.,sy,0.,cy)*mat3(1.,0.,0.,0.,cx,sx,0.,-sx,cx);
 vec3 o=vec3(0,0,5.2),r=normalize(vec3(uv,-5.2));vec3 a=o*M,d=r*M;float th=.075;O=vec4(0);
 float t=((d.z>0.?-th:th)-a.z)/d.z;vec2 q=(a+d*t).xy;float s=sign(a.z);vec3 n;bool hit=false;float h=0.,lr=length(q);
 if(t>0.&&lr<1.){hit=true;if(s<0.)q.x=-q.x;vec2 e=vec2(.006,0);h=hgt(q);vec2 g=vec2(hgt(q+e)-hgt(q-e),hgt(q+e.yx)-hgt(q-e.yx));n=normalize(vec3(-g*3.,1.));if(s<0.)n.x=-n.x;n.z*=s;}
 else{float A=dot(d.xy,d.xy),Bq=dot(a.xy,d.xy),C=dot(a.xy,a.xy)-1.,D=Bq*Bq-A*C;if(D>0.){t=(-Bq-sqrt(D))/A;vec3 p=a+d*t;if(abs(p.z)<th){hit=true;n=normalize(vec3(p.xy,0.));float g=sin(atan(p.y,p.x)*110.);n=normalize(n+.35*g*vec3(-p.y,p.x,0.));h=.6;}}}
 if(!hit)return;n=M*n;vec3 R1=reflect(r,n);vec3 F=mix(vec3(1.,.70,.25),vec3(1.,.92,.7),pow(1.-max(dot(n,-r),0.),5.));
 vec3 c=hall(R1)*F*1.25+F*.42*max(dot(n,normalize(vec3(-.5,.7,.7))),0.);c*=.42+.75*h;O=vec4(film(c),1.);}`;
const G = await film3d({ hall: HALL, coin: COIN });

/** Height picture of the coin: rim, beads, laurel, a crowned shield and our own words. */
function emblem() {
    const n = 768, v = canvas(n, n), c = v.getContext("2d"); c.translate(n / 2, n / 2); c.scale(n / 2, n / 2); c.fillStyle = "#5a5a5a"; c.fillRect(-1, -1, 2, 2);
    const ring = (r, w, col) => { c.strokeStyle = col; c.lineWidth = w; c.beginPath(); c.arc(0, 0, r, 0, TAU); c.stroke(); };
    ring(0.955, 0.09, "#e8e8e8"); ring(0.66, 0.012, "#c0c0c0"); for (let i = 0; i < 72; i++) { c.fillStyle = "#cfcfcf"; c.beginPath(); c.arc(Math.cos((i / 72) * TAU) * 0.875, Math.sin((i / 72) * TAU) * 0.875, 0.016, 0, TAU); c.fill(); }
    c.fillStyle = "#f0f0f0"; const word = "FORTIS FORTUNA ADIUVAT  •  OPUS FACTUM  •  "; c.font = "700 .115px Georgia, serif"; c.textAlign = "center"; c.textBaseline = "middle"; [...word].forEach((ch, i) => { c.save(); c.rotate((i / word.length) * TAU); c.translate(0, -0.765); c.fillText(ch, 0, 0); c.restore(); });
    for (const s of [-1, 1]) for (let i = 0; i < 9; i++) { const a = Math.PI / 2 - s * (0.28 + i * 0.27), r = 0.53; c.save(); c.translate(Math.cos(a) * r, Math.sin(a) * r); c.rotate(a - s * (Math.PI / 2 - 0.3)); for (const o of [-1, 1]) { c.save(); c.rotate(o * 0.55); const g = c.createLinearGradient(0, -0.03, 0, 0.03); g.addColorStop(0, "#f4f4f4"); g.addColorStop(1, "#7a7a7a"); c.fillStyle = g; c.beginPath(); c.ellipse(0.075, 0, 0.08, 0.027, 0, 0, TAU); c.fill(); c.restore(); } c.restore(); }
    c.fillStyle = "#b8b8b8"; c.beginPath(); c.moveTo(-0.25, -0.18); c.lineTo(0.25, -0.18); c.lineTo(0.25, 0.08); c.quadraticCurveTo(0.22, 0.32, 0, 0.42); c.quadraticCurveTo(-0.22, 0.32, -0.25, 0.08); c.fill(); c.strokeStyle = "#f6f6f6"; c.lineWidth = 0.026; c.stroke();
    c.strokeStyle = "#f2f2f2"; c.lineWidth = 0.045; c.beginPath(); c.moveTo(-0.15, -0.08); c.lineTo(0.15, 0.25); c.moveTo(0.15, -0.08); c.lineTo(-0.15, 0.25); c.stroke(); c.lineWidth = 0.03; for (const s of [-1, 1]) { c.beginPath(); c.moveTo(s * 0.2, 0.17); c.lineTo(s * 0.08, 0.28); c.stroke(); }
    c.fillStyle = "#f2f2f2"; c.beginPath(); c.moveTo(-0.23, -0.23); c.lineTo(-0.28, -0.43); c.lineTo(-0.13, -0.32); c.lineTo(0, -0.49); c.lineTo(0.13, -0.32); c.lineTo(0.28, -0.43); c.lineTo(0.23, -0.23); c.fill();
    const b = canvas(n, n), q = b.getContext("2d"); q.filter = "blur(2.2px)"; q.drawImage(v, 0, 0); v.width = 1; return b;
}

/* ---------- the fight ---------- */
const AIM = { curl: [0.75, 0.8] };
const WICK = [
    [0, { at: [-0.1, 0, 0], yaw: 0.55, hip: [0, 0.9, 0], hipT: [0, 0.08, 0], chest: [0.15, 0.2, 0], head: [0.5, 0.05, 0], hL: [0.02, 1.36, 0.5], hR: [-0.06, 1.38, 0.5], eL: [1, -0.7, 0], eR: [-1, -0.6, 0], nL: [-1, 0, 0.1], nR: [1, 0, 0], fL: [0.2, 0.09, 0.28], fR: [-0.16, 0.09, -0.3], tL: [0.2, 0], tR: [-0.7, 0], ...AIM }],
    [470, { at: [-0.1, 0, 0], yaw: 0.8, hip: [0, 0.88, 0.03], hipT: [0, 0.1, 0], chest: [0.1, 0.16, 0], head: [0.35, 0.03, 0], hL: [0, 1.44, 0.56], hR: [-0.07, 1.46, 0.57], eL: [1, -0.7, 0], eR: [-1, -0.6, 0], nL: [-1, 0, 0.1], nR: [1, 0, 0], fL: [0.2, 0.09, 0.3], fR: [-0.16, 0.09, -0.32], tL: [0.2, 0], tR: [-0.7, 0], ...AIM }],
    [620, { at: [-0.1, 0, 0], yaw: 0.6, hip: [0, 0.9, 0], chest: [0, 0.05, 0], head: [-0.2, 0, 0], hL: [0.02, 1.42, 0.46], hR: [-0.1, 1.55, 0.46], eL: [1, -0.7, 0], eR: [-1, -0.5, 0], nL: [-1, 0, 0.1], nR: [1, 0, 0], fL: [0.2, 0.09, 0.28], fR: [-0.16, 0.09, -0.3], tL: [0.2, 0], tR: [-0.6, 0], ...AIM }],
    [900, { at: [0.02, 0, 0.05], yaw: -0.75, hip: [0, 0.86, 0], hipT: [0, 0.06, 0.05], chest: [-0.25, 0.12, 0.1], head: [-0.5, 0.05, 0], hL: [0.12, 1.5, 0.48], hR: [-0.3, 1.12, 0.1], eL: [1, -0.5, 0], eR: [-1, -0.2, -0.6], nL: [0, 0, 1], nR: [1, 0, 0.2], fL: [0.17, 0.09, 0.28], fR: [-0.2, 0.09, -0.24], tL: [0.1, 0], tR: [-0.8, 0], curl: [0.5, 0.8] }],
    [1180, { at: [0, 0, 0.05], yaw: -0.95, hip: [0, 0.84, 0.04], hipT: [0, 0.12, 0], chest: [-0.1, 0.2, 0.04], head: [-0.2, 0.06, 0], hL: [0.18, 1.5, 0.36], hR: [-0.08, 1.22, 0.5], eL: [1, -0.5, 0], eR: [-1, -0.4, -0.2], nL: [-0.4, 0, 1], nR: [1, 0, 0], fL: [0.17, 0.09, 0.34], fR: [-0.2, 0.09, -0.28], tL: [0.1, 0], tR: [-0.8, 0], curl: [0.7, 0.8] }],
    [1420, { at: [0.02, 0, 0.1], yaw: -0.5, hip: [0, 0.93, 0], chest: [0, 0.03, 0], head: [0.2, 0.04, 0], hL: [0.24, 1.1, 0.3], hR: [-0.2, 1.2, 0.34], eL: [1, -0.5, -0.4], eR: [-1, -0.5, -0.3], nL: [-1, 0, 0.2], nR: [1, 0, 0], fL: [0.15, 0.09, 0.2], fR: [-0.18, 0.09, -0.16], tL: [0.2, 0], tR: [-0.5, 0], ...AIM }],
    [1780, { at: [0.02, 0, 0.18], yaw: 0.12, hip: [0, 0.94, 0], hipT: [0.1, 0.03, 0], chest: [0.28, 0.06, 0], head: [-0.1, 0.06, 0], hL: [0.1, 1.3, 0.42], hR: [-0.15, 1.43, 0.54], eL: [1, -0.8, 0], eR: [-1, -0.7, 0], nL: [-0.8, 0, 0.5], nR: [1, 0, 0], fL: [0.16, 0.09, 0.2], fR: [-0.18, 0.09, -0.2], tL: [0.15, 0], tR: [-0.6, 0], ...AIM }],
    [HIT, { at: [0.02, 0, 0.18], yaw: 0.12, hip: [0, 0.94, 0], hipT: [0.1, 0.03, 0], chest: [0.28, 0.05, 0], head: [-0.1, 0.06, 0], hL: [0.1, 1.32, 0.42], hR: [-0.15, 1.44, 0.56], eL: [1, -0.8, 0], eR: [-1, -0.7, 0], nL: [-0.8, 0, 0.5], nR: [1, 0, 0], fL: [0.16, 0.09, 0.2], fR: [-0.18, 0.09, -0.2], tL: [0.15, 0], tR: [-0.6, 0], ...AIM }],
    [2130, { at: [0.02, 0, 0.17], yaw: 0.12, hip: [0, 0.94, -0.01], hipT: [0.1, 0, 0], chest: [0.28, -0.02, 0], head: [-0.1, 0.03, 0], hL: [0.12, 1.32, 0.4], hR: [-0.17, 1.55, 0.46], eL: [1, -0.8, 0], eR: [-1, -0.6, 0], nL: [-0.8, 0, 0.5], nR: [1, 0, 0], fL: [0.16, 0.09, 0.2], fR: [-0.18, 0.09, -0.2], tL: [0.15, 0], tR: [-0.6, 0], ...AIM }],
    [2750, { at: [0.02, 0, 0.2], yaw: 0.06, hip: [0, 0.98, 0], chest: [0.05, 0.03, 0], head: [-0.06, 0.1, 0.03], hL: [0.27, 0.86, 0.14], hR: [-0.27, 0.9, 0.2], eL: [0.6, -0.2, -1], eR: [-0.6, -0.2, -1], nL: [-1, 0, 0.1], nR: [1, 0, 0.1], dR: [0, -0.2, 0.15], fL: [0.14, 0.09, 0.1], fR: [-0.16, 0.09, -0.08], tL: [0.25, 0], tR: [-0.35, 0], curl: [0.5, 0.8] }],
    [4350, { at: [0.02, 0, 0.24], yaw: 0.02, hip: [0, 0.985, 0], chest: [0.02, 0.05, 0], head: [-0.02, 0.12, 0.02], hL: [0.27, 0.85, 0.12], hR: [-0.27, 0.88, 0.16], eL: [0.6, -0.2, -1], eR: [-0.6, -0.2, -1], nL: [-1, 0, 0.1], nR: [1, 0, 0.1], dR: [0, -0.3, 0.08], fL: [0.14, 0.09, 0.1], fR: [-0.16, 0.09, -0.08], tL: [0.25, 0], tR: [-0.35, 0], curl: [0.5, 0.8] }],
];
const GUNUP = { hL: [0.06, 1.3, 0.46], hR: [-0.06, 1.34, 0.5], eL: [1, -0.6, 0], eR: [-1, -0.6, 0], nL: [-1, 0, 0], nR: [1, 0, 0], curl: [0.7, 0.8] };
const FALL = (x, z, yaw, s = 1) => ({ at: [x, 0, z], yaw, hip: [0, 0.2, -0.2], hipT: [0, -1.25, 0.1 * s], chest: [0.2 * s, -1.5, 0.1 * s], head: [0.3 * s, -1.2, 0.2], hL: [0.6, 0.12, -0.75], hR: [-0.55, 0.1, -0.5], eL: [1, 0.3, 0], eR: [-1, 0.3, 0], nL: [0, 1, 0], nR: [0, 1, 0], fL: [0.2, 0.1, 0.6], fR: [-0.18, 0.16, 0.45], kL: [0.4, 1, 0.3], kR: [-0.3, 1, 0.3], tL: [0.5, -1.1], tR: [-0.5, -0.9], curl: [0.3, 0.3] });
const FOE1 = [
    [0, { at: [1.35, 0, -0.55], yaw: -1.1, hip: [0, 0.93, 0], ...GUNUP, hR: [-0.1, 1.1, 0.4], fL: [0.12, 0.09, 0.3], fR: [-0.14, 0.2, -0.3], tR: [0, 0.7] }],
    [460, { at: [1.02, 0, -0.35], yaw: -1.15, hip: [0, 0.93, 0], ...GUNUP, fL: [0.12, 0.09, 0.05], fR: [-0.14, 0.09, 0.25] }],
    [640, { at: [1.16, 0, -0.42], yaw: -1.2, hip: [0, 0.88, -0.1], hipT: [0, -0.2, 0], chest: [0.5, -0.5, 0.15], head: [0.2, -0.6, 0], hL: [0.5, 1.4, 0.2], hR: [-0.5, 1.65, 0.1], fL: [0.14, 0.09, 0.2], fR: [-0.14, 0.12, -0.3] }],
    [1150, FALL(1.5, -0.6, -1.2)], [4100, FALL(1.5, -0.6, -1.2)],
];
const FOE2 = [
    [0, { at: [-2.3, 0, -0.9], yaw: 1.2, hip: [0, 0.93, 0], chest: [0, 0.2, 0], hL: [0.2, 1.1, 0.3], hR: [-0.2, 1.2, -0.2], fL: [0.12, 0.25, -0.35], fR: [-0.12, 0.09, 0.35], tL: [0, 0.8] }],
    [520, { at: [-1.5, 0, -0.45], yaw: 1.2, hip: [0, 0.93, 0], chest: [0.3, 0.2, 0], hL: [0.2, 1.1, 0.3], hR: [-0.36, 1.7, -0.05], eR: [-1, 0.2, -0.3], fL: [0.12, 0.09, 0.35], fR: [-0.12, 0.22, -0.35], tR: [0, 0.8], curl: [0.8, 1] }],
    [900, { at: [-0.86, 0, 0.02], yaw: 1.2, hip: [0, 0.9, 0], chest: [0.4, 0.25, 0], head: [0, 0, 0], hL: [0.24, 1.2, 0.3], hR: [-0.12, 1.56, 0.5], eR: [-1, 0.4, 0], fL: [0.12, 0.09, -0.25], fR: [-0.12, 0.09, 0.25], tL: [0, 0.4], curl: [0.8, 1] }],
    [1170, { at: [-0.86, 0, 0.06], yaw: 1.25, hip: [0, 0.82, -0.05], chest: [0.2, 0.5, 0.2], head: [0, 0.3, 0], hL: [0.2, 1.2, 0.36], hR: [-0.1, 1.45, 0.52], eR: [-1, 0.2, 0], fL: [0.12, 0.09, -0.25], fR: [-0.12, 0.09, 0.22], curl: [0.8, 0.5] }],
    [1330, { at: [-1.02, 0, 0], yaw: 1.2, hip: [0, 0.8, -0.16], hipT: [0, -0.3, 0], chest: [-0.3, -0.35, -0.2], head: [0, -0.5, 0], hL: [0.5, 1.4, 0.3], hR: [-0.5, 1.4, 0.2], fL: [0.12, 0.09, -0.1], fR: [-0.14, 0.09, 0.3] }],
    [1800, FALL(-1.5, -0.2, 1.15, -1)], [4100, FALL(-1.5, -0.2, 1.15, -1)],
];

function cracks() {                                           // one shot glass: broken rays and rings, the same every time
    const r = rng(5), rays = [], n = 17; for (let i = 0; i < n; i++) { const a = ((i + r() * 0.7) / n) * TAU, p = []; let R = 14, b = a; while (R < 1200) { p.push([Math.cos(b) * R, Math.sin(b) * R]); R *= 1.35 + r() * 0.35; b += (r() - 0.5) * 0.16; } rays.push(p); }
    return rays;
}
const RAYS = cracks();

export default {
    id: "film-john-wick", dur: 4350, hit: HIT, hold: 70, prepare: () => G.prepare(),
    /** The title, painted on the first frame (still see-through then), so no later frame waits for it. */
    word: (S) => wordPic(S, "wick", { font: "800 $px 'Arial Narrow', 'Liberation Sans Narrow', 'Roboto Condensed', Arial, 'Liberation Sans', sans-serif", size: 190, sx: 0.86, gap: 20, max: 0.8, face: [[0, "#fff4cf"], [0.42, "#e9bd58"], [0.5, "#8a5a17"], [0.56, "#f3cf77"], [1, "#b27a26"]], edge: [[0, "#fff8e0"], [1, "#4a2c08"]], edgeW: 2.2, deep: [0, 9, 9], side: ["#7a4e14", "#1c1004"] }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx, g } = S, after = t - HIT, w = pose(perform(t, WICK), 0, 1), a = pose(perform(t, FOE1), 1, t < 700 ? 1 : 0), b = pose(perform(t, FOE2), 1, 0);
        const kick = SHOTS.reduce((m, s) => Math.max(m, t >= s ? Math.exp(-(t - s) / 70) : 0), 0);
        const P = keys(t, [[0, [1.1, 1.0, 5.6]], [1180, [-0.75, 1.05, 5.0]], [1780, [-0.1, 1.28, 4.7]], [HIT, [0.0, 1.32, 4.35], ease.in2], [4350, [0.12, 1.25, 4.9], ease.out2]]), A = keys(t, [[0, [0.15, 1.02, 0]], [1180, [-0.22, 1.02, 0]], [1780, [0, 1.12, 0]], [2900, [0, 0.86, 0]]]);
        const cam = camera([P[0] + kick * 0.02 * Math.sin(t), P[1] + kick * 0.015, P[2]], A, keys(t, [[0, 3.0], [1180, 3.2], [HIT, 3.9], [2900, 3.35], [4350, 3.5]]), keys(t, [[0, -0.05], [700, 0.03], [1300, -0.04], [1800, 0]]));
        const S0 = S, ok = G.get(S0); if (ok) ok.picture("emb", (this._e ||= emblem()));
        if (!G.put(S, ctx, "hall", { ...cam.vals, ...cast(w, a, b), Jn: w.joint(13), Mz: [...w.muzzle, kick > 0.05 ? kick * 1.5 : 0] })) plain(S, "#07101f", "#2a0a24");
        if (kick > 0.02) { const m = cam.toScreen(w.muzzle); S.flare(m[0], m[1], kick * 0.55, "#ffb45e", after >= 0 ? 0.8 : 0.4); }
        if (after >= 0) {                                     // the round goes through the glass in front of us
            const m = [60, -150], f = 1 - seg(after, 250, 900), gr = seg(after, 0, 90, ease.out3);
            for (const c of [ctx, g]) { c.save(); c.translate(m[0], m[1]); c.globalCompositeOperation = "lighter"; c.lineJoin = "bevel"; for (const [i, p] of RAYS.entries()) { c.strokeStyle = i % 3 ? rgba("#9fdcff", 0.7 * f) : rgba("#ff7ab0", 0.6 * f); c.lineWidth = 1 + 1.4 * hash(i); c.beginPath(); p.forEach((q, j) => { if (j / p.length < gr) j ? c.lineTo(...q) : c.moveTo(...q); }); c.stroke(); if (i < 16) { const q = RAYS[i + 1]; c.lineWidth = 0.9; c.beginPath(); for (const j of [1, 3, 5, 8]) if (p[j] && q[j] && j / p.length < gr && hash(i * 7 + j) > 0.25) { c.moveTo(...p[j]); c.lineTo(...q[j]); } c.stroke(); } } c.restore(); }
            for (let i = 0; i < 70; i++) {                    // shards
                const h = hash(i + 1), an = h * TAU, v = 160 + 900 * hash(i + 9) ** 2, s = after / 1000, q = (1 - Math.exp(-1.6 * s)) / 1.6, x = m[0] + Math.cos(an) * v * q * 2, y = m[1] + Math.sin(an) * v * q * 1.6 + 620 * s * s, r = (6 + 34 * hash(i + 4) ** 3) * (1 + s), al = 1 - seg(after, 700, 1500); if (al <= 0 || y > 600) continue;
                const tw = Math.cos(s * (5 + 9 * h) + i); ctx.save(); ctx.translate(x, y); ctx.rotate(an + s * 4 * (h - 0.5)); ctx.scale(1, Math.max(0.12, Math.abs(tw))); ctx.globalAlpha = al; const gl = ctx.createLinearGradient(-r, -r, r, r), cc = i % 3 ? "#7fd4ff" : "#ff5d9c"; gl.addColorStop(0, rgba("#ffffff", 0.75 * Math.abs(tw))); gl.addColorStop(0.4, rgba(cc, 0.28)); gl.addColorStop(1, rgba("#0a1020", 0.35)); ctx.fillStyle = gl; ctx.strokeStyle = rgba("#e8f8ff", 0.8); ctx.lineWidth = 1.1; ctx.beginPath(); ctx.moveTo(-r, -r * 0.4); ctx.lineTo(r * 0.5 * h, -r); ctx.lineTo(r, r * 0.3); ctx.lineTo(-r * 0.3, r * hash(i + 2)); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
            }
        }
        S.bloom(0.55);
        if (after > 60) this.title(S, t, after);
        S.flash(after >= 0 ? 0.2 * Math.exp(-after / 60) : 0, "#ffe2b0"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.035;
    },
    title(S, t, after) {
        const { ctx, g } = S, Y = 262, out = 1 - seg(t, 4150, 4340), sweep = seg(after, 640, 1050, ease.out3);
        const T = this.word(S);
        const o = T.L.list.find((l) => l.ch === "O" || l.ch === "0"), ox = o ? o.x + o.w / 2 : 0, oR = o ? T.L.size * 0.385 : 92, oy = o ? Y : Y - 190;
        band(S, Y, 210, 0.82 * seg(after, 300, 800) * out, "2,3,8");
        const x0 = (ox + T.w / 2) / T.w, hide = (c, al, dx) => { c.save(); c.globalAlpha = al * out; if (o) { c.beginPath(); c.rect(-S.hw, Y - 300, S.hw + o.x - 6, 600); c.rect(o.x + o.w + 6, Y - 300, S.w, 600); c.clip(); } putWord(c, T, dx, Y, x0 - sweep * 1.02, x0 + sweep * 1.02); c.restore(); };
        g.globalCompositeOperation = "lighter"; if (sweep > 0) { ctx.save(); ctx.globalCompositeOperation = "lighter"; hide(ctx, 0.35 * (1 - sweep) + 0.12, -9); hide(ctx, 0.3 * (1 - sweep) + 0.1, 9); ctx.restore(); hide(ctx, 1, 0); hide(g, 0.16 + 0.5 * (1 - sweep), 0); }
        // the coin: from the gun, through the glass, into the title
        const fly = seg(after, 60, 660), k = ease.inOut(fly), big = Math.sin(Math.PI * Math.min(1, fly * 1.02)), r = lerp(16, oR, fly) + big * 175, x = lerp(40, ox, k), y = lerp(-120, oy, k) - big * 60, spin = (1 - ease.out2(fly)) * 15.5 + 0.22 * Math.sin(after * 0.0022) * fly;
        ctx.save(); ctx.globalAlpha = out; G.put(S, ctx, "coin", { An: [spin, 0.25 * (1 - fly) + 0.1] }, { x, y, w: r * 2.12, h: r * 2.12, res: 1.2, unit: r * 1.06 }); ctx.restore();
        const land = pulse(after, 660, 60, 130); if (land > 0.01) S.flare(ox, oy, land * 0.6, "#ffc85a", 0.5);
        S.bloom(0.7);
    },
};
