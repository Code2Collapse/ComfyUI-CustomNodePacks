/** The Lord of the Rings: the ring falls through fire, its script lights up, we go through it, and the burning eye finds us. */
import { HEAD, camera, film3d } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, rng, seg } from "./lib.mjs";
import { band, canvas, plain, pulse, putWord, wordPic } from "./named_kit.mjs";

const HIT = 2350, PASS = 1330;
const RING = `${HEAD}
uniform sampler2D scr; uniform vec3 An; uniform float Ht, Bg;
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0,0,c,s,0,-s,c);}mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s,0,1,0,s,0,c);}
float sdR(vec3 p){vec2 q=vec2(length(p.xy)-1.,p.z);float o=q.x>0.?.115:.07;vec2 k=vec2(o,.30);float a=length(q/k),b=length(q/(k*k));return a*(a-1.)/max(b,1e-3);}
vec3 fire(vec2 p){float T1=T*.0006;vec2 q=p*1.6+vec2(0,-T1*1.6);q+=.6*vec2(fbm(q+T1),fbm(q+5.-T1));float f=fbm(q*1.5);float y=smoothstep(.9,-1.3,p.y);f=pow(max(f*1.25-.28+y*.18,0.),2.4);return vec3(1.,.27,.04)*f*3.2+vec3(1.,.7,.2)*pow(f,2.5)*4.;}
vec3 env(vec3 d){float up=d.y;vec3 c=mix(vec3(.9,.23,.03)*1.1,vec3(.05,.022,.012),smoothstep(-.7,.25,up));c+=vec3(1.,.72,.38)*2.4*pow(smoothstep(.45,1.,dot(d,normalize(vec3(-.5,.75,.5)))),2.2);c+=vec3(1.,.5,.16)*1.5*smoothstep(.62,1.,dot(d,normalize(vec3(.85,.25,.35))));c+=vec3(.7,.35,.12)*.8*pow(max(fbm(d.xy*3.2+T*.0004),0.),2.)*smoothstep(.6,-.4,up);c+=.7*vec3(1.,.8,.5)*smoothstep(.16,.0,abs(up-.32-.2*d.x));return c;}
void main(){vec2 uv=uvAt();mat3 M=ry(An.x)*rx(An.y);vec3 ro=Cp*M,rd=rayAt(uv)*M;vec4 c=vec4(0);float t=max(length(Cp)-1.5,.0),near=1.;bool hit=false;vec3 p;
 for(int i=ZERO;i<90;i++){p=ro+rd*t;float d=sdR(p);near=min(near,d/(.2+t*.1));if(d<.0006*(1.+t)){hit=true;break;}t+=d*.8;if(t>length(Cp)+3.)break;}
 if(Bg>0.){vec3 b=fire(uv*1.1)*(.35+.4*smoothstep(1.6,.2,length(uv)));b*=.52;c=vec4(b*Bg,Bg);}
 if(hit){vec2 e=vec2(.0012,0);vec3 n=normalize(vec3(sdR(p+e.xyy)-sdR(p-e.xyy),sdR(p+e.yxy)-sdR(p-e.yxy),sdR(p+e.yyx)-sdR(p-e.yyx)));
  float a=atan(p.y,p.x),R0=length(p.xy);vec3 nn=normalize(n+.012*(vec3(n3(p*60.),n3(p*60.+7.),n3(p*60.+13.))-.5));
  vec3 rf=reflect(rd,nn);rf=M*rf;vec3 F=mix(vec3(1.,.64,.22),vec3(1.,.93,.75),pow(1.-max(dot(nn,-rd),0.),5.));float ao=R0<1.?.62:1.;vec3 g=env(rf)*F*1.05*ao;
  bool out1=R0>1.;vec2 u=vec2(a/6.28318*(out1?1.:-1.),p.z/.38+.5);float s=texture(scr,u).r*smoothstep(.0,.12,u.y)*smoothstep(1.,.88,u.y),gl=textureLod(scr,u,3.6).r*smoothstep(-.1,.2,u.y)*smoothstep(1.1,.8,u.y);
  float wv=clamp(Ht*1.35-.35*fract(a/6.28318+.1),0.,1.);g*=1.-.45*s*(1.-wv);vec3 h=vec3(1.,.36,.06);g+=wv*(s*(h*3.2+vec3(1.,.75,.3)*2.2)+gl*h*1.5);
  c=vec4(g,1.);}
 else{float hz=exp(-near*9.)*Ht;c.rgb+=vec3(1.,.35,.06)*hz*.35;c.a=max(c.a,hz*.2);}
 O=vec4(film(c.rgb*1.1)*(hit||Bg>0.?1.:c.a),c.a);}`;
const LAND = `${HEAD}
uniform float Ey,Lk,Sh; // eye open, where it looks, light of the hit
const vec3 E0=vec3(0,10.85,0);
float tower(vec3 p){
 float y=p.y,tw=.0;vec2 q=p.xz;float a=atan(q.y,q.x),r=length(q);float n=8.,s=6.28318/n;float b=mod(a+s*.5,s)-s*.5;vec2 o=vec2(cos(b),abs(sin(b)))*r;
 float R0=mix(1.9,.62,sqrt(clamp((y+.5)/8.,0.,1.)))+1.5*exp(-max(y+.2,0.)*1.1);R0+=.075*smoothstep(.0,.8,fract(y*.62))*smoothstep(9.2,8.,y);R0+=.62*smoothstep(7.9,9.0,y)*smoothstep(9.5,9.2,y);
 float d=max((o.x-R0)*.8,max(y-9.35,-y-3.));
 float fin=max(o.y-.10-.05*smoothstep(8.,0.,y),o.x-R0-.16-.22*fract(y*.62+.1)*smoothstep(9.,6.,y));fin=max(fin,y-8.7);d=min(d,fin*.75);                       // ribs
 float ly=mod(y,1.61)-.8;vec2 sp=vec2(o.x-R0-.2,o.y);float k=clamp((ly+.1)/.95,0.,1.);float th=max(length(vec2(sp.x-.10-.1*k,sp.y))-.09*(1.-k),-ly-.1);if(y>0.&&y<8.4)d=min(d,th*.8);
 d=min(d,cap(vec3(o.x,y,o.y),vec3(2.45,-.5,0),vec3(1.32,5.9,0),.34,.015));d=min(d,cap(vec3(o.x,y,o.y),vec3(1.5,-.5,.0),vec3(.98,8.4,0),.30,.02));
 {float b2=mod(a,s)-s*.5;vec3 o2=vec3(cos(b2)*r,y,sin(b2)*r);d=min(d,cap(o2,vec3(3.1,-.5,0),vec3(1.9,3.9,0),.36,.015));d=min(d,cap(o2,vec3(1.5,2.,0),vec3(1.06,7.3,0),.26,.015));}     // thorns on each ledge
 vec3 h=vec3(abs(p.x),p.y,p.z);for(int i=ZERO;i<2;i++){float f=float(i);vec3 a0=vec3(.62+f*.12,9.0,f*.0),a1=vec3(1.55-f*.15,10.5-f*.3,f*.35),a2=vec3(1.18+f*.35,12.75-f*1.7,f*.55);vec3 pz=h;pz.z=abs(pz.z);d=smin(d,cap(pz,a0,a1,.34-f*.12,.24-f*.1),.12);d=smin(d,cap(pz,a1,a2,.24-f*.1,.015),.1);}
 d+=.035*(n2(vec2(a*5.,y*3.))-.5)+.02*(n2(vec2(a*14.,y*9.))-.5);
 return d;}
float map(vec3 p){float d=tower(p);vec3 w=p-vec3(0,0,0);float r=length(w.xz),a=atan(w.z,w.x);                        // wall around the foot
 float wl=max(abs(r-5.2)-.35,p.y-.9-.4*step(.5,fract(a*9.)));float ta=mod(a+.2618,.5236)-.2618;vec2 q=vec2(r*cos(ta)-5.2,r*sin(ta));float t=max(length(q)-.62+.07*p.y,p.y-2.1);t=min(t,max(length(q)-.55*(3.4-p.y)/1.5,max(p.y-3.4,2.-p.y))*.8);
 d=min(d,min(wl*.9,t));return d;}
float grnd(vec2 p){float r=length(p);return -1.4+1.3*smoothstep(9.,4.,r)+1.5*fbm(p*.22)*smoothstep(4.5,11.,r)+.35*fbm(p*1.1);}
vec3 sky(vec3 rd,vec3 ro){
 vec2 q=rd.xy/max(-rd.z,.2);vec2 e=q-(E0-ro).xy/max(ro.z,.1);float r=length(e),a=atan(e.y,e.x)+1.1/(.35+r*1.6)-T*.00012;
 float T1=T*.00009;vec2 w=vec2(cos(a),sin(a))*(r*2.3+.4);float f=fbm(w*1.7+T1*6.+vec2(fbm(w*2.+3.),fbm(w*2.+9.))*1.3),f2=fbm(w*4.2-T1*9.);
 vec3 c=mix(vec3(.018,.012,.016),vec3(.34,.062,.022),smoothstep(.36,.78,f)*smoothstep(1.7,.1,r));c+=vec3(.95,.30,.06)*smoothstep(.52,.9,f*.8+f2*.35)*exp(-r*2.6)*.8;c*=.5+.9*f2;c+=vec3(.8,.25,.06)*exp(-r*4.)*.25;
 c+=vec3(.62,.68,1.)*Sh*smoothstep(.42,.75,f)*.16;
 // the mountain of fire
 vec2 m=q-vec2(-.92,-.13);float h=.40-abs(m.x)*1.12+.05*(fbm(m*9.)-.5);h=min(h,.285+.02*n2(m.xx*40.));float md=m.y-h;
 float pl=smoothstep(.30+.35*max(m.y-.25,0.),.0,abs(m.x-.09*sin(m.y*5.-T*.0007)-.18*max(m.y-.3,0.)))*smoothstep(.24,.34,m.y);float pf=fbm(vec2(m.x*5.,m.y*4.-T*.0007)+fbm(m*6.));c=mix(c,mix(vec3(.05,.026,.024),vec3(1.,.28,.05)*1.2,smoothstep(.62,.25,m.y)*pf),pl*.85);
 c+=vec3(1.,.4,.08)*exp(-length(m-vec2(0,.29))*7.)*(.8+.2*sin(T*.004));
 if(md<0.){float lv=smoothstep(.035,.0,abs(m.x+.10*(fbm(vec2(m.y*9.,2.))-.5)-.05*(m.y-.28)))*smoothstep(-.1,.28,m.y);lv+=.6*smoothstep(.02,.0,abs(m.x-.14*(.3-m.y)-.07*fbm(vec2(m.y*12.,7.))))*smoothstep(.0,.2,m.y);c=vec3(.022,.013,.013)*(.6+fbm(m*14.))+vec3(1.,.30,.04)*lv*1.5+vec3(.25,.05,.015)*smoothstep(.06,.0,-md)*smoothstep(.0,.3,m.y);}
 // ridge of sharp rock
 float rg=-.20+.10*fbm(q.xx*3.+2.)+.07*n2(q.xx*13.)+.04*n2(q.xx*38.);if(q.y<rg)c=mix(vec3(.012,.008,.010),vec3(.17,.04,.018),smoothstep(.10,-.16,q.y-rg+.06)*.55);
 return c;}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c;float t=.5;int m=0;
 for(int i=ZERO;i<120;i++){vec3 p=ro+rd*t;float g=(p.y-grnd(p.xz))*.6,d=map(p);if(min(g,d)<.0012*t){m=d<g?1:2;break;}t+=min(g,d)*.82;if(t>44.||p.y>14.&&rd.y>0.)break;}
 vec3 El=vec3(1.,.40,.08);float el=Ey*(1.1+Sh*1.2);
 if(m==0){c=sky(rd,ro);t=44.;}
 else{vec3 p=ro+rd*t,n;vec2 e=vec2(.004*(1.+t*.1),0);
  float am=1.;if(m==1){n=vec3(0);for(int i=ZERO;i<5;i++){vec3 s=.5773*(2.*vec3(((i+3)>>1)&1,(i>>1)&1,i&1)-1.);if(i==4)n=normalize(n);float d=map(i<4?p+s*e.x:p+n*.25);if(i<4)n+=s*d;else am=d;}}
  else n=normalize(vec3(grnd(p.xz-e.xy*4.)-grnd(p.xz+e.xy*4.),8.*e.x,grnd(p.xz-e.yx*4.)-grnd(p.xz+e.yx*4.)));
  float a=atan(p.z,p.x),st=.6+.5*fbm(vec2(a*7.,p.y*5.))+.2*n2(vec2(a*30.,p.y*22.));vec3 al=vec3(.060,.055,.062)*st;if(m==2)al=vec3(.048,.038,.036)*(.4+fbm(p.xz*2.5));
  float ao=m==1?clamp(.35+am*2.6,0.,1.):1.;
  vec3 L=E0+vec3(0,0,.6)-p;float d2=dot(L,L);L=normalize(L);vec3 V=-rd;c=El*el*34./(5.+d2)*(al*(max(dot(n,L),0.)*.8+.06)+.10*pow(max(dot(n,normalize(L+V)),0.),18.));
  c+=al*ao*(vec3(.36,.50,.85)*(.95+1.3*Sh)*max(dot(n,normalize(vec3(.75,.45,.5))),0.)+vec3(1.,.24,.05)*2.2*max(-n.y*.6+.35,0.)*smoothstep(5.,-1.,p.y));
  c+=vec3(1.,.30,.07)*pow(1.-max(dot(n,V),0.),3.)*.18*ao*smoothstep(-.3,.6,-n.x+.2);
  if(m==1){float wy=fract(p.y*2.6),wa=abs(fract(a*8./6.28318*2.+.5)-.5);float w=step(.42,wy)*step(wy,.70)*smoothstep(.055,.035,wa)*step(.62,h2(vec2(floor(a*16./6.28318+.5),floor(p.y*2.6))))*step(.3,p.y)*step(p.y,8.6);c+=vec3(1.,.42,.10)*w*1.2;}
  else{float cr=abs(fbm(p.xz*.55+3.)-.5);float lv=smoothstep(.011,.0,cr)+.16*smoothstep(.06,.0,cr);lv*=smoothstep(3.,7.,length(p.xz));c+=vec3(1.,.28,.04)*lv*1.5*(.75+.35*n2(p.xz*3.+T*.0006));vec2 tc=floor(p.xz*2.2);vec2 tf=fract(p.xz*2.2)-.5;c+=vec3(1.,.5,.15)*step(.72,h2(tc))*smoothstep(.10,.02,length(tf-.25*(vec2(h2(tc+3.),h2(tc+8.))-.5)))*smoothstep(6.,8.,length(p.xz))*1.3*(1.-smoothstep(16.,26.,t));}
  float fg=1.-exp(-max(t-7.,0.)*.045);fg*=smoothstep(7.,-2.,p.y)*.75+.06;c=mix(c,vec3(.15,.034,.016),fg);}
 // the eye: a sheet of fire between the horns
 float te=(E0.z-ro.z)/rd.z;if(te>0.){vec2 q=((ro+rd*te).xy-E0.xy)/vec2(1.28,1.12);float T1=T*.0011;float open=mix(.10,.74,Ey);
  float lim=open*pow(max(1.-q.x*q.x*.92,0.),.75);float ed=abs(q.y)-lim+.75*max(abs(q.x)-.86,0.);float r=length(q*vec2(1.,1.15)),a=atan(q.y,q.x);
  vec2 fl=vec2(a*2.2,r*2.6-T1*1.9);float f=fbm(fl+vec2(fbm(fl*1.7),0.)*.9)*.65+.35*fbm(vec2(a*7.,r*5.-T1*3.));
  float out1=smoothstep(.55,-.10,ed-f*.55+.12);vec3 ey=vec3(1.,.24,.03)*out1*1.5+vec3(1.,.62,.14)*smoothstep(.05,-.28,ed-f*.16)*1.6+vec3(1.,.93,.55)*smoothstep(.66,.1,r)*smoothstep(.35,.8,f)*2.1;
  ey*=.55+.75*smoothstep(.2,.75,f);vec2 s=q-vec2(Lk*.30,0.);float w=.125*(1.-.35*Sh)*pow(max(1.-pow(abs(s.y)/(lim*.97+1e-3),2.),0.),.62);float sl=smoothstep(.035,-.012,abs(s.x)-w);ey*=1.-sl;ey+=vec3(1.,.8,.35)*smoothstep(.05,.0,abs(abs(s.x)-w-.012))*smoothstep(lim,lim*.6,abs(s.y))*.9;
  if(te<t+1.2||m==0)c=mix(c,ey,clamp(out1*1.15,0.,1.));
  float gl=exp(-r*1.6)*.5+exp(-r*.5)*.07;c+=El*gl*el*(.55+.3*f);
  // its look: a beam that turns to us
  vec2 d=normalize(vec2(Lk*1.2+.0001,-.42));vec2 pq=q*vec2(1.28,1.12);float al1=dot(pq,d),ac=abs(dot(pq,vec2(-d.y,d.x)));float wd=.2+al1*.24;c+=step(0.,al1)*vec3(1.,.52,.18)*smoothstep(wd,0.,ac)*exp(-al1*.14)*.17*Ey*(1.-.75*smoothstep(.3,.0,abs(Lk)))*(.6+.7*fbm(pq*1.6-T1));}
 O=vec4(film(c*c*(1.25/(c+.22))),1);}`;
const G = await film3d({ ring: RING, land: LAND });

/** A line of flowing writing that we made up: bows, stems, hooks and marks above. White on black, it closes on itself. */
function script() {
    const W = 2048, H = 128, v = canvas(W, H), c = v.getContext("2d"), r = rng(41); c.fillStyle = "#000"; c.fillRect(0, 0, W, H); c.strokeStyle = c.fillStyle = "#fff"; c.lineCap = "round"; c.lineJoin = "round"; let x = 14; const pen = (w, f) => { c.lineWidth = w; c.beginPath(); f(); c.stroke(); };
    while (x < W - 46) {
        const k = (r() * 6) | 0, w = 24 + r() * 8, y = 70;
        if (k < 4) { const up = r() < 0.5, two = r() < 0.5; for (let i = 0; i <= (two ? 1 : 0); i++) pen(6, () => { c.moveTo(x + i * w * 0.8 + 3, y - 12); c.bezierCurveTo(x + i * w * 0.8 + w * 0.5, y - 24, x + (i + 1) * w * 0.8 + 3, y - 6, x + (i + 0.75) * w * 0.8, y + 14); c.bezierCurveTo(x + i * w * 0.8 + w * 0.5, y + 22, x + i * w * 0.8 + 4, y + 18, x + i * w * 0.8 + 3, y + 8); }); pen(4.4, () => { c.moveTo(x, up ? y - 44 : y - 14); c.quadraticCurveTo(x + 4, y, x + 1, up ? y + 18 : y + 46); }); if (two) x += w * 0.8; } else if (k === 4) pen(5, () => { c.moveTo(x, y + 16); c.bezierCurveTo(x - 4, y - 30, x + w, y - 30, x + w * 0.7, y); c.bezierCurveTo(x + w * 0.5, y + 22, x + w * 1.1, y + 24, x + w * 1.2, y + 40); }); else pen(5, () => { c.moveTo(x, y - 40); c.lineTo(x + 2, y + 18); c.bezierCurveTo(x + 10, y - 2, x + w, y - 6, x + w * 0.9, y + 10); c.quadraticCurveTo(x + w * 0.8, y + 22, x + w * 0.4, y + 18); });
        const m = r(); if (m < 0.35) for (let i = 0; i < 3; i++) { c.beginPath(); c.arc(x + 8 + i * 7, i === 1 ? 27 : 34, 2.8, 0, TAU); c.fill(); } else if (m < 0.6) pen(3.4, () => { c.moveTo(x + 8, 36); c.quadraticCurveTo(x + 14, 22, x + 26, 26); }); else if (m < 0.7) pen(3, () => { c.moveTo(x, y + 32); c.bezierCurveTo(x + 10, y + 26, x + 18, y + 40, x + 30, y + 30); });
        x += w + 9 + r() * 5;
    }
    return v;
}

export default {
    id: "film-one-ring", dur: 4300, hit: HIT, hold: 90, prepare: () => G.prepare(),
    /** The title, painted on the first frame (still see-through then), so no later frame waits for it. */
    word: (S) => wordPic(S, "ring", { font: "700 $px 'Palatino Linotype', Palatino, 'URW Palladio L', P052, 'Book Antiqua', Georgia, serif", size: 148, sx: 0.96, gap: 9, big: 1.36, drop: 0.12, max: 0.8, tall: 2.3, face: [[0, "#fff2c0"], [0.36, "#f0c766"], [0.52, "#a8701f"], [0.62, "#dba545"], [1, "#6d3f0d"]], edge: [[0, "#ffe7a8"], [0.5, "#5a3208"], [1, "#d89a3c"]], edgeW: 2.6, deep: [0, 7, 8], side: ["#5b3409", "#120802"], wear: 0.16 }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx } = S, after = t - HIT, r = G.get(S), beat = after >= 0 ? Math.exp(-after / 160) : 0; if (r) r.picture("scr", (this._s ||= script()));
        const eye = seg(t, 1500, 2100, ease.inOut), look = keys(t, [[0, -0.9], [1500, -0.9], [2050, 0.75], [HIT, 0, ease.in2], [4300, 0.02]]);
        const land = () => {
            const P = keys(t, [[900, [2.6, 2.2, 21]], [1700, [1.5, 4.6, 16.5]], [HIT, [0.3, 7.4, 12.4], ease.in2], [4300, [-0.9, 6.6, 14.2], ease.out2]]), A = keys(t, [[900, [0, 5.2, 0]], [1700, [0, 6.6, 0]], [HIT, [0, 9.9, 0], ease.in2], [3000, [0, 8.5, 0]], [4300, [0, 8.3, 0]]]);
            const cam = camera([P[0] + beat * 0.09 * Math.sin(t * 0.11), P[1] + beat * 0.08 * Math.sin(t * 0.15), P[2]], A, keys(t, [[900, 1.7], [HIT, 1.8], [4300, 1.75]]), keys(t, [[900, -0.06], [HIT, 0.02], [4300, 0]]));
            if (!G.put(S, ctx, "land", { ...cam.vals, Ey: eye * (1 + 0.22 * beat), Lk: look, Sh: beat })) plain(S, "#1a0505", "#601c06");
            return cam;
        };
        const z = keys(t, [[0, 9.5], [500, 5.0, ease.out2], [1000, 4.1, ease.inOut], [PASS + 260, 0.28, ease.in3]]), ang = [keys(t, [[0, 2.6], [500, 1.15, ease.out2], [1000, 0.5], [PASS, 0, ease.inOut]]), keys(t, [[0, -2.2], [500, 0.42, ease.out2], [1000, 0.3], [PASS, 0, ease.inOut]]), 0];
        const heat = seg(t, 330, 1000, ease.inOut), y0 = keys(t, [[0, 1.5], [420, 0, ease.out3], [PASS, 0]]);
        let cam = null;
        if (t < PASS + 260) {
            const rc = camera([0, 0, z], [0, 0, 0], 1.9); rc.vals.Cp = [0, -y0, z];
            G.put(S, ctx, "ring", { ...rc.vals, An: ang, Ht: heat, Bg: 1 });
            const open = seg(t, 1000, PASS, ease.inOut);
            if (open > 0) {                                   // the land shows through the hole of the ring
                const R = (0.93 / Math.max(0.05, z)) * 1.9 * 500, a = Math.max(0.05, Math.cos(ang[0])), b = Math.max(0.05, Math.cos(ang[1])); ctx.save(); ctx.beginPath(); ctx.ellipse(0, 0, R * a * 0.98, R * b * 0.98, 0, 0, TAU); ctx.clip(); ctx.globalAlpha = open; cam = land(); ctx.restore(); G.put(S, ctx, "ring", { ...rc.vals, An: ang, Ht: heat, Bg: 0 });
            }
            if (heat > 0) S.puff(S.g, 0, 0, 460, "#ff6a18", 0.28 * heat);
        } else cam = land();
        if (after >= 0 && cam) {                              // the eye has seen you: a ring of heat
            const p = cam.toScreen([0, 10.85, 0]), k = seg(after, 0, 900, ease.out3); S.beam((c) => c.ellipse(p[0], p[1], 60 + k * 1300, 40 + k * 620, 0, 0, TAU), "#ff6a1c", 10 * (1 - k) + 1, 0.8 * (1 - k), "#ffe0a0"); S.puff(S.g, p[0], p[1], 620, "#ff6a18", beat * 0.5);
        }
        for (let i = 0; i < 130 * S.I; i++) {                 // embers
            const h = hash(i), d = 0.3 + hash(i + 3), sp = (0.10 + 0.22 * hash(i + 5)) * d, x = ((h * 1.3 * S.w + t * 0.05 * d + 60 * Math.sin(t * 0.0016 + i)) % (S.w * 1.3)) - S.hw * 1.3, y = 540 - ((t * sp + hash(i + 9) * 1080) % 1080), q = 1.5 + 4.5 * hash(i + 7) ** 3 * d * 2;
            ctx.globalCompositeOperation = "lighter"; S.puff(ctx, x, y, q * 1.5, i % 3 ? "#ff6a1a" : "#ffc46a", 0.5 + 0.5 * Math.sin(t * 0.008 + i * 3)); S.puff(S.g, x, y, q * 1.6, "#ff7a22", 0.5);
        }
        ctx.globalCompositeOperation = "source-over"; S.bloom(0.75);
        if (after > 250) this.title(S, t, after);
        S.flash(after >= 0 ? 0.12 * Math.exp(-after / 90) : t < PASS + 300 ? 0.28 * pulse(t, PASS + 170, 130, 70) : 0, "#ffb060"); S.bars = 0.42 * seg(t, 0, 260, ease.out3);
    },
    title(S, t, after) {
        const { ctx, g } = S, Y = 262, out = 1 - seg(t, 4080, 4280), k = seg(after, 320, 1150, ease.out2);
        const T = this.word(S);
        band(S, Y, 220, 0.86 * seg(after, 250, 800) * out, "10,3,1");
        const a = 0.5 - 0.56 * k, b = 0.5 + 0.56 * k; ctx.save(); ctx.globalAlpha = out; putWord(ctx, T, 0, Y, a, b); ctx.restore(); g.globalCompositeOperation = "lighter"; g.save(); g.globalAlpha = (0.12 + 0.7 * (1 - k)) * out; putWord(g, T, 0, Y, a, b); g.restore();
        for (const q of [-1, 1]) if (k < 1) S.puff(ctx, q * T.w * 0.56 * k, Y, 130 * (1 - k) + 20, "#ffb24a", 0.8 * (1 - k));
        // the script burns under the letters
        const s = seg(after, 700, 1500, ease.inOut), w = Math.min(T.L.w * 1.02, S.w * 0.84), h = 46, B = S.bake("scrfire", 1400, 88, (c) => { c.drawImage(this._s || script(), -700, -44, 1400, 88); c.globalCompositeOperation = "multiply"; const gr = c.createLinearGradient(0, -44, 0, 44); gr.addColorStop(0, "#ffd27a"); gr.addColorStop(1, "#ff5a12"); c.fillStyle = gr; c.fillRect(-700, -44, 1400, 88); });
        if (s > 0) for (const c of [ctx, g]) { c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = out * (c === g ? 0.9 : 1) * (0.85 + 0.15 * Math.sin(t * 0.006)); c.drawImage(B, 0, 0, B.width * s, B.height, -w / 2, Y + 82, w * s, h); c.restore(); }
        S.bloom(0.8);
    },
};
