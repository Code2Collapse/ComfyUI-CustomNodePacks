/** Spider-Verse: the leap of faith, head down into a printed city, until the worlds collide and four of them stand side by side. */
import { HEAD, LIGHT, camera, cast, film3d, perform, pose, turn } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { plain, pulse, putWord, wordPic } from "./named_kit.mjs";
import { figure } from "./wild_kit.mjs";

const HIT = 1750;
const SRC = `${HEAD}
#define BODIES 1
int Stl;                                                        // which world: 0 black and red, 1 classic, 2 white hood, 3 black and white
${figure(`
vec2 headFor(vec3 p,float kind){
 vec2 r=vec2(1e3,11.);vec3 a=vec3(abs(p.x),p.yz);float d=ell(p-vec3(0,.030,-.010),vec3(.080,.094,.098));d=smin(d,ell(p-vec3(0,-.045,.020),vec3(.060,.080,.072)),.06);d=smin(d,ell(p-vec3(0,-.012,.085),vec3(.016,.034,.016)),.04);
 put(r,d,11.);
 if(Stl==2){float h=ell(p-vec3(0,.035,-.030),vec3(.112,.130,.122));h=smin(h,ell(p-vec3(0,-.09,-.05),vec3(.115,.10,.095)),.06);h=abs(h)-.006;h=smax(h,-ell(p-vec3(0,.0,.12),vec3(.083,.125,.115)),.012);put(r,h*.9,12.);}
 if(Stl==3){vec3 q=p-vec3(0,.085,-.01);q.yz=mat2(.985,-.17,.17,.985)*q.yz;float ra=length(q.xz*vec2(1.06,.94));float b=max(abs(q.y-.16*ra*ra*(1.-1.6*q.z))-.004,ra-.165);float cr=ell(q-vec3(0,.045,0),vec3(.093,.078,.110));cr=smax(cr,-ell(q-vec3(0,.135,.0),vec3(.026,.045,.12)),.03);cr=max(cr,-q.y);put(r,min(b,cr),13.);
  put(r,length(vec2(length(a.xy-vec2(.036,.014))-.026,p.z-.083))-.0065,14.);}
 return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){if(r.y>1.5&&r.y<2.5)r.y=3.;
 if(Stl==3){float ky=clamp((.08-q.y)/.55,0.,1.);float an=atan(q.x,q.z);float s=(length(vec2(q.x,q.z*1.2))-mix(.150,.27,ky)-.012*ky*sin(an*8.))*.7;s=smax(s,max(q.y-.1,-q.y-.48),.02);if(q.z>0.)s=smax(s,-(abs(q.x)-.01-.2*max(0.,-q.y)),.01);put(r,s,13.);
  vec3 n=c-vec3(0,.2,-.01);float g=length(vec2(n.x,n.z*1.1)),w=abs(g-.082-.35*max(n.y,0.))-.007;w=max(w,abs(n.y-.03)-.07);w=max(w,n.z-.06);put(r,w*.8,13.);}}
`)}${LIGHT}
uniform mat3 Mc;uniform vec3 Pc;uniform float Gl,Pn,Wd;uniform vec4 Pv;
vec3 pal(int s,int i){ // paper colours of each world: dark, mid, light, accent
 if(s==0)return i==0?vec3(.012,.008,.075):i==1?vec3(.26,.015,.50):i==2?vec3(1.,.05,.42):vec3(.02,.85,1.);
 if(s==1)return i==0?vec3(.03,.06,.35):i==1?vec3(.05,.36,.85):i==2?vec3(1.,.72,.06):vec3(1.,.18,.06);
 if(s==2)return i==0?vec3(.10,.22,.42):i==1?vec3(.55,.28,.62):i==2?vec3(1.,.50,.62):vec3(.30,.95,.90);
 return i==0?vec3(.012):i==1?vec3(.08):i==2?vec3(.55):vec3(.9);}
float dots(vec2 px,float s,float k){vec2 q=mat2(.7071,-.7071,.7071,.7071)*px/s;q=fract(q)-.5;return smoothstep(-.08,.08,sqrt(clamp(k,0.,1.))*.74-length(q));}
vec3 city(vec3 ro,vec3 rd,vec2 px,int s){
 float t=max(0.,(ro.y-7.)/max(-rd.y,1e-3));vec3 p=ro+rd*t;vec2 c=floor(p.xz),sg=sign(rd.xz),dt=abs(1./max(abs(rd.xz),1e-4)),nx=((c+.5+sg*.5)-ro.xz)/(rd.xz+sign(rd.xz)*1e-5);
 vec3 far=mix(pal(s,1),pal(s,2),clamp(1.+rd.y*1.3,0.,1.));float T1=1e3;vec3 col=far;
 for(int i=ZERO;i<26;i++){float h=h2(c+3.1);float H=.8+4.8*h*h+1.4*step(.86,h);if(abs(c.x)<.5||mod(c.y,5.)<.5)H=-1.;
  vec3 b=vec3(.43,H*.5,.43),o=ro-vec3(c.x+.5,H*.5,c.y+.5);vec3 m=1./rd,n=m*o,k=abs(m)*b,t1=-n-k,t2=-n+k;float a=max(max(t1.x,t1.y),t1.z),z=min(min(t2.x,t2.y),t2.z);
  if(H>0.&&a<z&&z>0.){p=ro+rd*a;vec3 N=-sign(rd)*step(t1.yzx,t1.xyz)*step(t1.zxy,t1.xyz);float dpt=clamp((7.-p.y)/7.,0.,1.);
   if(N.y>.5){col=mix(pal(s,1)*.8,pal(s,0),dpt*.5);vec2 q=abs(p.xz-c-.5);col+=pal(s,3)*.55*step(.40,max(q.x,q.y));col+=pal(s,2)*.5*step(max(abs(q.x-.1),abs(q.y-.12)),.07);}
   else{vec2 w=vec2(abs(N.x)>.5?p.z:p.x,p.y)*vec2(11.,13.);vec2 id=floor(w),f=fract(w);float on=step(.48,h2(id+c*7.3));float win=step(.2,f.x)*step(f.x,.82)*step(.25,f.y)*step(f.y,.8);
    float lt=abs(N.x)>.5?.35:1.,lod=smoothstep(9.,5.,a);on=mix(.45,on,lod);win=mix(.36,win,lod);col=mix(pal(s,0),pal(s,1),lt*dots(px,7.,.55-.5*dpt));vec3 wc=h2(id.yx+c)<.5?pal(s,2):pal(s,3);if(h2(id+9.)>.85)wc=vec3(1.,.85,.4);if(s==3)wc=vec3(.9);col=mix(col,wc*(1.5-.7*dpt),win*on*.95);col+=pal(s,2)*.75*dpt*dpt*dpt;}
   T1=a;break;}
  if(nx.x<nx.y){t=nx.x;nx.x+=dt.x;c.x+=sg.x;}else{t=nx.y;nx.y+=dt.y;c.y+=sg.y;}
  if(ro.y+rd.y*t<0.)break;}
 if(T1>500.&&rd.y<0.){t=-ro.y/rd.y;p=ro+rd*t;T1=t;vec2 q=p.xz;float st=abs(fract(q.x)-.5);col=pal(s,0)*.8;float z=q.y*1.4+T*.004*(fract(q.x)<.5?1.:-1.);float car=step(.55,h2(vec2(floor(z*2.),floor(q.x*8.))))*smoothstep(.5,.2,abs(fract(z*2.)-.5)*1.3);col+=(fract(q.x)<.5?pal(s,2):vec3(1.,.95,.8))*1.6*car*step(.06,st)*step(st,.34);col+=pal(s,3)*.3*step(st,.02);}
 return mix(col,mix(pal(s,1),pal(s,0),.35),1.-exp(-max(T1-4.,0.)*.10));}
float webs(vec2 q,float n,float f){float a=atan(q.x,q.y),r=length(q);float s=abs(fract(a/6.2832*n)-.5)*6.2832/n*r;float rr=r*f+.35*abs(fract(a/6.2832*n)-.5)*2.;float g=abs(fract(rr)-.5)/f;return min(.5*6.2832/n*r-s,.5/f-g);}
vec3 suit(vec3 p,vec3 n,float m,int s,out float gloss){
 vec3 hp=(p-J[15])*B[2],c=(p-J[13])*B[1],q=(p-J[12])*B[0];gloss=.5;vec3 red=vec3(.95,.015,.03),al;
 float arm=min(length(p-mix(J[0],J[1],.5)),length(p-mix(J[3],J[4],.5)));bool fore=false;float wr=min(length(p-J[2]),length(p-J[5]));float ft=min(length(p-J[8]),length(p-J[11]));
 if(m>12.5&&m<13.5){gloss=.15;float bnd=step(abs(hp.y-.105),.011)*step(length(hp),.2);return mix(vec3(.11),vec3(.02),bnd);}if(m>13.5){gloss=1.;return vec3(.3);}
 if(m>11.5){return hp.z*1.+.0>-.2&&dot(n,normalize(p-J[15]))<-.1?vec3(.95,.08,.35):vec3(.95,.95,1.);}
 if(m>10.5){ // mask
  vec2 e=vec2(abs(hp.x)-.037,hp.y-.014);e=mat2(.86,.51,-.51,.86)*e;float L=length(e*vec2(1.,e.y>0.?1.75:1.35))-.032;L=max(L,.0065-abs(hp.x));
  if(hp.z>0.){if(s==3){if(length(vec2(abs(hp.x),hp.y)-vec2(.036,.014))<.027){gloss=1.;return vec3(1.1);}}else{if(L<0.){gloss=1.;return vec3(1.15);}if(L<.0075)return s==0?red:s==2?vec3(.95,.08,.38):vec3(.01);}}
  float w=webs(hp.xy-vec2(0,-.004),s==0?18.:20.,s==0?38.:42.);
  if(s==0)return mix(vec3(.011,.010,.02),red,smoothstep(.0020,.0011,w)*step(0.,hp.z));if(s==1)return mix(red,vec3(.05,0.,.01),smoothstep(.0019,.0010,w));if(s==2)return vec3(.92,.93,1.);return vec3(.05);}
 float w=webs(c.xy-vec2(0,.16),22.,20.);
 // the spider on the chest
 vec2 g=vec2(abs(c.x),c.y-.055);float sp=length(g*vec2(1.5,.75))-.020;sp=min(sp,length(g-vec2(0,.034))-.012);for(int i=ZERO;i<4;i++){float f=float(i);vec2 a=vec2(.008,.018-.011*f),b=vec2(.052+.006*sin(f*2.),.052-.034*f),e=b+vec2(.012,f<1.5?.030:-.030);vec2 pa=g-a,ba=b-a;sp=min(sp,length(pa-ba*clamp(dot(pa,ba)/dot(ba,ba),0.,1.))-.0042);pa=g-b;ba=e-b;sp=min(sp,length(pa-ba*clamp(dot(pa,ba)/dot(ba,ba),0.,1.))-.0034);}
 float em=smoothstep(.002,-.001,sp)*step(0.,c.z)*step(m,1.5)*step(.1,arm);
 if(s==0){al=vec3(.011,.010,.02);float up=step(.085,c.y-.25*abs(c.x))*step(m,1.5);al=mix(al,red,smoothstep(.0034,.0018,w)*up);al=mix(al,red,em);if(wr<.2&&m>1.5)al=mix(al,red,step(.07,wr));if(m>5.5)al=vec3(.5,.01,.02);return al;}
 if(s==1){bool R=abs(c.x)<.105-.10*(c.y-.15)*step(c.y,.15)*-.6&&c.y>-.42&&arm>.07;bool sh=c.y>.10;bool belt=abs(q.y-.05)<.035;bool bt=ft<.30||m>5.5;bool gv=wr<.21;al=vec3(.015,.09,.62);if(R||sh||belt||bt||gv){al=red;float w2=webs(gv||bt?vec2(q.x+c.z,p.y)*1.:c.xy-vec2(0,.16),22.,20.);al=mix(al,vec3(.05,0,.01),smoothstep(.0032,.0016,w2));}al=mix(al,vec3(.01),em);return al;}
 if(s==2){al=c.y>-.16?vec3(.92,.93,1.):vec3(.018,.018,.03);if(c.y>-.2&&c.y<-.05&&abs(c.x)<.06+.5*max(0.,-c.y-.05))al=vec3(.018,.018,.03);float in1=step(c.y-.5*abs(c.x),-.06)*0.;if(wr<.40){al=vec3(.95,.08,.38);al=mix(al,vec3(.2,.9,1.),smoothstep(.0034,.0018,webs(vec2(p.x+p.z,p.y),22.,20.)));}if(m>5.5)al=vec3(.1,.85,.85);return al;}
 return mix(vec3(.06),vec3(.5),em);}
void main(){
 vec2 px=gl_FragCoord.xy*(500./U),uv=uvAt(),sv=uv;Stl=0;float gut=0.;vec2 pp=px;
 float bd=floor(uv.y*9.+3.*h1(floor(T/90.))),hb=h1(bd+floor(T/90.)*7.);
 if(Gl>0.&&hb<Gl){uv.x+=(h1(bd*3.+2.)-.5)*.5*Gl;Stl=int(floor(h1(bd+floor(T/90.)*3.)*3.99));}
 if(Pn>0.){float W=Pv.x,x=uv.x+uv.y*.20;float i=clamp(floor((x/W+1.)*2.),0.,3.),lc=(x/W+1.)*2.-i;float k=clamp(Pn*2.2-i*.4,0.,1.);k=1.-pow(1.-k,4.);float edge=mod(i,2.)<.5?1.:-1.;
  if(uv.y*edge>1.-k*2.02-.02&&k>0.){Stl=int(i);gut=1.-smoothstep(.0,.012,min(lc,1.-lc)*W*.5-.006);float cx=((i+.5)/2.-1.)*W;uv=vec2(uv.x+sv.y*.20-cx,uv.y)*1.;if(mod(i,2.)>.5)uv.x=-uv.x;uv=uv*Pv.y+Pv.zw;}
  else{uv=sv;Stl=0;}}
 vec3 ro=Cp,rd=rayAt(uv),c;int s=Stl;
 c=city(Pc,normalize(Mc*vec3(uv,.86)),px,s);
 float sl=atan(uv.y,uv.x);if(Pn<=0.){float sp=step(.86,n2(vec2(sl*26.,length(uv)*1.3-T*.006)))*smoothstep(.35,1.2,length(uv));c=mix(c,vec3(1.),.55*sp*Wd);}
 else{float ry=step(.5,fract(sl/6.2832*18.+.02*T*.05));c=mix(c,mix(pal(s,2),pal(s,1),ry),(s==3?.45:.62)*(.4+.6*dots(px,11.,1.1-length(uv)*.9)));}
 Hit H=trace(ro,rd,30.,vec3(0),0.,vec3(0),0.);
 if(H.t<30.){vec3 p=ro+rd*H.t,n=H.n;float gs;vec3 al=suit(p,n,H.m,s,gs);vec3 L=normalize(Cm*vec3(-.55,.65,-.55)),Lr=normalize(Cm*vec3(.8,.1,.45)),Lb=normalize(Cm*vec3(-.75,-.45,.35));
  float d=dot(n,L)*.75+.30;d*=H.a;float tone=d>.62?1.:d>.25?.62:.30;float ds=dots(px,6.5,(.62-d)*1.5);vec3 sh=s==3?vec3(0):s==2?vec3(.36,.22,.62):vec3(.10,.03,.35);
  vec3 a1=al;c=mix(a1*1.15,al*sh+sh*.04,ds*.82);c*=mix(.8,1.,step(.25,d));
  float sp=pow(max(dot(n,normalize(L-rd)),0.),30.)*gs;c+=vec3(1.)*step(.32,sp)*.5;
  float r1=smoothstep(.52,.60,dot(n,Lr)),r2=smoothstep(.55,.63,dot(n,Lb));c+=(s==3?vec3(.8):pal(s,3))*r1*.85+(s==3?vec3(.4):pal(s,2))*r2*.65;
  float ed=dot(n,-rd);c=mix(vec3(.003),c,smoothstep(.14,.24,ed+.1*step(10.5,H.m)));
 }else{ // printed out of register: a pink and a blue edge beside the body
  vec2 sp=bodySpan(ro,rd);if(sp.x<sp.y){vec3 o1=normalize(Cm*vec3(uv+vec2(.016,.006),F)),o2=normalize(Cm*vec3(uv-vec2(.016,.006),F));float t=sp.x,a=1.,b=1.;for(int i=ZERO;i<22;i++){float r=body(ro+(i%2==0?o1:o2)*t).x;if(i%2==0)a=min(a,r/t);else b=min(b,r/t);t+=max(r,.02)*.55;if(t>sp.y)break;}if(a<.004)c=mix(c,s==3?vec3(1.):vec3(.0,.9,1.),.85);if(b<.004)c=mix(c,s==3?vec3(0.):vec3(1.,.02,.35),.85);}
 }
 c=mix(c,vec3(1.),gut);
 if(Gl>0.&&hb<Gl)c=mix(c,h1(bd+5.)<.5?c.gbr:c.brg,.55);
 O=vec4(pow(clamp(c,0.,1.),vec3(.4545)),1.);}`;
const G = await film3d({ leap: SRC });

const LEAP = [
    [0, { yaw: 0.5, hip: [0, 1, 0], hipT: [0, 0.2, 0], chest: [0.2, 0.1, 0.1], head: [0, 0.2, 0], hL: [0.5, 1.75, 0.1], hR: [-0.55, 1.55, 0.2], eL: [0.4, -0.4, -1], eR: [-0.4, -0.4, -1], nL: [0, 0, 1], nR: [0, 0, 1], fL: [0.16, 0.16, -0.1], fR: [-0.16, 0.3, -0.35], kL: [0.2, 0, 1], kR: [-0.4, 0.2, 1], tL: [0.2, 0.7], tR: [-0.2, 0.9], curl: [0.1, 0.15] }],
    [700, { yaw: 0.1, hip: [0, 1, 0], hipT: [-0.1, -0.1, 0], chest: [0, -0.15, -0.1], head: [0, -0.1, 0], hL: [0.72, 1.5, 0], hR: [-0.72, 1.45, 0.05], eL: [0.1, -0.5, -1], eR: [-0.1, -0.5, -1], nL: [0, -0.3, 1], nR: [0, -0.3, 1], fL: [0.28, 0.22, -0.1], fR: [-0.18, 0.5, 0.15], kL: [0.5, 0, 1], kR: [-0.8, 0.3, 1], tL: [0.3, 0.8], tR: [-0.4, 0.8], curl: [0.1, 0.1] }],
    [1300, { yaw: -0.35, hip: [0, 1, 0], hipT: [0.1, 0.1, 0], chest: [0.2, 0.1, 0.12], head: [0.25, 0, 0], hL: [0.6, 1.65, 0.3], hR: [-0.35, 1.2, 0.5], eL: [0.4, -0.5, -1], eR: [-1, -0.3, 0], nL: [0, 0, 1], nR: [0.2, 0.6, 0.6], fL: [0.2, 0.55, 0.3], fR: [-0.16, 0.2, -0.3], kL: [0.7, 0.4, 1], kR: [-0.2, 0, 1], tL: [0.3, 0.6], tR: [-0.2, 0.9], curl: [0.1, 0.5] }],
    [HIT, { yaw: 0, hip: [0, 1, 0], hipT: [0.1, 0.15, 0], chest: [0.1, 0.2, 0.05], head: [0.1, 0, 0], hL: [0.55, 1.5, 0.35], hR: [-0.2, 1.4, 0.6], eL: [0.6, -0.6, -1], eR: [-1, -0.3, 0], nL: [0, 0, 1], nR: [0, 1, 0.1], fL: [0.28, 0.5, 0.3], fR: [-0.2, 0.2, -0.3], kL: [0.7, 0.4, 1], kR: [-0.2, 0, 1], tL: [0.3, 0.6], tR: [-0.2, 0.9], curl: [0.1, 0.5] }],
];
const HERO = [
    [0, { yaw: 0.35, hip: [0, 0.9, 0], hipT: [0.1, 0.1, 0], chest: [-0.1, 0.16, 0], head: [-0.2, 0.02, 0.04], hL: [0.42, 1.02, 0.2], hR: [-0.46, 1.2, 0.42], eL: [0.6, -0.1, -1], eR: [-1, -0.7, 0], nL: [-0.6, 0.2, 0.6], nR: [-0.1, 1, -0.2], fL: [0.3, 0.09, 0.2], fR: [-0.28, 0.09, -0.1], curl: [0.8, 0.45] }],
    [1900, { yaw: 0.25, hip: [0, 0.9, 0], hipT: [0.1, 0.1, 0], chest: [-0.05, 0.14, 0], head: [-0.16, 0.0, 0.06], hL: [0.42, 1.04, 0.2], hR: [-0.48, 1.24, 0.44], eL: [0.6, -0.1, -1], eR: [-1, -0.7, 0], nL: [-0.6, 0.2, 0.6], nR: [-0.1, 1, -0.2], fL: [0.3, 0.09, 0.2], fR: [-0.28, 0.09, -0.1], curl: [0.8, 0.45] }],
];
const FONT = "900 $px Impact, 'Arial Narrow', 'Liberation Sans Narrow', 'Roboto Condensed', Arial, sans-serif";

export default {
    id: "film-spider-verse", dur: 3900, hit: HIT, hold: 70, prepare: () => G.prepare(),
    word: (S, key = "verse", face = [[0, "#ffffff"], [1, "#fff3f8"]], edge = [[0, "#0a0612"], [1, "#0a0612"]]) => wordPic(S, key, { font: FONT, size: 205, sx: 1.02, gap: 9, max: 0.84, face, edge, edgeW: 9, join: "round", over: (q, L, W, H) => { if (key !== "verse") return; q.fillStyle = "rgba(255,20,90,0.95)"; for (let y = -8; y < 12; y++) for (let x = -90; x < 90; x++) { const r = clamp((y + 4) / 11) * 8.4; if (r > 0.4) { q.beginPath(); q.arc((x + (y & 1) / 2) * 13, y * 9, r, 0, TAU); q.fill(); } } } }),
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.words(S); }
        const { ctx } = S, after = t - HIT, gl = Math.max(0.45 * pulse(t, 620, 40, 60), 0.7 * pulse(t, 1120, 40, 80), seg(t, 1500, HIT, ease.in2) * (after < 0 ? 0.9 : 0), after > 0 ? 0.75 * Math.exp(-after / 110) : 0, 0.5 * pulse(t, 3150, 40, 60));
        const fall = keys(t, [[0, 0], [HIT, 1, (k) => k * k * 0.55 + k * 0.45], [3900, 1.12, ease.out2]]), spin = keys(t, [[0, 0.5], [700, 0.1], [HIT, -0.35]]);
        let v;
        if (after < 0) {
            const b = perform(t, LEAP), roll = keys(t, [[0, 2.0], [700, 2.8], [1300, 3.6], [HIT, 3.2]]), z = keys(t, [[0, 3.9], [500, 2.9, ease.out2], [1300, 2.75], [HIT, 1.75, ease.in2]]);
            const cam = camera([0.25, 1.45 + 0.5 * Math.sin(t * 0.0016), z], [0, 1.05, 0], 2.1, roll);
            v = { ...cam.vals, ...cast(poseOf(b)), Pn: 0 };
        } else {
            const b = perform(after, HERO), a = ease.out2(clamp(after / 2100)), cam = camera([lerp(-0.35, 0.05, a), lerp(1.05, 1.22, a), lerp(2.45, 2.15, a)], [0.02, 1.38, 0], 2.1, 0);
            v = { ...cam.vals, ...cast(poseOf(b)), Pn: seg(after, 0, 620), Pv: [S.hw / 500 + 0.02, 1.0, 0, -0.10] };
        }
        const ok = G.put(S, ctx, "leap", { ...v, Mc: down(spin, keys(t, [[0, 0.62], [900, 0.35], [HIT, 0.22]])), Pc: [0.5 + 0.12 * Math.sin(t * 0.002), lerp(11.5, 5.6, fall), lerp(-2.4, 0.2, fall)], Gl: gl, Wd: seg(t, 100, 700) }, { max: 0.85e6 });
        if (!ok) plain(S, "#2a0a5a", "#ff1e6a");
        if (after < 0) words(S, t);
        burst(S, after);
        S.bloom(0.0);
        this.title(S, t, after);
        S.flash(after >= 0 ? 0.25 * Math.exp(-after / 45) : 0, "#ffffff"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.03;
    },
    words(S) { return [this.word(S), this.word(S, "verseC", [[0, "#00d9ff"], [1, "#00d9ff"]], [[0, "#00d9ff"], [1, "#00d9ff"]]), this.word(S, "verseM", [[0, "#ff0a55"], [1, "#ff0a55"]], [[0, "#ff0a55"], [1, "#ff0a55"]])]; },
    title(S, t, after) {
        const k = seg(after, 640, 820, ease.outBack); if (k <= 0) return;
        const { ctx } = S, [W, C, M] = this.words(S), out = 1 - seg(t, 3680, 3870), j = after < 1000 || (t > 3120 && t < 3230) ? hash(Math.floor(t / 60)) : 0, sp = 9 + j * 26 + 30 * (1 - clamp(k));
        ctx.save(); ctx.globalAlpha = clamp(k) * out; ctx.translate(0, 262); ctx.rotate(-0.035); ctx.transform(1, 0, -0.1, 1, 0, 0); ctx.scale(lerp(1.7, 1, k), lerp(1.7, 1, k));
        putWord(ctx, C, -sp, 4); putWord(ctx, M, sp, -3); putWord(ctx, W);
        if (j > 0.35) for (let i = 0; i < 3; i++) { const y = (hash(i + Math.floor(t / 60)) - 0.5) * 170; ctx.save(); ctx.beginPath(); ctx.rect(-S.hw, y, S.w, 18 + 20 * hash(i + 3)); ctx.clip(); putWord(ctx, i & 1 ? C : M, 46 * (hash(i + 8) - 0.5) * 2, 0); ctx.restore(); }
        ctx.restore();
    },
};
/** The city camera looks down the street canyon. */
const down = (yaw, tilt) => { const m = turn(yaw, Math.PI / 2 - tilt); return [m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]]; };

const poseOf = (b) => pose(b, 20, 0, 0.12);

/** Hand-drawn sound words: they jump with the glitch. */
function words(S, t) {
    const c = S.ctx;
    for (const [w, t0, x, y, a, col] of [["WHOOSH", 420, 470, -190, 0.16, "#ffe600"], ["BZZT", 1090, -520, 150, -0.2, "#00e5ff"]]) {
        const k = seg(t, t0, t0 + 120, ease.outBack), o = 1 - seg(t, t0 + 330, t0 + 430); if (k <= 0 || o <= 0) continue;
        c.save(); c.globalAlpha = o; c.translate(x, y); c.rotate(a); c.scale(k, k); c.font = FONT.replace("$", "104"); c.textAlign = "center"; c.textBaseline = "middle"; c.lineJoin = "round";
        for (const [d, f] of [[9, "#ff0a55"], [0, col]]) { c.lineWidth = 16; c.strokeStyle = "#0a0612"; c.strokeText(w, d, d); c.fillStyle = f; c.fillText(w, d, d); } c.restore();
    }
}
/** The worlds meet: rings of ink dots run outwards. */
function burst(S, after) {
    if (after < 0 || after > 620) return; const c = S.ctx, k = ease.out3(after / 620);
    for (let r = 0; r < 5; r++) { const R = (330 + r * 110) * (0.6 + 2.2 * k), n = 34; c.fillStyle = rgba(["#00e5ff", "#ff0a55", "#ffe600", "#ffffff", "#7a2cff"][r], 0.95); const s = (1 - k) * (30 - r * 3); if (s < 0.6) continue; c.beginPath(); for (let i = 0; i < n; i++) { const a = ((i + (r & 1) / 2) / n) * TAU; c.moveTo(Math.cos(a) * R + s, Math.sin(a) * R); c.arc(Math.cos(a) * R, Math.sin(a) * R, s, 0, TAU); } c.fill(); }
}
