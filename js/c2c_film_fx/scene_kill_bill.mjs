/** Kill Bill: black shapes fight on a blue paper wall, one cut opens the whole picture, and behind it she stands in yellow. */
import { HEAD, LIGHT, add, camera, cast, film3d, mul, norm, perform, sub, turn } from "./body3d.mjs";
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { plain, putWord, wordPic } from "./named_kit.mjs";
import { LADY, SWORD, armed, figure, nobody } from "./wild_kit.mjs";

const HIT = 1700, CUT = -0.36;                                // CUT: the angle of the cut on the picture
const SRC = `${HEAD}
#define BODIES 4
${figure(`${SWORD}${LADY}
vec2 headFor(vec3 p,float kind){
 if(kind<29.5)return headOf(p,1.);vec2 r=lady(p,0.);vec3 a=vec3(abs(p.x),p.yz);
 float an=atan(p.x,p.z+.02),sw=.010*sin(p.y*16.+T*.006),st=.0010*sin(p.x*260.+9.*sin(p.y*14.))*smoothstep(.12,-.02,p.y); // straight fair hair: a middle parting and two smooth sheets
 float h=ell(p-vec3(0,.046,-.022),vec3(.083,.092,.102));h=smax(h,-ell(p-vec3(0,-.020,.108),vec3(.060,.112,.072)),.010);
 h=smin(h,ell(p-vec3(sw*.5,-.085,-.050),vec3(.084,.170,.050)),.05);
 h=smin(h,ell(a-vec3(.045,.083,.044),vec3(.036,.034,.036)),.020);
 vec3 q=a-vec3(.074+.10*max(0.,.02-p.y)*max(0.,.02-p.y)+sw*.6,-.070,.014);h=smin(h,ell(q,vec3(.0165,.150,.040)),.030);
 h+=.006*smoothstep(.006,.0,abs(p.x-.004))*smoothstep(.06,.12,p.y);
 h=min(h,cap(p,vec3(.052,.06,.066),vec3(.066+sw,-.060,.074),.0026,.0016));h=min(h,cap(p,vec3(-.050,.07,.064),vec3(-.074+sw,-.035,.066),.0026,.0012));
 put(r,h+st,5.);return r;}
void wear(vec3 p,int k,vec3 c,vec3 q,vec3 hp,float tr,inout vec2 r){sword(p,k,r);
 if(K[k].x<29.5){float ky=clamp((.06-q.y)/.26,0.,1.);float sk=(length(vec2(q.x,q.z*1.25))-mix(.150,.205,ky))*.8;sk=smax(sk,max(q.y-.08,-q.y-.17),.02);put(r,smin(tr,sk,.08),1.);}}
`)}${LIGHT.replace("++c>25", "++c>48").replace("i<120", "i<150")}
uniform float Md;uniform vec3 Lp;
float seg2(vec3 p,vec3 a,vec3 b,out vec3 w){vec3 q=p-a,d=b-a;float h=clamp(dot(q,d)/dot(d,d),0.,1.);w=q-d*h;return length(w);}
/* the black band of the track suit: outside of the arms, legs and sides */
float band(vec3 p,vec3 n){vec3 w;float s=0.;vec3 bx=B[0][0],cx=B[1][0];
 vec3 c=(p-J[13])*B[1];
 float best=1e3;int id=0;for(int i=ZERO;i<4;i++){int a=i<2?i*3:6+(i-2)*3;float d=min(seg2(p,J[a],J[a+1],w)-.01,seg2(p,J[a+1],J[a+2],w))-(i<2?.045:.07);if(d<best){best=d;id=i;}}
 float sh=smoothstep(.017,.012,abs(c.z+.006))*step(.135,c.y)*step(.045,abs(c.x));if(sh>0.&&abs(c.x)<.2)return sh; // over the shoulder
 if(best>.02)id=4;
 if(id==4){s=smoothstep(.028,.020,abs(c.z-.004))*step(.06,abs(c.x));}
 else if(id<2){int a=id*3;vec3 d=normalize(J[a+2]-J[a]),o=normalize(J[a+1]-mix(J[a],J[a+2],.5)+cx*(id==0?.05:-.05));vec3 t=normalize(cross(d,o));vec3 v=p-J[a+1];s=smoothstep(.021,.015,abs(dot(v,t)))*step(0.,dot(n,o));}
 else{int a=6+(id-2)*3;vec3 d=normalize(J[a+2]-J[a]),o=normalize((id==2?bx:-bx)-d*dot(id==2?bx:-bx,d));vec3 t=normalize(cross(d,o));vec3 l=p-J[a+1],ax=J[a]-J[a+1];if(dot(l,d)>0.)ax=J[a+2]-J[a+1];vec3 e=l-ax*dot(l,ax)/dot(ax,ax);s=smoothstep(.023,.017,abs(dot(e,t)))*step(0.,dot(e,o));}
 return s;}
vec3 wall(vec3 p){ // the paper wall, lit from behind
 vec2 g=p.xy/vec2(.46,.46)+vec2(.0,.1);vec2 f=abs(fract(g)-.5);float ln=smoothstep(.470,.478,max(f.x,f.y)),big=smoothstep(.485,.492,abs(fract(g.x/4.)-.5));
 float hz=exp(-pow(length((p.xy-vec2(Lp.x,1.15))*vec2(.36,.62)),2.));vec3 c=mix(vec3(.003,.018,.17),vec3(.012,.20,1.15),hz);c+=vec3(.16,.55,1.)*.5*hz*hz*hz;
 c*=.9+.14*n2(p.xy*vec2(60.,7.))+.06*n2(p.xy*3.);return c*(1.-.80*ln)*(1.-.7*big);}
float shape(vec3 ro,vec3 rd,float tp,out vec2 hit){vec2 s=bodySpan(ro,rd);hit=vec2(1e3,0.);float t=s.x+.001,e=min(s.y,tp),m=1.;if(s.x<s.y)for(int i=ZERO;i<54;i++){vec2 r=body(ro+rd*t);m=min(m,r.x*210./max(t,.5)*.5);if(r.x<.0012*t*.5){hit=vec2(t,r.y);m=0.;break;}t+=r.x*.93;if(t>e)break;}return clamp(m,0.,1.);}
void main(){
 vec2 uv=uvAt();vec3 ro=Cp,rd=rayAt(uv),c;
 if(Md<.5){ // the blue room
  vec3 th=vec3(1);c=vec3(0);
  for(int b=ZERO;b<2;b++){float tz=(-1.7-ro.z)/rd.z,ty=rd.y<0.?-ro.y/rd.y:1e4,tp=min(tz,ty);if(tz<0.)tp=ty;vec2 h;float m=shape(ro,rd,tp,h);
   vec3 bg;bool fl=ty<tz;vec3 p=ro+rd*tp;if(!fl)bg=wall(p);else{vec2 q=abs(fract(p.xz*vec2(.5,1.1))-.5);bg=vec3(.002,.010,.05)*(1.-smoothstep(.485,.495,max(q.x,q.y)))+vec3(.0,.03,.13)*exp(-abs(p.z+1.7)*1.5);}
   vec3 fg=vec3(.0008,.002,.007);if(h.y>6.5&&h.y<7.5){vec3 g=ro+rd*h.x;fg=vec3(.35,.75,1.2)*(.5+1.6*pow(.5+.5*sin(dot(g,vec3(7.,11.,3.))+T*.012),8.));}
   c+=th*mix(fg,fl?bg:bg,m);if(m<.5||!fl)break;vec2 wv=vec2(n2(p.xz*vec2(7.,14.)),n2(p.xz*vec2(7.,14.)+31.))-.5;vec3 n=normalize(vec3(wv.x*.03,1.,wv.y*.03));th*=.28+.72*pow(1.+rd.y,4.);ro=p+n*.002;rd=reflect(rd,n);}
  c+=vec3(.01,.06,.22)*.22*smoothstep(1.,-.6,uv.y);
 }else{ // the yellow field
  float ty=rd.y<0.?-ro.y/rd.y:1e4,tw=(-1.7-ro.z)/rd.z,tp=min(ty,tw);bool fl=ty<tw;vec3 L=normalize(vec3(-.74,.26,.86)),gp=ro+rd*tp;Hit H=trace(ro,rd,tp,L,fl?14.:34.,gp,1.);
  vec3 ye=vec3(1.,.50,.004);float gr=n2(gp.xy*vec2(70.,60.)+gp.zz*50.);c=ye*(.93+.07*gr);
  if(!fl){float bar=smoothstep(.006,-.006,abs(gp.x+.25)-.80)+smoothstep(.006,-.006,abs(gp.x-.76)-.055);c*=1.02-.07*length((gp.xy-vec2(0,1.1))*vec2(.6,1.));c=mix(c,vec3(.0045,.0042,.004)*(.8+.5*gr),clamp(bar,0.,1.));c*=1.-.45*exp(-gp.y*16.);}
  else{c*=.96*smoothstep(-2.6,-.2,gp.z)*.22+.76;float fs=0.;for(int a=ZERO;a<2;a++){vec3 q=gp-J[8+a*3]-B[5+a][2]*.05;q.y=0.;fs=max(fs,exp(-dot(q,q)*70.));}c*=1.-.72*fs;}
  c*=mix(.34,1.,H.t<40.?1.:H.s);
  if(H.t<40.){vec3 p=ro+rd*H.t,n=H.n,v=-rd;float m=H.m;vec3 hp=(p-J[15])*B[2];vec3 al=ye;float sp=.25,gl=26.;
   if(m<1.5){float st=band(p,n);vec3 c1=(p-J[13])*B[1];al=mix(vec3(1.,.50,.006),vec3(.004),st);float zip=step(abs(c1.x),.0026)*step(0.,c1.z);al=mix(al,vec3(.02),zip);al=mix(al,vec3(.006),smoothstep(.004,.002,abs((p-J[12]).y-.06)-.0)*step(abs(c1.x),.15)*0.);
    float fo=n3(p*vec3(9.,21.,9.)+3.);n=normalize(n+.34*(vec3(n3(p*vec3(11.,26.,11.)),fo,n3(p*vec3(11.,26.,11.)+21.))-.5)+.05*(vec3(n3(p*60.),n3(p*60.+9.),n3(p*60.+21.))-.5));al*=.80+.34*fo;sp=.10;gl=12.;}
   else if(m<2.5){al=ladyPaint(hp,vec3(.62,.39,.285),vec3(.20,.12,.05),vec3(.46,.11,.10),.55);sp=.22;gl=24.;
    if(hp.z>.02&&length(hp)<.16){vec2 b=hp.xy-vec2(-.046,-.030);float bl=min(length(b)-.0046,length(b-vec2(.008,.011))-.0024);bl=min(bl,length(b-vec2(-.004,-.013))-.0019);bl=min(bl,length(hp.xy-vec2(.022,.062))-.0028);bl=min(bl,length((hp.xy-vec2(.028,.052))*vec2(1.6,.5))-.0026);al=mix(al,vec3(.20,.004,.004),smoothstep(.0012,-.0004,bl));}}
   else if(m<4.5){al=vec3(.012)+.05*step(.5,fract((p.x+p.y)*38.))*step(.5,fract((p.x-p.y)*38.));sp=.2;}
   else if(m<5.9){float s1=n3(vec3(hp.x*260.,hp.y*5.,hp.z*260.)),s2=n3(vec3(hp.x*90.,hp.y*3.,hp.z*90.));al=vec3(.62,.37,.115)*(.30+.75*s1+.45*s2);al*=1.-.7*smoothstep(.0035,.001,abs(hp.x))*step(.09,hp.y);sp=.45;gl=16.;n=normalize(n+.30*vec3(s1-.5,0.,s1-.5));}
   else if(m<6.5){vec3 f0=(p-J[8])*B[5],f1=(p-J[11])*B[6];vec3 f=length(f0)<length(f1)?f0:f1;float k=step(.5,fract(f.z*11.+f.y*6.))*step(f.z,.12)*step(-.062,f.y);al=f.y<-.066?vec3(.5):mix(ye*.95,vec3(.005),k);sp=.3;}
   else if(m<7.5){al=vec3(.25);sp=0.;}
   else if(m<9.){al=vec3(.10,.075,.04);sp=1.;}
   else{al=eyePaint(hp,vec3(.10,.26,.36),0.);sp=1.;gl=110.;}
   float e=1.-max(dot(n,v),0.);vec3 Lr=normalize(vec3(.95,.35,-.35));
   c=lit(al,sp,gl,n,v,L,vec3(1.75,1.68,1.55))*(.12+.88*H.s)+lit(al,sp*.6,gl,n,v,normalize(vec3(.9,.1,.5)),vec3(.30,.22,.10))+al*(vec3(.30,.25,.15)*(.6+.4*n.y)*H.a)+mix(al,vec3(.7),.35)*vec3(1.,.86,.5)*.9*pow(e,3.)*max(dot(n,Lr)+.25,0.)*H.a;c*=mix(.55,1.,H.a);
   if(m>6.5&&m<7.5){vec3 g=(p-J[5])*B[4]-vec3(0,.062,.030);vec2 D=normalize(vec2(-1.,.25));float u=dot(g.xy,D),w=dot(g.xy,vec2(-D.y,D.x))+.055*u*u;vec3 rf=reflect(rd,n);
    float k=.5+.5*sin(rf.y*5.+rf.x*4.+u*3.+T*.0016),ha=smoothstep(.0012,-.0012,abs(w)-.0135+.0075+.0016*sin(u*70.)+.0012*sin(u*163.));float gl2=exp(-pow((u-.1-mod(T*.00095,1.5))*13.,2.));
    c=mix(vec3(.60,.63,.68),vec3(.16,.18,.22),ha)*(.55+1.1*k*k)+vec3(1.6)*gl2;}
  }
 }
 O=vec4(film(c*1.05),1.);}`;
const G = await film3d({ fight: SRC });

const R = (x, y, z) => [x, y, z];
const BRIDE = [
    [0, { at: [-0.25, 0, 0], yaw: 1.25, hip: [0, 0.9, 0], hipT: [-0.2, 0.06, 0], chest: [-0.5, 0.12, 0], head: [0, 0.05, 0], hR: [-0.3, 1.35, 0.1], eR: [-1, 0.1, -0.2], eL: [0.6, -1, 0], fL: [0.13, 0.09, 0.36], fR: [-0.16, 0.09, -0.36], tL: [0.1, 0], tR: [-0.8, 0] }],
    [330, { at: [-0.1, 0, 0], yaw: 1.25, hip: [0, 0.86, 0.05], hipT: [-0.3, 0.08, 0], chest: [-0.7, 0.05, 0], head: [0, 0.05, 0], hR: [-0.34, 1.62, -0.1], eR: [-1, 0.2, -0.2], eL: [0.6, -1, 0], fL: [0.13, 0.09, 0.42], fR: [-0.16, 0.09, -0.38], tL: [0.1, 0], tR: [-0.8, 0] }],
    [520, { at: [0.12, 0, 0], yaw: 1.3, hip: [0, 0.74, 0.14], hipT: [0.2, 0.2, 0], chest: [0.5, 0.42, 0], head: [0.1, 0.15, 0], hR: [0.16, 0.95, 0.56], eR: [-0.8, -0.5, 0], eL: [0.8, -0.8, -0.2], fL: [0.13, 0.09, 0.62], fR: [-0.16, 0.12, -0.5], tL: [0.1, 0], tR: [-0.8, 0.5] }],
    [760, { at: [0.12, 0, 0], yaw: 0.1, hip: [0, 0.84, 0], hipT: [-0.3, 0.1, 0], chest: [-0.8, 0.2, 0], head: [-1.0, 0.08, 0], hR: [0.12, 1.1, 0.4], eR: [-0.8, -0.4, 0.2], eL: [0.8, -0.8, -0.2], fL: [0.3, 0.09, 0.1], fR: [-0.3, 0.09, 0], tL: [0.5, 0], tR: [-0.6, 0] }],
    [1000, { at: [-0.12, 0, 0], yaw: -1.3, hip: [0, 0.76, 0.12], hipT: [0, 0.14, 0], chest: [0.4, 0.26, 0], head: [0, 0.12, 0], hR: [0.1, 1.38, 0.56], eR: [-1, -0.3, 0], eL: [0.8, -0.8, 0], fL: [0.2, 0.09, -0.5], fR: [-0.16, 0.09, 0.55], tL: [0.9, 0], tR: [-0.1, 0] }],
    [1250, { at: [-0.05, 0, 0.05], yaw: -0.4, hip: [0, 0.9, 0], hipT: [0, 0.04, 0], chest: [0, 0, 0], head: [0.3, 0.06, 0], hR: [-0.2, 1.5, 0.2], eR: [-1, 0, 0], eL: [1, -0.4, 0.2], fL: [0.26, 0.09, 0.06], fR: [-0.26, 0.09, 0.02], tL: [0.5, 0], tR: [-0.6, 0] }],
    [1500, { at: [0, 0, 0.1], yaw: 0.1, hip: [0, 0.92, 0], hipT: [0, -0.04, 0], chest: [-0.35, -0.18, 0.12], head: [0, 0.02, 0], hR: [-0.2, 1.84, -0.02], eR: [-1, 0.5, 0.3], eL: [1, 0.5, 0.4], fL: [0.28, 0.09, 0.16], fR: [-0.28, 0.09, -0.16], tL: [0.4, 0], tR: [-0.7, 0] }],
    [1620, { at: [0, 0, 0.1], yaw: 0.1, hip: [0, 0.91, 0], hipT: [0, -0.04, 0], chest: [-0.4, -0.2, 0.12], head: [0, 0.02, 0], hR: [-0.22, 1.86, -0.04], eR: [-1, 0.5, 0.3], eL: [1, 0.5, 0.4], fL: [0.28, 0.09, 0.16], fR: [-0.28, 0.09, -0.16], tL: [0.4, 0], tR: [-0.7, 0] }],
    [HIT, { at: [0, 0, 0.14], yaw: 0.1, hip: [0, 0.8, 0.08], hipT: [0.1, 0.12, 0], chest: [0.35, 0.28, -0.1], head: [0, 0.1, 0], hR: [0.12, 1.12, 0.56], eR: [-1, -0.3, 0], eL: [1, -0.5, 0], fL: [0.3, 0.09, 0.3], fR: [-0.3, 0.09, -0.26], tL: [0.4, 0], tR: [-0.7, 0] }],
];
const BLADE = [[0, R(-0.3, 0.8, 0.5)], [330, R(-0.2, 0.75, -0.65)], [430, R(-0.2, 0.7, 0.7)], [520, R(0.55, -0.45, 0.8)], [760, R(0.9, 0.1, 0.5)], [900, R(-0.6, 0.1, 0.8)], [1000, R(0.3, 0.12, 1)], [1250, R(-0.6, 0.8, 0.2)], [1500, R(0.3, 0.75, -0.7)], [1620, R(0.3, 0.7, -0.8)], [HIT, R(0.75, -0.35, 0.6)]];
const up = { hR: [-0.12, 1.75, 0.12], eR: [-1, 0.3, 0.2], eL: [1, 0.2, 0.2] };
const FOE = (side, a, hit, z) => [
    [0, { at: [side * (a + 1.2), 0, z], yaw: -side * 1.35, hip: [0, 0.92, 0], chest: [0, 0.12, 0], hR: [-0.1, 1.3, 0.36], eR: [-1, -0.4, 0], eL: [1, -0.4, 0], fL: [0.12, 0.2, 0.4], fR: [-0.12, 0.09, -0.36], tR: [0, 0.6] }],
    [hit - 190, { at: [side * (a + 0.12), 0, z], yaw: -side * 1.35, hip: [0, 0.92, 0], hipT: [0, 0, 0], chest: [0.2, -0.1, 0], ...up, fL: [0.12, 0.09, 0.34], fR: [-0.12, 0.14, -0.3], tR: [0, 0.4] }],
    [hit, { at: [side * a, 0, z], yaw: -side * 1.35, hip: [0, 0.9, 0], chest: [0.1, 0.02, 0], ...up, hR: [-0.1, 1.66, 0.3], fL: [0.12, 0.09, 0.3], fR: [-0.12, 0.09, -0.24] }],
    [hit + 230, { at: [side * (a + 0.1), 0, z], yaw: -side * 1.5, hip: [0, 0.7, -0.14], hipT: [0, -0.4, 0.1], chest: [0.5, -0.7, 0.2], head: [0.3, -0.9, 0], hR: [-0.5, 1.5, -0.1], eR: [-1, 0, 0], eL: [1, 0, 0], fL: [0.16, 0.09, 0.36], fR: [-0.14, 0.09, 0.1] }],
    [hit + 560, { at: [side * (a + 0.3), 0, z], yaw: -side * 1.5, hip: [0, 0.17, -0.3], hipT: [0, -1.35, 0.1], chest: [0.2, -1.5, 0.1], head: [0.3, -1.3, 0.1], hR: [-0.65, 0.12, -0.6], eR: [-1, 0.4, 0], eL: [1, 0.3, 0], hL: [0.6, 0.1, -0.5], fL: [0.2, 0.1, 0.5], fR: [-0.2, 0.2, 0.36], kL: [0.5, 1, 0.2], kR: [-0.4, 1, 0.2], tL: [0.5, -1.1], tR: [-0.5, -0.9] }],
];
const F1 = FOE(1, 1.18, 520, 0.0), F2 = FOE(-1, 1.28, 1000, 0.05);
const F3 = [
    [0, { at: [3.0, 0, -0.8], yaw: -1.4, hip: [0, 0.94, 0], ...up, fL: [0.12, 0.09, 0.2], fR: [-0.12, 0.09, -0.2] }],
    [1150, { at: [2.3, 0, -0.8], yaw: -1.4, hip: [0, 0.92, 0], ...up, fL: [0.12, 0.2, 0.4], fR: [-0.12, 0.09, -0.36], tR: [0, 0.5] }],
    [HIT, { at: [1.25, 0, -0.6], yaw: -1.3, hip: [0, 1.04, 0], chest: [0.1, -0.12, 0], ...up, fL: [0.12, 0.42, 0.5], fR: [-0.12, 0.3, -0.5], tL: [0, -0.3], tR: [0, 0.9] }],
];
const STANCE = [
    [0, { at: [0.02, 0, 0], yaw: 0.34, hip: [0, 0.90, 0], hipT: [0, 0.05, 0], chest: [-0.02, 0.06, 0], head: [-0.32, 0.12, 0.05], hR: [-0.17, 1.20, 0.30], eR: [-0.5, -1, 0.05], eL: [0.6, -1, 0], fL: [0.17, 0.09, 0.30], fR: [-0.21, 0.09, -0.26], tL: [0.10, 0], tR: [-0.75, 0] }],
    [2100, { at: [0.02, 0, 0], yaw: 0.31, hip: [0, 0.885, 0], hipT: [0, 0.05, 0], chest: [-0.04, 0.08, 0], head: [-0.30, 0.15, 0.04], hR: [-0.18, 1.22, 0.29], eR: [-0.5, -1, 0.05], eL: [0.6, -1, 0], fL: [0.17, 0.09, 0.30], fR: [-0.21, 0.09, -0.26], tL: [0.10, 0], tR: [-0.75, 0] }],
];

export default {
    id: "film-kill-bill", dur: 3700, hit: HIT, hold: 90, prepare: () => G.prepare(),
    word: (S) => wordPic(S, "bill", { font: "900 $px 'Arial Narrow', 'Liberation Sans Narrow', 'Roboto Condensed', Impact, Arial, sans-serif", size: 150, sx: 0.92, gap: 5, max: 0.84, face: [[0, "#17110a"], [1, "#050403"]], edge: [[0, "#17110a"], [1, "#050403"]], edgeW: 3.5, wear: 0 }),
    blue(S, t, c) {
        const X = keys(t, [[0, 0.5], [520, 0.35], [1000, -0.3], [1400, 0.02], [HIT, 0.05]]), Z = keys(t, [[0, 4.6], [900, 4.9], [1400, 4.3], [HIT, 3.7, ease.in2]]);
        const jolt = [520, 1000].reduce((m, s) => m + (t >= s ? Math.exp(-(t - s) / 80) : 0), 0);
        const cam = camera([X * 1.7, 0.95 + jolt * 0.02, Z], [X, 1.02, 0], 2.6, keys(t, [[0, 0.04], [520, -0.03], [1000, 0.03], [1500, 0]]));
        const list = [armed(perform(t, BRIDE), 30, keys(t, BLADE)), armed(perform(t, F1), 1, keys(t, [[0, R(0, 0.8, 0.6)], [330, R(0.1, 0.8, -0.5)], [520, R(0, 0.8, 0.5)], [1080, R(-0.9, 0.1, -0.2)]]), t < 560), armed(perform(t, F2), 1, keys(t, [[0, R(0, 0.8, 0.6)], [810, R(0.1, 0.8, -0.5)], [1000, R(0, 0.8, 0.5)], [1560, R(-0.9, 0.1, -0.2)]]), t < 1040), armed(perform(t, F3), 1, R(0.1, 0.8, -0.5))];
        this._cam = cam; return G.put(S, c, "fight", { ...cam.vals, ...cast(...list), Md: 0, Lp: [X * 0.6, 0, 0] });
    },
    draw(S, t) {
        if (this._k !== S.text + S.W) { this._k = S.text + S.W; this.word(S); }
        const { ctx } = S, hw = S.hw, after = t - HIT;
        if (after < 0) {
            if (!this.blue(S, t, ctx)) plain(S, "#0a3fd0", "#020a2c");
            trail(S, t, this._cam);
            S.bloom(0.5);
        } else {
            const T = after, y = perform(T, STANCE), k = keys(T, [[0, 0], [560, 0.05], [1020, 1, ease.inOut], [2100, 1.05, ease.out2]]), mix = (a, b) => a.map((v, i) => lerp(v, b[i], k));
            const cam = camera(mix([0.30, 1.42, 2.1], [0.02, 0.62, 4.3]), mix([-0.06, 1.46, 0], [0.04, 0.60, 0]), lerp(3.3, 2.42, k), lerp(-0.05, 0, k));
            y.sw = 0.162; const far = nobody(), v = { ...cam.vals, ...cast(armed(y, 30, R(-1, 0.55, 0.05)), far, far, far), Md: 1, Lp: [0, 0, 0] };
            if (!G.put(S, ctx, "fight", v)) plain(S, "#ffc400", "#f0a800");
            snow(S, t);
            this.title(S, t, after);
            // the old picture, cut in two, falls away
            const gap = seg(after, 70, 760, ease.in2), open = seg(after, 0, 110, ease.out3);
            if (gap < 1) {
                const pic = S.bake("blue", S.w, 1000, (c) => { if (!this.blue(S, HIT - 1, c)) { c.fillStyle = "#0a3fd0"; c.fillRect(-hw, -500, S.w, 1000); } });
                for (const s of [-1, 1]) {
                    ctx.save(); ctx.rotate(CUT); ctx.translate(s * gap * 460 + s * open * 10, s * (gap * 900 + open * 9)); ctx.rotate(s * gap * 0.16);
                    ctx.beginPath(); ctx.rect(-3000, s < 0 ? -3000 : 0, 6000, 3000); ctx.save(); ctx.clip(); ctx.rotate(-CUT); ctx.drawImage(pic, -hw, -500, S.w, 1000); ctx.restore();
                    ctx.strokeStyle = "rgba(235,250,255,0.95)"; ctx.lineWidth = 3.5; ctx.beginPath(); ctx.moveTo(-1500, 0); ctx.lineTo(1500, 0); ctx.stroke();
                    ctx.restore();
                }
            }
            const l = 1 - seg(after, 40, 260);
            if (l > 0) { const k = seg(after, -10, 60, ease.out2); S.beam((c) => { const e = lerp(-1.15, 1.15, k) * hw * 1.1; c.moveTo(-hw * 1.3, -Math.tan(CUT) * hw * 1.3); c.lineTo(e, Math.tan(CUT) * e); }, "#bfe6ff", 9 * l, l); }
            S.bloom(0.35 * l + 0.1);
        }
        S.flash(after >= 0 ? 0.22 * Math.exp(-after / 50) : 0, "#e8f4ff"); S.bars = 0.42 * seg(t, 0, 260, ease.out3); S.grainA = 0.045;
    },
    title(S, t, after) {
        const { ctx } = S, k = seg(after, 960, 1090, ease.out4), out = 1 - seg(t, 3470, 3680); if (k <= 0) return;
        const T = this.word(S), cut = seg(after, 1260, 1360, ease.out3), Y = 258, z = lerp(1.5, 1, k), sl = -0.085;
        ctx.save(); ctx.globalAlpha = k * out; ctx.translate(0, Y); ctx.scale(z, z);
        for (const s of [-1, 1]) { ctx.save(); ctx.rotate(sl); ctx.beginPath(); ctx.rect(-hwOf(S), s < 0 ? -400 : 0, 2 * hwOf(S), 400); ctx.clip(); ctx.rotate(-sl); ctx.translate(s * cut * 9, s * cut * 2); putWord(ctx, T); ctx.restore(); }
        const f = 1 - seg(after, 1340, 1540); if (cut > 0 && f > 0) { ctx.rotate(sl); ctx.fillStyle = rgba("#ffffff", f); const L = T.w * 0.55; ctx.beginPath(); ctx.moveTo(-L, 0); ctx.lineTo(lerp(-L, L, cut), -5 * f); ctx.lineTo(lerp(-L, L, cut), 5 * f); ctx.fill(); }
        ctx.restore();
    },
};
const hwOf = (S) => S.hw * 1.2;
/** The path of the blade: a bright ribbon through where its tip has just been. */
function trail(S, t, cam) {
    const P = []; for (let i = 0; i <= 30; i++) { const q = t - i * 4, a = armed(perform(q, BRIDE), 30, keys(q, BLADE)), y = norm(sub(a.joint(5), a.joint(4))), D = norm(add(norm(mul(turn(perform(q, BRIDE).yaw), keys(q, BLADE))), y, 0.25)), h = add(a.joint(5), y, 0.06); P.push([cam.toScreen(add(h, D, 0.82)), cam.toScreen(add(h, D, 0.5))]); }
    const far = P.slice(1).reduce((m, p, i) => m + Math.hypot(p[0][0] - P[i][0][0], p[0][1] - P[i][0][1]), 0), f = clamp((far - 60) / 260); if (f <= 0) return;
    for (const c of [S.ctx, S.g]) { c.save(); c.globalCompositeOperation = "lighter"; for (let i = 0; i < 30; i++) { const [a, b] = P[i], [d, e] = P[i + 1], k = (1 - i / 30) ** 1.6 * f; c.fillStyle = rgba(i < 5 ? "#eaf7ff" : "#58b4ff", 0.16 * k); c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(d[0], d[1]); c.lineTo(e[0], e[1]); c.lineTo(b[0], b[1]); c.fill(); c.strokeStyle = rgba("#ffffff", 0.9 * k); c.lineWidth = 3.2 * k + 0.4; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(d[0], d[1]); c.stroke(); } c.restore(); }
}
function snow(S, t) {
    const c = S.ctx; c.fillStyle = "#ffffff";
    for (let i = 0; i < 90; i++) { const d = 0.3 + 0.9 * hash(i), x = ((hash(i + 5) * 1.3 * S.w + Math.sin(t * 0.001 * (1 + d) + i) * 30 - t * 0.05 * d) % (S.w * 1.2)) - S.w * 0.6, y = ((hash(i + 9) * 1100 + t * 0.16 * d) % 1100) - 550; c.globalAlpha = 0.5 + 0.4 * hash(i + 2); c.beginPath(); c.arc(x, y, 1.5 + 4.2 * d * d, 0, TAU); c.fill(); }
    c.globalAlpha = 1;
}
