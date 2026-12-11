/**
 * c2c_film_fx/wild_kit.mjs - the body of the "wild" film scenes (L9.511): a fitted human, woman or man, on top of body3d.mjs.
 *
 * A scene gives two small GLSL functions: headFor(p, kind) -> (distance, material) for the head, and wear(...) for what the
 * body carries. Materials: 1 costume, 2 skin, 5 hair, 6 shoe, 7 blade, 10 eye. kind (K.x) >= 30 = a woman's figure.
 */
import { BODY, add, cross, mul, norm, pose, sub, turn } from "./body3d.mjs";

const PARTS = BODY.slice(0, BODY.indexOf("#ifdef HERO")), TAIL = BODY.slice(BODY.lastIndexOf("#endif") + 6);
const MAN = `
vec2 man(vec3 p,int k){
 int j=k*16,b=k*7;vec4 kd=K[k];float f=step(29.5,kd.x);vec2 r=vec2(1e3,1.);vec3 c=(p-J[j+13])*B[b+1],q=(p-J[j+12])*B[b];
 vec3 hp=(p-J[j+15])*B[b+2];float hb=length(hp-vec3(0,-.03,-.01))-.25;if(hb>.12)put(r,hb,5.);else r=headFor(hp,kd.x);
 put(r,cap(p,J[j+14]-vec3(0,.02,0),J[j+15]+B[b+2]*vec3(0,-.055,-.018),mix(.062,.049,f),mix(.055,.044,f)),2.);
 float lg=1e3;
 for(int s=ZERO;s<2;s++){int i=j+6+s*3;vec3 h=J[i],n=J[i+1],a=J[i+2];float d=smin(cap(p,h,n,.097,mix(.064,.058,f)),cap(p,n,mix(n,a,.35),.060,mix(.060,.056,f)),.04);d=smin(d,cap(p,mix(n,a,.25),a,mix(.057,.052,f),mix(.043,.036,f)),.05);
  d+=.0022*sin(dot(p-n,normalize(h-a))*70.+4.*sin(dot(p,vec3(17.,9.,23.))))*smoothstep(.16,.0,length(p-n));lg=s==0?d:smin(lg,d,.03);
  vec3 o=(p-a)*B[b+5+s];float sh=smin(ell(o-vec3(0,-.045,.08),vec3(.042,.036,.1)),ell(o-vec3(0,-.03,-.004),vec3(.041,.054,.056)),.04);sh=max(sh,-o.y-.076);sh=min(sh,box(o-vec3(0,-.077,.058),vec3(.041,.010,.123),.008));put(r,sh,6.);}
 float ch;
 if(f<.5){ch=ell(c-vec3(0,.02,-.006),vec3(.185,.235,.118));ch=smin(ch,ell(vec3(abs(c.x)-.083,c.y-.06,c.z-.055),vec3(.092,.074,.052)),.05);}
 else{ch=ell(c-vec3(0,.03,-.004),vec3(.148,.215,.102));ch=smin(ch,ell(vec3(abs(c.x)-.064,c.y-.022,c.z-.058),vec3(.064,.066,.053)),.060);}
 ch=smin(ch,min(cap(p,J[j],J[j+14]-vec3(0,.02,0),mix(.072,.052,f),.05),cap(p,J[j+3],J[j+14]-vec3(0,.02,0),mix(.072,.052,f),.05)),.07);
 ch=smin(ch,ell(p-mix(J[j+12],J[j+13],.45),mix(vec3(.142,.21,.104),vec3(.120,.2,.092),f)),.10);
 float pv=ell(q-vec3(0,-.03,-.010),mix(vec3(.166,.15,.130),vec3(.172,.145,.134),f));lg=smin(lg,pv,.06);
 float tr=smin(ch,lg,.06);tr+=.003*sin(c.y*55.+3.*sin(c.x*18.))*smoothstep(.0,-.12,c.y)*smoothstep(-.32,-.16,c.y);
 for(int s=ZERO;s<2;s++){int i=j+s*3;vec3 a=J[i],e=J[i+1],h=J[i+2];float d=smin(cap(p,a,e,mix(.070,.051,f),mix(.054,.041,f)),cap(p,e,h,mix(.052,.041,f),mix(.040,.031,f)),.03);
  d+=.002*sin(dot(p-e,normalize(h-a))*85.+3.*sin(dot(p,vec3(13.,7.,19.))))*smoothstep(.14,.0,length(p-e));tr=smin(tr,d,.04);
  vec3 o=(p-h)*B[b+3+s];if(length(o)<.30)put(r,hand(o,s==0?kd.y:kd.z,s==0?1.:-1.),2.);else put(r,length(o)-.22,2.);}
 put(r,tr,1.);wear(p,k,c,q,hp,tr,r);return r;}
`;
/** Body code for a shader (after HEAD and #define BODIES n). `code` holds headFor() and wear(). */
export const figure = (code) => PARTS + code + MAN + TAIL;

/** A woman's head: lady(p, age) = the face, age = 0 young, 1 older and softer. ladyPaint() and eyePaint() give its colour. */
export const LADY = `
vec2 lady(vec3 p,float age){
 vec2 r=vec2(1e3,2.);vec3 a=vec3(abs(p.x),p.yz);float w=.0035*age;
 float d=ell(p-vec3(0,.034,-.016),vec3(.072,.090,.095));
 d=smin(d,ell(p-vec3(0,-.030,.022),vec3(.053+w,.072,.064)),.05);
 d=smin(d,ell(p-vec3(0,-.087,.058),vec3(.017+w,.016,.018)),.040);
 d=smin(d,ell(a-vec3(.040,-.020,.054),vec3(.019+w,.018,.019)),.030);
 d=smin(d,cap(a,vec3(0,.036,.079),vec3(.042,.034,.062),.009,.007),.022);
 d=smax(d,-(length(a-vec3(.0325,.010,.1015))-.0195),.018);
 float nose=smin(cap(p,vec3(0,.014,.083),vec3(0,-.023,.1010),.0052,.0082),ell(a-vec3(.0088,-.0275,.0915),vec3(.0062,.0052,.0085)),.009);
 d=smin(d,nose,.012);
 d=smin(d,cap(a,vec3(.0045,-.0545,.0855),vec3(.0205,-.0595,.0745),.0056,.0020),.007);
 d=smin(d,cap(a,vec3(0,-.0668,.0840),vec3(.0150,-.0645,.0755),.0074,.0030),.007);
 d=smax(d,-cap(a,vec3(0,-.0605,.0955),vec3(.0215,-.0600,.0790),.0020,.0009),.004);
 put(r,d,2.);
 vec3 e=a-vec3(.0315,.0105,.0712);float l=length(e);put(r,l-.0150,10.);
 put(r,max(l-.0170,.0053-.0008*age-abs(e.y+.0006-.16*(e.x-.002))+.10*abs(e.x)),2.);
 return r;}
vec3 ladyPaint(vec3 hp,vec3 sk,vec3 brow,vec3 lip,float shade){vec2 f=vec2(abs(hp.x),hp.y);float fr=step(.02,hp.z);vec3 c=sk*(.95+.08*n3(hp*70.));
 c=mix(c,sk*vec3(1.02,.66,.58),.40*smoothstep(.032,.004,length((f-vec2(.043,-.024))*vec2(1.,1.3)))*fr);
 float up=length((f-vec2(.0075,-.0555))*vec2(.60,1.7)),lo=length((f-vec2(0.,-.0665))*vec2(.60,1.25));c=mix(c,lip,.85*fr*smoothstep(.0108,.0075,min(up,lo)));
 c*=1.-.75*fr*smoothstep(.0022,.0008,abs(f.y+.0603))*step(f.x,.020);
 vec2 e=f-vec2(.0318,.0105);e.y-=.16*e.x;float ow=length(e*vec2(.74,1.75));c=mix(c,c*vec3(.45,.36,.40),shade*fr*smoothstep(.034,.012,length((e-vec2(0,.006))*vec2(.85,1.2))));
 c=mix(c,vec3(.015,.010,.010),fr*smoothstep(.0022,.0008,abs(ow-.0122))*(e.y>0.?1.:.45));
 vec2 b=f-vec2(.030,.0345);b.y-=.16*b.x-9.*b.x*b.x;c=mix(c,brow,.9*fr*smoothstep(.0032,.0018,abs(b.y)+.05*max(b.x,0.))*smoothstep(.0215,.0175,abs(b.x)));
 c*=1.-.6*fr*smoothstep(.0040,.0020,length((f-vec2(.0062,-.0335))*vec2(.8,1.3)));
 return c;}
vec3 eyePaint(vec3 hp,vec3 iris,float ex){vec2 e=vec2(hp.x-sign(hp.x)*.0315,hp.y-.0105);e.x-=ex;float r=length(e);vec3 c=mix(vec3(.72,.70,.68),iris*(.6+.8*smoothstep(.002,.0070,r)),smoothstep(.0084,.0072,r));c=mix(c,vec3(.003),smoothstep(.0038,.0030,r));c*=.45+.55*smoothstep(.0075,.001,e.y);return c+smoothstep(.0020,.0010,length(e-vec2(-.0024,.0030)))*1.6;}
`;

/** A sword in the right hand, blade out of the thumb side. Materials 7 blade, 8 guard, 4 grip. */
export const SWORD = `
void sword(vec3 p,int k,inout vec2 r){vec3 g=(p-J[k*16+5])*B[k*7+4]-vec3(0,.062,.030);vec2 D=normalize(vec2(-1.,.25));float u=dot(g.xy,D),v=dot(g.xy,vec2(-D.y,D.x)),w=g.z;
 if(abs(u-.35)>.75||abs(v)>.4||abs(w)>.3){put(r,max(max(abs(u-.35)-.65,abs(v)-.1),abs(w)-.1),7.);return;}
 float vc=v+.055*u*u;put(r,box(vec3(u-.44,vc,w*(1.+.0)),vec3(.39,.0135,.0042),.001)+.004*smoothstep(.76,.83,u),7.);
 put(r,box(vec3(u-.05,length(vec2(v,w))-.0,0.),vec3(.005,.036,.1),.002),8.);put(r,cap(vec3(u,v,w),vec3(-.22,-.004,0),vec3(.045,0,0),.0155,.0145)+.0012*sin(u*260.),4.);}`;
/** pose() with a blade that points along `dir` (in the body's own space). two = the left hand holds the same grip. */
export function armed(ps, kind, dir, two = true, wide = 0.75) {
    const Y = turn(ps.yaw || 0), D = norm(mul(Y, dir)), inv = turn(-(ps.yaw || 0)), p = { ...ps, curl: [two ? 0.95 : 0.4, 0.95] };
    const a = pose(p, kind), y = norm(sub(a.joint(5), a.joint(4))); p.nR = mul(inv, cross(y, D)); p.dR = [0, 0, 0];
    if (two) { const t = mul(inv, sub(add(a.joint(5), D, -0.13), p.at || [0, 0, 0])); p.hL = t; let b = pose(p, kind), yl = norm(sub(b.joint(2), b.joint(1))); p.hL = add(t, mul(inv, yl), -0.05); b = pose(p, kind); yl = norm(sub(b.joint(2), b.joint(1))); p.nL = mul(inv, cross(D, yl)).map((v) => -v); }
    return pose(p, kind, 0, wide);
}
/** A body nobody sees: far below the floor. */
export const nobody = () => { const b = pose({ at: [0, -90, 0] }, 1); return b; };
