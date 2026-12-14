/** c2c_film_fx/machines_bike.mjs - the red bike and its rider for scene_neo_slide, drawn as ink-and-paint shapes (L9.511). */
import { TAU, hash, poly } from "./lib.mjs";

const INK = "#08050d", RED = "#c50f1b", DARK = "#5a0712", DEEP = "#2c040d", HI = "#f2402f", GLINT = "#ffd0c0";

/** Bike + rider seen from the left side. Ground at y = 0, nose to the left; the picture covers x -480..460, y -380..40. */
export function bike(S) {
    return S.bake("ns:bike", 940, 420, (c) => {
        c.translate(10, 170);
        const path = (f, fill, line = 3, stroke = INK) => { c.beginPath(); f(); if (fill) { c.fillStyle = fill; c.fill(); } if (line) { c.strokeStyle = stroke; c.lineWidth = line; c.lineJoin = "round"; c.stroke(); } };
        const inside = (f, g) => { c.save(); c.beginPath(); f(); c.clip(); g(); c.restore(); };
        const tone = (col, f) => { c.fillStyle = col; c.beginPath(); f(); c.fill(); }, ink = (w, f, col = INK) => { c.strokeStyle = col; c.lineWidth = w; c.lineCap = "round"; c.beginPath(); f(); c.stroke(); };
        const M = (x, y) => c.moveTo(x, y), L = (x, y) => c.lineTo(x, y), Q = (a, b, x, y) => c.quadraticCurveTo(a, b, x, y), K = (a, b, d, e, x, y) => c.bezierCurveTo(a, b, d, e, x, y), Z = () => c.closePath();
        const k = { c, path, inside, tone, ink, M, L, Q, K, Z };
        wheel(k, 280, -86, 86); wheel(k, -300, -82, 82);
        chassis(k);
        // tail cowl over the rear wheel, with the back rest
        const tail = () => { M(146, -124); K(150, -150, 152, -196, 172, -208); Q(196, -218, 232, -212); L(398, -190); Q(412, -186, 404, -172); L(392, -150); Q(340, -158, 318, -168); Q(262, -186, 214, -150); Q(196, -134, 186, -104); L(150, -102); Z(); };
        path(tail, RED, 3.6);
        inside(tail, () => { tone(DARK, () => { M(140, -110); Q(176, -176, 250, -182); L(420, -172); L(420, -90); L(140, -90); }); tone(DEEP, () => { M(150, -90); Q(180, -158, 250, -168); L(420, -158); L(420, -90); }); tone(HI, () => { M(168, -196); Q(184, -212, 234, -206); L(404, -184); L(402, -180); Q(250, -200, 200, -200); Q(180, -198, 168, -178); }); ink(2, () => { M(252, -210); L(240, -172); M(330, -200); L(322, -168); }); });
        ink(2.4, () => { M(182, -206); Q(204, -212, 236, -206); L(330, -194); }, GLINT);
        path(() => { M(392, -186); L(410, -183); L(400, -158); L(386, -160); Z(); }, "#ff2c22", 2.6); for (let i = 0; i < 4; i++) ink(3, () => { M(276 + i * 13, -186); L(272 + i * 13, -174); }, "#25040c");
        path(() => { M(60, -112); Q(128, -112, 158, -194); L(146, -198); Q(118, -132, 54, -130); Z(); }, "#15111d", 3); ink(2, () => { M(78, -122); Q(126, -126, 148, -184); }, "#4a4460");
        // main shell: a long wedge from the nose to the seat, open over the front wheel
        const shell = () => { M(-438, -112); Q(-426, -146, -372, -168); Q(-290, -200, -186, -208); L(-112, -200); Q(-82, -188, -62, -152); Q(-10, -128, 70, -126); L(122, -116); L(106, -86); Q(40, -84, 6, -62); L(-52, -36); Q(-128, -30, -164, -42); Q(-180, -60, -190, -92); Q(-206, -160, -286, -172); Q(-360, -172, -384, -118); Q(-410, -104, -438, -112); };
        path(shell, RED, 4);
        inside(shell, () => {
            tone(DARK, () => { M(-450, -100); Q(-330, -160, -250, -160); Q(-120, -160, -70, -120); Q(10, -104, 130, -112); L(130, -20); L(-450, -20); });
            tone(DEEP, () => { M(-200, -110); Q(-110, -110, -60, -86); Q(20, -80, 130, -96); L(130, -10); L(-200, -10); });
            tone(HI, () => { M(-424, -132); Q(-380, -166, -270, -186); L(-188, -200); L(-116, -194); Q(-200, -188, -270, -174); Q(-370, -158, -424, -132); });
            ink(2.6, () => { M(-206, -206); Q(-186, -150, -126, -108); L(-118, -40); M(-118, -106); Q(-50, -108, 60, -122); M(-118, -78); L(-30, -70); M(-260, -196); L(-236, -170); });
            for (let i = 0; i < 6; i++) ink(4.4, () => { M(-104 + i * 14, -96); L(-96 + i * 14, -78); }, "#1a0209"); for (let i = 0; i < 4; i++) ink(3, () => { M(-104, -62 + i * 7); L(-58 + i * 4, -58 + i * 6); }, "#1a0209");
            for (const [x, y] of [[-150, -138], [-138, -96], [-132, -54], [-48, -104], [10, -112]]) { tone("#f0b0a0", () => c.arc(x, y, 1.8, 0, TAU)); }
        });
        ink(2.8, () => { M(-404, -146); Q(-350, -174, -262, -188); L(-206, -198); }, GLINT);
        stickers(c);
        path(() => { M(-432, -116); Q(-420, -140, -392, -152); L(-384, -136); Q(-402, -126, -406, -110); Z(); }, "#fff4cf", 3); ink(2, () => { M(-424, -120); L(-394, -144); }, "#ffffff");
        rider(k);
        // tall curved screen in front of the rider's hands
        const glass = () => { M(-232, -204); K(-204, -252, -152, -286, -104, -300); Q(-92, -300, -92, -290); Q(-116, -244, -104, -200); L(-186, -208); Z(); };
        c.save(); c.globalAlpha = 0.42; path(glass, "#1f90a8", 0); c.restore(); path(glass, null, 3.4); ink(3.4, () => { M(-208, -216); Q(-172, -262, -112, -288); }, "#dffcff"); ink(1.6, () => { M(-190, -214); Q(-160, -250, -114, -276); }, "#dffcff");
        // night grade: cold light from behind, darkness towards the road
        c.globalCompositeOperation = "source-atop"; const g = c.createLinearGradient(0, -210, 0, 0); g.addColorStop(0, "rgba(6,4,22,0)"); g.addColorStop(1, "rgba(6,4,22,.62)"); c.fillStyle = g; c.fillRect(-500, -400, 1000, 460);
        const h = c.createLinearGradient(440, -330, 120, -120); h.addColorStop(0, "rgba(120,215,255,.42)"); h.addColorStop(1, "rgba(120,215,255,0)"); c.fillStyle = h; c.fillRect(-500, -400, 1000, 460);
    }, 1.3);
}

function wheel({ c, path, inside, tone, ink }, x, y, r) {
    const ring = (q) => () => c.arc(x, y, q, 0, TAU);
    path(() => c.arc(x + 13, y - 1, r * 0.98, 0, TAU), "#040308", 0); path(ring(r), "#100e18", 3.6);
    ink(1.6, () => { for (let i = 0; i < 46; i++) { const a = (i / 46) * TAU; c.moveTo(x + Math.cos(a) * (r - 2), y + Math.sin(a) * (r - 2)); c.lineTo(x + Math.cos(a + 0.05) * (r - 10), y + Math.sin(a + 0.05) * (r - 10)); } }, "#2f2b42");
    ink(3, () => c.arc(x, y, r - 5, Math.PI * 1.05, Math.PI * 1.7), "#6b6690");
    path(ring(r * 0.76), "#3b384c", 3.4);
    inside(ring(r * 0.76), () => {
        tone("#1c1a28", () => c.arc(x + 12, y + 16, r * 0.78, 0, TAU)); tone("#66627e", () => c.arc(x - 16, y - 20, r * 0.5, 0, TAU)); tone("#4a465e", () => c.arc(x - 8, y - 8, r * 0.5, 0, TAU));
        for (let i = 0; i < 10; i++) { const a = (i / 10) * TAU; c.save(); c.translate(x, y); c.rotate(a); path(() => c.roundRect(r * 0.42, -4.5, r * 0.24, 9, 4.5), "#0b0912", 1.6); c.restore(); }
    });
    path(ring(r * 0.36), RED, 3); inside(ring(r * 0.36), () => tone(DARK, () => c.arc(x + 8, y + 10, r * 0.36, 0, TAU))); path(ring(r * 0.23), "#b9b5cc", 2.6); path(ring(r * 0.12), "#1c1a28", 2); ink(2.4, () => c.arc(x, y, r * 0.18, Math.PI, Math.PI * 1.6), "#ffffff");
    c.strokeStyle = "rgba(120,200,255,.5)"; c.lineWidth = 2; c.beginPath(); c.arc(x, y, r * 0.7, -0.6, 0.5); c.stroke();
}

function chassis({ c, path, inside, tone, ink, M, L, Q, Z }) {
    path(() => { M(-200, -130); L(150, -130); L(206, -96); L(140, -28); L(-120, -24); L(-186, -60); Z(); }, "#0d0b15", 3);
    // swing arm with its rib, shock spring
    const arm = () => { M(96, -108); L(270, -104); L(292, -84); L(276, -66); L(104, -62); Z(); };
    path(arm, "#57536c", 3); inside(arm, () => { tone("#9a96b2", () => { M(96, -108); L(270, -104); L(276, -96); L(100, -98); }); tone("#2b2839", () => { M(96, -76); L(290, -78); L(290, -50); L(96, -50); }); for (let i = 0; i < 5; i++) ink(2, () => { M(124 + i * 28, -98); L(136 + i * 28, -74); }, "#23202f"); });
    path(() => c.arc(280, -86, 13, 0, TAU), "#8e8aa6", 2.6); path(() => c.arc(280, -86, 5, 0, TAU), "#1a1824", 1.5);
    ink(13, () => { M(120, -70); L(176, -138); }, "#15121d"); for (let i = 0; i < 7; i++) ink(3.4, () => { M(119 + i * 8, -80 - i * 9); L(133 + i * 8, -73 - i * 9); }, i % 2 ? "#ffc23a" : "#c88a18");
    // engine: covers, fins, bolts
    for (let i = 0; i < 9; i++) path(() => c.roundRect(-36 + i * 13, -72, 8, 36, 3), i % 2 ? "#78748e" : "#4a475a", 1.6);
    path(() => c.arc(98, -58, 25, 0, TAU), "#6a667f", 3); path(() => c.arc(98, -58, 15, 0, TAU), "#2b2839", 2); ink(2.4, () => c.arc(98, -58, 20, Math.PI, Math.PI * 1.6), "#d6d2e6"); for (let i = 0; i < 6; i++) tone("#d6d2e6", () => c.arc(98 + Math.cos(i * 1.05) * 20, -58 + Math.sin(i * 1.05) * 20, 1.8, 0, TAU));
    // twin pipes along the bottom
    for (const [dy, col] of [[0, "#8a869e"], [-13, "#6b677f"]]) { const p = () => { M(-104, -40 + dy); Q(60, -18 + dy, 300, -34 + dy * 1.3); L(312, -46 + dy * 1.3); Q(60, -32 + dy, -100, -52 + dy); Z(); }; path(p, col, 2.6); ink(2, () => { M(-86, -46 + dy); Q(60, -26 + dy, 300, -41 + dy * 1.3); }, "#f0edff"); path(() => c.ellipse(307, -40 + dy * 1.3, 5, 8, 0.1, 0, TAU), "#1a0c12", 2); }
    tone("rgba(255,120,40,.55)", () => { M(210, -42); L(300, -41); L(306, -35); L(220, -36); });
}

/** Our own stickers, no real brands. */
function stickers(c) {
    c.textAlign = "center"; c.textBaseline = "middle"; c.lineWidth = 1.6; c.strokeStyle = INK;
    const tag = (x, y, w, h, rot, bg, fg, text) => { c.save(); c.translate(x, y); c.rotate(rot); c.fillStyle = bg; c.beginPath(); c.roundRect(-w / 2, -h / 2, w, h, 2); c.fill(); c.stroke(); c.fillStyle = fg; c.font = `900 ${h * 0.82}px system-ui, sans-serif`; c.fillText(text, 0, 0.6); c.restore(); };
    tag(-158, -176, 40, 15, 0.1, "#efe9dc", "#15379a", "C2C"); tag(-154, -156, 46, 10, 0.16, "#f2c230", INK, "RENDER"); tag(290, -199, 40, 11, 0.13, "#efe9dc", "#a30a14", "DONE"); tag(-20, -96, 30, 9, 0.06, "#15379a", "#efe9dc", "4K");
    for (const [x, y, r, col] of [[-232, -186, 8, "#f2c230"], [222, -198, 7, "#efe9dc"]]) { c.fillStyle = col; c.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, q = i % 2 ? r * 0.42 : r; c.lineTo(x + Math.cos(a) * q, y + Math.sin(a) * q); } c.closePath(); c.fill(); c.stroke(); }
    c.fillStyle = "#efe9dc"; c.beginPath(); poly(c, [[-352, -166], [-322, -176], [-300, -170], [-334, -160]]); c.fill();
}

/** The rider, about seven and a half heads tall, low in the seat, one boot sliding on the road. */
function rider({ c, path, inside, tone, ink, M, L, Q, K, Z }) {
    const skin = "#d99a78", shade = "#8a4a42", red = "#b50d18", deep = "#4c0611", lite = "#ee4434";
    // far arm
    path(() => { M(4, -262); Q(-40, -236, -84, -222); L(-124, -224); L(-122, -208); L(-80, -206); Q(-20, -214, 22, -236); Z(); }, deep, 2.8);
    // near leg: hip - knee - ankle
    const leg = () => { M(124, -150); Q(70, -178, 18, -190); Q(-12, -194, -20, -172); Q(-28, -148, -46, -112); L(-70, -66); L(-36, -54); Q(-14, -86, 6, -120); Q(12, -140, 22, -146); Q(70, -126, 112, -112); Q(136, -124, 124, -150); };
    path(leg, "#232a48", 3.2);
    inside(leg, () => {
        tone("#10132a", () => { M(130, -110); Q(60, -134, 16, -156); Q(0, -140, -16, -104); L(-50, -40); L(140, -60); }); tone("#4a5a8e", () => { M(100, -158); Q(50, -178, 12, -184); Q(-10, -184, -16, -166); L(-40, -116); L(-34, -116); Q(-12, -152, -4, -168); Q(10, -178, 40, -168); Q(70, -158, 100, -148); });
        ink(2, () => { M(-12, -168); L(6, -158); M(-14, -158); L(2, -150); M(84, -148); Q(94, -134, 90, -120); M(-40, -110); L(-24, -104); });
    });
    const boot = () => { M(-82, -84); L(-32, -66); Q(-44, -40, -50, -18); Q(-50, -6, -62, -4); L(-134, -4); Q(-146, -14, -126, -24); Q(-96, -32, -88, -50); Z(); };
    path(boot, "#2c1d26", 3.2); inside(boot, () => { tone("#120a12", () => { M(-30, -70); Q(-64, -48, -70, -14); L(-140, -8); L(-140, 0); L(-20, 0); }); tone("#7c5550", () => { M(-80, -80); L(-72, -78); Q(-78, -46, -100, -28); L(-108, -28); Q(-88, -46, -80, -80); }); });
    path(() => { M(-84, -88); L(-30, -70); L(-34, -58); L(-88, -76); Z(); }, "#9a8a7c", 2.4); path(() => { M(-66, -54); L(-46, -46); L(-48, -38); L(-70, -46); Z(); }, "#9a8a7c", 2);
    // jacket: short, wide shoulders, folds at the waist
    const body = () => { M(140, -146); K(146, -186, 112, -246, 66, -282); Q(44, -298, 18, -290); Q(-8, -280, -8, -254); Q(6, -206, 60, -148); Q(104, -118, 140, -146); };
    path(body, red, 3.6);
    inside(body, () => {
        tone(deep, () => { M(150, -120); Q(82, -160, 52, -206); Q(26, -246, -14, -262); L(-20, -110); }); tone(lite, () => { M(140, -168); K(134, -206, 104, -248, 66, -274); Q(52, -282, 40, -284); Q(66, -262, 82, -240); Q(112, -202, 128, -160); });
        ink(2.2, () => { M(132, -164); Q(104, -150, 66, -158); M(122, -186); Q(100, -170, 78, -172); M(70, -246); Q(76, -222, 70, -200); M(104, -226); Q(92, -214, 92, -198); });
        tone("#171019", () => { M(146, -158); Q(106, -138, 58, -158); L(48, -146); L(110, -110); L(150, -130); }); ink(1.5, () => { for (let i = 0; i < 9; i++) { M(64 + i * 9, -152 + Math.sin(i * 0.5) * 4); L(66 + i * 9, -140); } }, "#3a2c3c");
    });
    c.save(); c.translate(94, -216); c.rotate(0.95); c.beginPath(); c.roundRect(-17, -6.5, 34, 13, 6.5); c.fillStyle = "#efe9dc"; c.fill(); c.save(); c.clip(); c.fillStyle = "#1d50b4"; c.fillRect(0, -8, 20, 16); c.restore(); c.strokeStyle = INK; c.lineWidth = 2; c.stroke(); c.restore(); // two-tone capsule mark
    head({ c, path, inside, tone, ink, M, L, Q, K, Z }, skin, shade);
    path(() => { M(-6, -284); Q(8, -302, 34, -304); L(58, -286); Q(40, -262, 4, -262); Z(); }, red, 3); ink(2, () => { M(6, -276); Q(22, -284, 46, -286); }, lite);
    // near arm: shoulder - elbow - glove on the bar
    const arm = () => { M(60, -262); Q(66, -236, 40, -218); Q(10, -196, -24, -190); L(-104, -204); L(-104, -228); L(-34, -222); Q(-10, -240, -2, -262); Q(8, -284, 34, -284); Q(54, -282, 60, -262); };
    path(arm, red, 3.6);
    inside(arm, () => {
        tone(deep, () => { M(70, -250); Q(40, -222, -22, -206); L(-110, -216); L(-110, -180); L(70, -180); }); tone(lite, () => { M(48, -276); Q(20, -286, 6, -258); Q(-6, -232, -34, -216); L(-104, -224); L(-104, -220); L(-30, -211); Q(0, -226, 14, -254); Q(24, -272, 48, -270); });
        ink(2, () => { M(-30, -218); L(-14, -200); M(-20, -226); L(0, -206); M(-8, -236); Q(6, -226, 18, -224); M(-84, -226); L(-82, -206); });
    });
    const glove = () => { M(-98, -232); Q(-124, -240, -136, -226); Q(-140, -206, -126, -200); L(-98, -202); Z(); }; path(glove, "#1c141f", 3); ink(2.2, () => { M(-130, -226); L(-114, -230); M(-132, -216); L(-118, -218); M(-130, -208); L(-118, -209); }, "#5f5068");
}

function head({ c, path, inside, tone, ink, M, L, Q, K, Z }, skin, shade) {
    c.save(); c.translate(-2, -318); c.rotate(-0.05);                                                                   // origin: the middle of the head, face to the left
    path(() => { M(-4, 18); L(24, 6); L(34, 36); L(2, 40); Z(); }, shade, 2.6);
    const f = () => { M(-27, -20); Q(-31, -12, -30, -6); Q(-31, -2, -37, 6); Q(-38, 9, -32, 10); Q(-33, 13, -34, 15); L(-31, 17.5); Q(-33, 20, -31, 22.5); Q(-31, 31, -22, 32); Q(-8, 30, 8, 18); L(20, -2); Q(22, -30, 0, -34); Q(-20, -34, -27, -20); };
    path(f, skin, 2.8); inside(f, () => { tone(shade, () => { M(2, -36); Q(-8, -8, -12, 8); Q(-14, 22, -22, 36); L(30, 36); L(30, -36); }); tone("#f2c09a", () => { M(-30, -22); Q(-34, -6, -38, 6); L(-31, 8); Q(-27, -6, -23, -20); }); });
    ink(2.8, () => { M(-29, -10); Q(-22, -13, -14, -9); }); ink(2.2, () => { M(-27, -3); Q(-22, -6, -16, -3); }); tone("#f4efe8", () => { M(-27, -2.6); Q(-22, -5, -17, -2); L(-19, 1); L(-26, 1); }); tone(INK, () => c.ellipse(-24, -1.4, 1.9, 2.7, 0, 0, TAU)); ink(1.6, () => { M(-33, 17.6); L(-25, 17); M(-30, 23); L(-26, 23); M(-34, 8); L(-32, 9); });
    path(() => { M(1, -5); Q(9, -11, 11, -1); Q(10, 9, 2, 9); Z(); }, shade, 2); ink(1.4, () => { M(4, -2); Q(8, -4, 7, 4); });
    // hair blown back in strands
    const hair = () => { M(-28, -20); Q(-36, -30, -33, -34); Q(-28, -32, -24, -34); Q(-30, -44, -24, -47); Q(-16, -42, -10, -44); Q(-6, -54, 4, -52); Q(6, -46, 16, -46); Q(30, -52, 40, -44); Q(32, -42, 32, -36); Q(48, -36, 52, -26); Q(40, -28, 36, -22); Q(50, -16, 48, -4); Q(38, -12, 32, -8); Q(38, 2, 32, 12); Q(26, 2, 16, 8); L(12, -2); Q(8, -14, 0, -10); L(-2, 2); Q(-6, -10, -6, -18); Q(-12, -10, -14, -18); Q(-18, -14, -20, -22); Q(-24, -16, -28, -20); };
    path(hair, "#1c1119", 2.8); inside(hair, () => { tone("#54323c", () => { M(-30, -30); Q(-8, -46, 22, -40); Q(40, -38, 46, -28); Q(26, -36, 4, -36); Q(-16, -36, -30, -24); }); ink(1.5, () => { for (let i = 0; i < 7; i++) { const a = hash(i + 3); M(-16 + i * 7, -42 + a * 5); Q(-2 + i * 7, -32, 8 + i * 6, -22 + i * 4); } }, "#0a0509"); });
    // goggle strap and goggles pushed up on the forehead
    ink(6, () => { M(-26, -25); Q(0, -31, 34, -20); }, INK); ink(3.4, () => { M(-24, -25); Q(0, -31, 33, -20); }, "#6f6a80"); path(() => { M(-37, -33); Q(-28, -37, -16, -33); L(-15, -22); Q(-26, -20, -35, -23); Z(); }, "#2fb6c8", 2.6); ink(1.8, () => { M(-33, -30); L(-22, -32); }, "#f0ffff");
    c.restore();
}

/** Front view, only seen small and behind the light. */
export function front(c, x, y, s, t) {
    c.save(); c.translate(x, y); c.rotate(Math.sin(t * 0.004) * 0.12); c.scale(s, s);
    c.fillStyle = "#0b0714"; c.beginPath(); c.ellipse(0, -60, 22, 62, 0, 0, TAU); c.fill();
    for (const [pts, col] of [[[[-52, -110], [-30, -180], [30, -180], [52, -110], [34, -60], [-34, -60]], "#a30d18"], [[[-40, -176], [-50, -232], [-26, -262], [26, -262], [50, -232], [40, -176]], "#3a0a1c"]]) { c.fillStyle = col; c.beginPath(); poly(c, pts); c.fill(); }
    c.fillStyle = "#20141e"; c.beginPath(); c.ellipse(0, -284, 20, 27, 0, 0, TAU); c.fill(); c.restore();
}
