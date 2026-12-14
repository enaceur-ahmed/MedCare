import { useEffect, useRef, useState } from 'react';
import { GAITS, GREEN, GREEN_FAR, POSES, gaitFeet, lerpPose, pose, render } from './catRig.js';

// Chat vert virtuel : un personnage SVG articulé (pattes en cinématique inverse, queue en chaîne, tête, yeux et
// oreilles indépendants) piloté par une machine à états. Il se promène dans la fenêtre visible ; un clic sur lui
// ouvre l'assistant RAG existant (onActivate). Le calque ne bloque aucun clic : seule la silhouette du chat est cliquable.
//
// États : idle, walk, run, follow, jump, sit, sleep, groom, stretch, play, curious, react, chat.

const TOP = 110;                 // ne pas marcher sur la barre de navigation
const EDGE = 60;
const INTERACTIVE = 'a,button,input,select,textarea,label,summary,[role="button"],[role="tab"],[contenteditable="true"]';
const D = Math.PI / 180;

const rand = (a, b) => a + Math.random() * (b - a);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const pick = (items) => {
  let r = Math.random() * items.reduce((s, [, w]) => s + w, 0);
  for (const [v, w] of items) { r -= w; if (r <= 0) return v; }
  return items[0][0];
};
const bounds = () => ({ x0: EDGE, x1: Math.max(EDGE, window.innerWidth - EDGE), y0: Math.min(TOP + 60, window.innerHeight - 12), y1: window.innerHeight - 12 });
const clampPt = (x, y) => { const b = bounds(); return [clamp(x, b.x0, b.x1), clamp(y, b.y0, b.y1)]; };
const randomPt = () => { const b = bounds(); return [rand(b.x0, b.x1), rand(b.y0, b.y1)]; };
const reduced = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
const catScale = () => (window.innerWidth < 640 ? 0.68 : 0.9);

// Le chat ne se repose pas sur un bouton, un lien ou un champ de formulaire.
function coversInteractive(el) {
  if (!el) return false;
  const r = el.getBoundingClientRect();
  return [[0.5, 0.5], [0.2, 0.75], [0.8, 0.75], [0.5, 0.25]].some(([fx, fy]) =>
    document.elementsFromPoint(r.left + r.width * fx, r.top + r.height * fy)
      .some((e) => !e.closest('.vcat-layer') && e.closest(INTERACTIVE)));
}

export default function VirtualCat({ open, onActivate, label }) {
  const R = useRef({ legs: [], paws: [], legHalos: [], pawHalos: [], eyes: [], pupils: [], zz: [] }).current;
  const posRef = useRef(null);
  const hitRef = useRef(null);
  const brain = useRef(null);
  const openRef = useRef(open);
  const [hover, setHover] = useState(false);
  const [hearts, setHearts] = useState(0);
  const [still, setStill] = useState(reduced);

  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    if (!mq) return undefined;
    const on = () => setStill(mq.matches);
    mq.addEventListener?.('change', on);
    return () => mq.removeEventListener?.('change', on);
  }, []);

  useEffect(() => {
    let s = catScale();
    const [sx, sy] = clampPt(window.innerWidth * rand(0.5, 0.8), window.innerHeight - 30);
    const B = brain.current = {
      x: sx, y: sy, vx: 0, vy: 0, air: 0, dir: -1, facing: -1,
      act: 'idle', t0: performance.now(), until: performance.now() + 2500, target: null, speed: 0, data: {},
      P: POSES.stand(), phase: 0, wLoc: 0, gaze: [0, 0], gazeT: [0, 0], lookRot: 0, nextGaze: 0,
      blinkAt: performance.now() + 1500, twitchAt: -1e9, nextTwitch: performance.now() + 3000,
      cursor: { x: -1e4, y: -1e4, t: -1e9, speed: 0 }, head: [0, 0], hover: false,
    };

    const place = () => {
      if (posRef.current) posRef.current.style.transform = `translate3d(${B.x.toFixed(1)}px, ${(B.y - B.air).toFixed(1)}px, 0)`;
    };

    // ---------------------------------------------------------------------------- réduit : un chat assis, immobile
    if (still) {
      const b = bounds();
      B.x = b.x1 - 20; B.y = b.y1; B.facing = -1;
      const P = POSES.sit();
      render(R, P, { t: 0, facing: -1, gx: -0.4, gy: 0, earAdd: 0, blink: 1 });
      place();
      const onResize = () => { const bb = bounds(); B.x = bb.x1 - 20; B.y = bb.y1; place(); };
      window.addEventListener('resize', onResize);
      return () => window.removeEventListener('resize', onResize);
    }

    // ---------------------------------------------------------------------------- transitions
    const now0 = () => performance.now();
    const go = (act, opts = {}) => {
      B.act = act; B.t0 = now0(); B.data = opts.data || {}; B.air = 0;
      B.until = opts.dur ? B.t0 + opts.dur : Infinity;
      if (opts.target) B.target = opts.target;
      if (opts.speed) B.speed = opts.speed;
    };
    const restOrWander = (act, dur) => {
      if (coversInteractive(hitRef.current)) { go('walk', { target: randomPt(), speed: rand(55, 80) }); return; }
      go(act, { dur });
    };
    const startJump = (tx, ty, after = 'idle', h = rand(50, 90)) => {
      const [x, y] = clampPt(tx, ty);
      if (Math.abs(x - B.x) > 6) B.dir = Math.sign(x - B.x);
      go('jump', { data: { from: [B.x, B.y], to: [x, y], h, after, dur: 320 + Math.hypot(x - B.x, y - B.y) * 1.6 } });
    };
    const cursorFresh = (ms) => now0() - B.cursor.t < ms;
    const next = () => {
      const from = B.act;
      let act;
      if (from === 'sleep') act = 'stretch';
      else if (from === 'sit') act = pick([['groom', 2], ['sleep', 1.2], ['idle', 1.5], ['walk', 2.5], ['play', 0.6]]);
      else if (from === 'walk' || from === 'run' || from === 'follow' || from === 'jump')
        act = pick([['idle', 2], ['sit', 3], ['play', 1], ['sleep', 0.5], ['jump', 0.6], ['walk', 1]]);
      else act = pick([['walk', 4], ['run', 1.3], ['jump', 1], ['sit', 2], ['play', 1], ['stretch', 0.6],
        ['follow', cursorFresh(4000) ? 1.5 : 0]]);
      switch (act) {
        case 'walk': go('walk', { target: randomPt(), speed: rand(50, 80), dur: rand(4000, 9000) }); break;
        case 'run': go('run', { target: randomPt(), speed: rand(200, 260), dur: 4500 }); break;
        case 'follow': go('follow', { dur: rand(4000, 7000) }); break;
        case 'jump': { const a = rand(0, Math.PI * 2); const d = rand(80, 170); startJump(B.x + Math.cos(a) * d, B.y + Math.sin(a) * d * 0.5); break; }
        case 'sit': restOrWander('sit', rand(3000, 6500)); break;
        case 'groom': go('groom', { dur: rand(3000, 5000) }); break;
        case 'sleep': restOrWander('sleep', rand(7000, 13000)); break;
        case 'stretch': go('stretch', { dur: 2300 }); break;
        case 'play': restOrWander('play', 4200); break;
        default: restOrWander('idle', rand(1800, 4200));
      }
    };

    // ---------------------------------------------------------------------------- souris
    const onMove = (e) => {
      const c = B.cursor;
      const dt = Math.max(1, e.timeStamp - (c.ts || 0));
      c.speed = c.ts ? Math.hypot(e.clientX - c.x, e.clientY - c.y) / dt * 1000 : 0;
      c.x = e.clientX; c.y = e.clientY; c.t = now0(); c.ts = e.timeStamp;
    };
    const onLeaveWindow = () => { B.cursor.t = -1e9; };
    window.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('pointerleave', onLeaveWindow);

    // ---------------------------------------------------------------------------- poses cibles par état
    const targetPose = (now, t) => {
      const lt = (now - B.t0) / 1000;
      switch (B.act) {
        case 'sit': return POSES.sit();
        case 'sleep': {
          const P = POSES.sleep();
          P.sy += 0.035 * Math.sin(t * 1.4);
          return P;
        }
        case 'groom': {
          const P = POSES.sit();
          const lick = Math.sin(t * 11);
          P.hrot = 24 + 5 * lick; P.hy = 3; P.hx = 1; P.eye = 0.2; P.tongue = 1;
          P.feet[0] = [21, -40 + 3 * lick];
          return P;
        }
        case 'stretch':
          if (lt < 1.4) return POSES.bow();
          if (lt < 2.0) return POSES.hindStretch();
          return POSES.stand();
        case 'play': {
          if (lt < 1.6) {                                    // tapi, l'arrière-train se dandine
            const P = POSES.crouch();
            P.pitch = 3 * Math.sin(t * 16); P.bx = 1.5 * Math.sin(t * 16);
            P.pupil = 1.35; P.tAmp = 16; P.tSpeed = 9; P.tBase = -150; P.earN = 8; P.earF = 8;
            return P;
          }
          const P = pose({ by: -30, pupil: 1.3, tAmp: 14, tSpeed: 7, earN: 6 });   // coups de patte
          const bat = Math.sin(t * 9);
          P.feet[0] = [30, -10 - 8 * Math.max(0, bat)];
          P.feet[1] = [34, -10 - 8 * Math.max(0, -bat)];
          P.pitch = -8;
          return P;
        }
        case 'curious': {
          const P = lt < 1.8 ? pose({ earN: -5, earF: -5 }) : POSES.sit();
          P.pupil = 1.25; P.hrot = 10; P.tBase = lt < 1.8 ? -95 : 150; P.tCurl = lt < 1.8 ? 11 : -16; P.tAmp = 4;
          return P;
        }
        case 'react': {
          const ph = lt / 0.62;
          const P = ph < 0.2 ? POSES.crouch() : ph < 0.8 ? POSES.air() : POSES.land();
          P.happy = 1; P.earN = -8; P.tBase = -100; P.tAmp = 12; P.tSpeed = 8;
          if (ph >= 0.2 && ph < 0.8) { P.feet = [[24, -8], [28, -8], [-20, -6], [-16, -6]]; P.pitch = -6; }
          return P;
        }
        case 'chat': {
          const P = B.data.walking ? pose() : POSES.sit();
          P.tBase = B.data.walking ? -115 : -95; P.tCurl = 10; P.tAmp = 5;
          return P;
        }
        case 'jump': {
          const { dur } = B.data;
          const u = (now - B.t0) / 1000;
          if (u < 0.18) return POSES.crouch();
          if (u < 0.18 + dur / 1000) {
            const P = POSES.air();
            const k = (u - 0.18) / (dur / 1000);
            P.pitch = -14 + 26 * k;
            return P;
          }
          return POSES.land();
        }
        case 'run': return pose({ by: -31, tBase: -170, tCurl: 2, tAmp: 8, tSpeed: 6, earN: -14, earF: -14, hy: 2 });
        case 'walk': case 'follow': return pose({ tBase: -112, tCurl: 8, tAmp: 9, tSpeed: 4 });
        default: {
          const P = POSES.stand();
          P.sy += 0.018 * Math.sin(t * 2.2);
          return P;
        }
      }
    };

    // ---------------------------------------------------------------------------- comportement
    const near = () => Math.hypot(B.cursor.x - B.x, B.cursor.y - (B.y - 30)) < 140;
    const behave = (now, dt) => {
      const lt = (now - B.t0) / 1000;
      const c = B.cursor;
      const moving = ['walk', 'run', 'follow'].includes(B.act);

      // la souris s'approche : le chat s'arrête et la regarde (ou se réveille)
      if (!['react', 'chat', 'jump', 'curious'].includes(B.act) && cursorFresh(700) && near()) {
        if (B.act === 'sleep') { B.twitchAt = now; go('sit', { dur: 1200 }); B.data.wake = true; }
        else if (B.act !== 'sit' || !B.data.wake) go('curious');
      }

      switch (B.act) {
        case 'curious':
          if ((cursorFresh(1500) && near()) || B.hover) {
            B.until = Infinity;
            if (c.speed > 1400 && lt > 0.8 && !B.hover) {           // mouvement vif : le chat bondit dessus
              startJump(c.x, c.y + 20, 'play', 45);
            }
          } else if (B.until === Infinity) B.until = now + 1500;
          if (now > B.until) next();
          break;
        case 'sit':
          if (B.data.wake && now > B.until) { go('stretch', { dur: 2300 }); break; }
          if (now > B.until) next();
          break;
        case 'jump': {
          const { from, to, h, dur, after } = B.data;
          const u = (now - B.t0) / 1000;
          const air = clamp((u - 0.18) / (dur / 1000), 0, 1);
          B.x = from[0] + (to[0] - from[0]) * air;
          B.y = from[1] + (to[1] - from[1]) * air;
          B.air = h * 4 * air * (1 - air);
          if (u > 0.18 + dur / 1000 + 0.2) {
            B.air = 0;
            if (after === 'play') go('play', { dur: 4200 });
            else next();
          }
          break;
        }
        case 'react':
          B.air = 26 * Math.max(0, Math.sin(Math.PI * clamp(((now - B.t0) / 620 - 0.2) / 0.6, 0, 1)));
          break;
        case 'chat': {
          // ne pas rester caché sous la fenêtre de l'assistant
          const panel = document.querySelector('.chat-panel')?.getBoundingClientRect();
          if (panel && B.x > panel.left - 50 && B.y > panel.top - 10) {
            B.data.walking = true; B.target = [Math.max(EDGE, panel.left - 70), clamp(B.y, bounds().y0, bounds().y1)]; B.speed = 120;
          } else B.data.walking = false;
          break;
        }
        default:
          if (now > B.until) next();
      }

      // ------------------------------------------------------------------ déplacement avec accélération / freinage
      const travelling = moving || (B.act === 'chat' && B.data.walking);
      if (B.act === 'follow') {
        if (!cursorFresh(5000)) { next(); return; }
        const [tx, ty] = clampPt(c.x, c.y + 40);
        B.target = [tx, ty];
        const dist = Math.hypot(tx - B.x, ty - B.y);
        B.speed = dist > 260 ? 220 : 75;
        B.data.run = dist > 260;
        if (dist < 70) { go('curious'); return; }
      }
      if (travelling && !B.hover) {
        const [tx, ty] = B.target;
        const dx = tx - B.x;
        const dy = ty - B.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 4 && B.act !== 'chat') { B.vx *= 0.5; B.vy *= 0.5; next(); }
        else if (dist >= 4) {
          const want = B.speed * Math.min(1, dist / 100);
          const k = Math.min(1, dt * (B.speed > 150 ? 2.6 : 2.2));
          B.vx += ((dx / dist) * want - B.vx) * k;
          B.vy += ((dy / dist) * want - B.vy) * k;
          if (B.act === 'walk' && Math.random() < dt * 0.1) B.target = randomPt();       // change d'avis
        }
      } else if (B.act !== 'jump') {
        const k = Math.min(1, dt * 6);
        B.vx -= B.vx * k; B.vy -= B.vy * k;
      }
      if (B.act !== 'jump') {
        B.x += B.vx * dt; B.y += B.vy * dt;
        [B.x, B.y] = clampPt(B.x, B.y);
      }
      if (Math.abs(B.vx) > 12) B.dir = Math.sign(B.vx);
      if (['curious', 'chat', 'idle', 'sit', 'react'].includes(B.act) && cursorFresh(4000) && !(B.act === 'chat' && B.data.walking)) {
        const dx = c.x - B.x;
        if (Math.abs(dx) > 50) B.dir = Math.sign(dx);                    // se tourne vers la souris
      }
    };

    // ---------------------------------------------------------------------------- boucle d'animation
    let raf = 0;
    let last = performance.now();
    const tick = (now) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const t = now / 1000;
      s = catScale();
      behave(now, dt);

      // pose : transition douce vers la pose cible
      const T = targetPose(now, t);
      const P = B.P;
      const fast = ['jump', 'react'].includes(B.act) ? 16 : B.act === 'groom' || B.act === 'play' ? 14 : 7;
      lerpPose(P, T, 1 - Math.exp(-fast * dt));

      // marche / course : cycle des pattes calé sur la vitesse réelle (pieds posés, sans glisser)
      const v = Math.hypot(B.vx, B.vy) / s;
      const running = B.act === 'run' || (B.act === 'follow' && B.data.run) || v > 150;
      const gait = running ? GAITS.run : GAITS.walk;
      const locoTarget = B.act === 'jump' || B.act === 'react' ? 0 : clamp(v / 18, 0, 1);
      B.wLoc += (locoTarget - B.wLoc) * (1 - Math.exp(-10 * dt));
      const F = { ...P, feet: P.feet.map((f) => [...f]) };
      if (B.wLoc > 0.01) {
        B.phase = (B.phase + dt * (v * gait.stance > 0 ? (v * gait.stance) / gait.stride : 0)) % 1;
        const g = gaitFeet(gait, B.phase);
        for (let i = 0; i < 4; i++) {
          F.feet[i][0] += (g[i][0] - F.feet[i][0]) * B.wLoc;
          F.feet[i][1] += (g[i][1] - F.feet[i][1]) * B.wLoc;
        }
        const w = B.wLoc;
        const ph = B.phase * Math.PI * 2;
        if (running) { F.by -= w * 3 * Math.abs(Math.sin(ph)); F.pitch += w * 7 * Math.sin(ph); F.sx += w * 0.05 * Math.cos(ph); }
        else { F.by -= w * 1.4 * Math.abs(Math.sin(ph * 2)); F.hy += w * 1.2 * Math.sin(ph * 2); F.hrot += w * 2 * Math.sin(ph * 2); }
      }

      // regard : vers la souris si elle est proche, sinon regard qui se promène
      const headScreen = [B.x + B.facing * s * B.head[0], B.y - B.air + s * B.head[1]];
      const c = B.cursor;
      const dxs = c.x - headScreen[0];
      const dys = c.y - headScreen[1];
      const dc = Math.hypot(dxs, dys);
      const awake = B.act !== 'sleep' && P.eye > 0.3;
      let lookRot = 0;
      if (awake && cursorFresh(4000) && dc < 520) {
        const local = dxs * B.facing;
        B.gazeT = [clamp(local / 160, -1, 1), clamp(dys / 160, -1, 1)];
        if (local > -20) lookRot = clamp(Math.atan2(dys, Math.max(20, local)) / D, -28, 22);
      } else if (now > B.nextGaze) {
        B.gazeT = [rand(-1, 1), rand(-0.6, 0.6)];
        B.lookRot = B.act === 'idle' || B.act === 'sit' ? rand(-18, 14) : 0;
        B.nextGaze = now + rand(1200, 3200);
      }
      if (!(awake && cursorFresh(4000) && dc < 520)) lookRot = B.lookRot;
      B.gaze[0] += (B.gazeT[0] - B.gaze[0]) * Math.min(1, dt * 10);
      B.gaze[1] += (B.gazeT[1] - B.gaze[1]) * Math.min(1, dt * 10);
      B.curLook = (B.curLook || 0) + (lookRot - (B.curLook || 0)) * Math.min(1, dt * 6);
      if (!['groom', 'sleep', 'run'].includes(B.act)) F.hrot += B.curLook;
      if (B.act === 'curious' && cursorFresh(1500) && near()) F.earN -= 6;

      // clignements et petits mouvements d'oreilles
      let blink = 1;
      if (now > B.blinkAt) {
        const u = (now - B.blinkAt) / 170;
        if (u >= 1) B.blinkAt = now + (Math.random() < 0.2 ? 220 : rand(2200, 5500));
        else blink = 1 - Math.sin(Math.PI * u);
      }
      if (now > B.nextTwitch) { B.twitchAt = now; B.nextTwitch = now + rand(2500, 7000); }
      const tw = (now - B.twitchAt) / 260;
      const earAdd = tw < 1 ? -16 * Math.sin(Math.PI * tw) : 0;

      // demi-tour : le corps « pivote » (écrasement horizontal) au lieu de se retourner d'un coup
      B.facing += (B.dir - B.facing) * Math.min(1, dt * 11);
      const facing = Math.abs(B.facing) < 0.12 ? 0.12 * Math.sign(B.dir || 1) : B.facing;

      const out = render(R, F, { t, facing, gx: B.gaze[0], gy: B.gaze[1], earAdd, blink });
      B.head = out.head;
      place();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    const onResize = () => { [B.x, B.y] = clampPt(B.x, B.y); if (B.target) B.target = clampPt(...B.target); place(); };
    window.addEventListener('resize', onResize);
    B.go = go;
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('pointerleave', onLeaveWindow);
    };
  }, [still]);   // eslint-disable-line react-hooks/exhaustive-deps

  // assistant ouvert : le chat s'assoit à côté et regarde ; fermé : il repart explorer
  useEffect(() => {
    openRef.current = open;
    const B = brain.current;
    if (!B?.go || still) return;
    if (open) { if (B.act !== 'react') B.go('chat'); }
    else if (B.act === 'chat' || B.act === 'react') B.go('idle', { dur: 1200 });
  }, [open, still]);

  const onClick = () => {
    const B = brain.current;
    if (openRef.current || still || !B?.go) { onActivate(); return; }
    setHearts((n) => n + 1);
    B.go('react');
    setTimeout(() => { if (B.act === 'react') B.go('chat'); onActivate(); }, 560);
  };
  const setHov = (v) => { setHover(v); if (brain.current) brain.current.hover = v; };

  const s = still ? 0.9 : catScale();
  return (
    <div className="vcat-layer no-print">
      <div className="vcat-pos" ref={posRef}>
        <button type="button" className="vcat-btn" onClick={onClick} onFocus={() => setHov(true)} onBlur={() => setHov(false)}
          aria-label={open ? `Fermer : ${label}` : `Ouvrir : ${label}`} aria-expanded={open}>
          <span className={`vcat-hint ${hover && !open ? 'show' : ''}`} style={{ bottom: `${95 * s}px` }}>Une question ? Cliquez-moi !</span>
          {hearts > 0 && <span key={hearts} className="vcat-heart" style={{ bottom: `${85 * s}px` }}>♥</span>}
          <svg className="vcat-svg" viewBox="-80 -120 160 140" width={160 * s} height={140 * s}
            style={{ left: `${-80 * s}px`, top: `${-120 * s}px` }} aria-hidden="true">
            <ellipse cx="0" cy="1" rx="34" ry="4.5" className="vcat-shadow" />
            <g ref={(n) => { R.root = n; }}>
              {/* côté éloigné (derrière le corps) : queue, puis pattes éloignées */}
              <path ref={(n) => { R.tail = n; }} fill="none" stroke={GREEN} strokeWidth="7" strokeLinecap="round" strokeLinejoin="round" />
              <path ref={(n) => { R.tailBase = n; }} fill="none" stroke={GREEN} strokeWidth="9.5" strokeLinecap="round" strokeLinejoin="round" />
              {[1, 3].map((i) => (
                <g key={i}>
                  <path ref={(n) => { R.legs[i] = n; }} fill="none" stroke={GREEN_FAR} strokeWidth="9" strokeLinecap="round" strokeLinejoin="round" />
                  <g ref={(n) => { R.paws[i] = n; }}><ellipse rx="6" ry="3.9" fill={GREEN_FAR} /></g>
                </g>
              ))}
              {/* corps : un liseré blanc (couche « contour ») puis la silhouette pleine, sans traits intérieurs */}
              <g ref={(n) => { R.body = n; }}>
                <g fill="#fff" stroke="#fff" strokeWidth="3">
                  <ellipse cx="0" cy="-1.5" rx="27" ry="16.5" /><ellipse cx="15" cy="-0.5" rx="15.5" ry="16" /><ellipse cx="-16" cy="-0.5" rx="17.5" ry="17.5" />
                </g>
                <g fill={GREEN}>
                  <ellipse cx="0" cy="-1.5" rx="27" ry="16.5" /><ellipse cx="15" cy="-0.5" rx="15.5" ry="16" /><ellipse cx="-16" cy="-0.5" rx="17.5" ry="17.5" />
                </g>
                {/* cuisse arrière dessinée par une fine courbe blanche, comme sur la référence */}
                <path ref={(n) => { R.thigh = n; }} d="M-6 -11 Q1.5 0 -5 12" fill="none" stroke="#fff" strokeWidth="1.5" strokeLinecap="round" opacity="0" />
              </g>
              {/* pattes proches, chacune avec son liseré blanc */}
              {[2, 0].map((i) => (
                <g key={i}>
                  <path ref={(n) => { R.legHalos[i] = n; }} fill="none" stroke="#fff" strokeWidth="11.2" strokeLinecap="round" strokeLinejoin="round" />
                  <g ref={(n) => { R.pawHalos[i] = n; }}><ellipse rx="7.2" ry="5" fill="#fff" /></g>
                  <path ref={(n) => { R.legs[i] = n; }} fill="none" stroke={GREEN} strokeWidth="9.4" strokeLinecap="round" strokeLinejoin="round" />
                  <g ref={(n) => { R.paws[i] = n; }}>
                    <ellipse rx="6.3" ry="4.1" fill={GREEN} />
                    <path d="M0.8 -1.6 L1.3 1.9 M3.9 -1.3 L4.3 2" stroke="#fff" strokeWidth="0.8" strokeLinecap="round" />
                  </g>
                </g>
              ))}
              {/* tête : grosse et ronde, grands yeux blancs à pupille verte, petit nez blanc, moustaches fines */}
              <g ref={(n) => { R.head = n; }}>
                <g ref={(n) => { R.earF = n; }}><path d="M-17 -5 Q-18 -20 -15.5 -28 Q-14 -31 -11.5 -28.5 Q-6 -21 -1 -15 Z" fill={GREEN} /></g>
                <g ref={(n) => { R.earN = n; }}><path d="M2 -15 Q8 -22 13.5 -29 Q16 -31.5 17.2 -28 Q19 -19 18 -6 Z" fill={GREEN} /></g>
                <ellipse cx="0.5" cy="-2" rx="19" ry="16.5" fill={GREEN} />
                <ellipse cx="0.5" cy="4" rx="20.5" ry="12.5" fill={GREEN} />
                <g stroke={GREEN} strokeWidth="0.9" strokeLinecap="round" fill="none">
                  <path d="M17 2.5 Q25 0 33 -1.5" /><path d="M18 5.5 Q26 5 34 6" /><path d="M17.5 8 Q24 9.5 30 12" />
                  <path d="M-16 2.5 Q-24 0 -31 -1.5" /><path d="M-17 5.5 Q-25 5.5 -31 6.5" />
                </g>
                <g ref={(n) => { R.eyeWrap = n; }}>
                  {[0, 1].map((i) => (
                    <g key={i} ref={(n) => { R.eyes[i] = n; }}>
                      <circle r="6.6" fill="#fff" />
                      <circle ref={(n) => { R.pupils[i] = n; }} r="3.3" fill={GREEN} />
                    </g>
                  ))}
                </g>
                <g ref={(n) => { R.happy = n; }} opacity="0" stroke="#fff" strokeWidth="2.3" fill="none" strokeLinecap="round">
                  <path d="M-11.5 -0.5 Q-7 -6 -2.5 -0.5" /><path d="M3.5 -0.5 Q8 -6 12.5 -0.5" />
                </g>
                <ellipse cx="1" cy="5.6" rx="2" ry="1.35" fill="#fff" />
                <ellipse ref={(n) => { R.tongue = n; }} cx="1.2" cy="10" rx="2" ry="2.6" fill="#f28fa8" opacity="0" />
              </g>
              <ellipse ref={hitRef} className="vcat-hit" cx="4" cy="-38" rx="46" ry="32" fill="transparent"
                onPointerEnter={() => setHov(true)} onPointerLeave={() => setHov(false)} />
            </g>
            {[0, 1, 2].map((i) => (
              <text key={i} ref={(n) => { R.zz[i] = n; }} className="vcat-z" opacity="0" fontSize={9 + i * 2}>z</text>
            ))}
          </svg>
        </button>
      </div>
    </div>
  );
}
