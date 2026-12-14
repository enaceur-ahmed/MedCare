// Squelette 2D du chat vert : géométrie, cinématique inverse des pattes, chaîne de la queue, poses clés et rendu SVG.
// Repère local : le chat regarde vers +x, le sol est à y = 0 (y négatif = vers le haut). Le rendu ne fait que
// modifier des attributs SVG existants (pas de re-rendu React à chaque image).

export const GREEN = '#03be62';
export const GREEN_FAR = '#03b55d';   // côté éloigné : à peine plus sombre, comme une ombre douce
export const L1 = 14;                    // segment haut de la patte
export const L2 = 15;                    // segment bas
const D = Math.PI / 180;

export const SH = [16, 8];              // épaule (repère du corps)
export const HP = [-17, 8];             // hanche
export const FAR = [4, -1];             // décalage des pattes du côté éloigné (profondeur)
export const NECK = [22, -8];
export const TAIL = [-27, -4];
export const TAIL_SEGS = 8;
export const TAIL_LEN = 6.5;

// ordre des pattes : avant proche, avant éloignée, arrière proche, arrière éloignée
export const ANCHORS = [SH, [SH[0] + FAR[0], SH[1] + FAR[1]], HP, [HP[0] + FAR[0], HP[1] + FAR[1]]];
const STAND_FEET = [[18, 0], [22, 0], [-17, 0], [-13, 0]];

export const BASE = {
  bx: 0, by: -34, pitch: 0, sx: 1, sy: 1,
  hx: 0, hy: 0, hrot: 0,
  earF: 0, earN: 0, eye: 1, pupil: 1, happy: 0, tongue: 0, zz: 0,
  tBase: -125, tCurl: 9, tAmp: 6, tSpeed: 1.6,
  fBend: 1, hBend: -1,              // sens de pliage des pattes avant / arrière (interpolé : passe par la patte tendue)
  feet: STAND_FEET,
};

export const pose = (over = {}) => ({ ...BASE, ...over, feet: (over.feet || BASE.feet).map((f) => [...f]) });

// ------------------------------------------------------------------------------------------------ poses clés
export const POSES = {
  stand: () => pose(),
  crouch: () => pose({ by: -25, sx: 1.07, sy: 0.9, hy: 6, earN: -4, earF: -4 }),
  sit: () => pose({
    bx: -6, by: -23, pitch: -36, hx: -2, hy: -2,
    feet: [[12, 0], [16, 0], [-4, 0], [0, 0]], tBase: 150, tCurl: -16, tAmp: 3, tSpeed: 1.1,
  }),
  sleep: () => pose({
    by: -15, sx: 1.06, sy: 0.9, hx: -2, hy: 12, hrot: 14, eye: 0, earN: 10, earF: 10, zz: 1,
    feet: [[31, -2], [34, -2], [-4, -2], [0, -2]], tBase: 165, tCurl: -15, tAmp: 2, tSpeed: 0.8, fBend: -1,
  }),
  bow: () => pose({
    bx: 4, by: -24, pitch: 20, sx: 1.1, hy: 8, hrot: -8, eye: 0.15, earN: -10, earF: -10,
    feet: [[42, 0], [46, 0], [-18, 0], [-14, 0]], tBase: -95, tCurl: 6, tAmp: 3, tSpeed: 1,
  }),
  hindStretch: () => pose({
    bx: 3, pitch: -6, eye: 0.4, feet: [[20, 0], [24, 0], [-36, -4], [-13, 0]], tBase: -160, tCurl: 3, tAmp: 2,
  }),
  air: () => pose({
    sx: 0.95, sy: 1.08, hy: -2, earN: -10, earF: -10, feet: [[34, -10], [38, -8], [-32, -6], [-28, -4]],
    tBase: -175, tCurl: 2, tAmp: 4, tSpeed: 3,
  }),
  land: () => pose({ by: -26, sx: 1.1, sy: 0.86, hy: 5, feet: [[22, 0], [26, 0], [-20, 0], [-16, 0]] }),
};

// ------------------------------------------------------------------------------------------------ géométrie
function bodyToLocal(P, lx, ly) {
  const c = Math.cos(P.pitch * D);
  const s = Math.sin(P.pitch * D);
  const x = lx * P.sx;
  const y = ly * P.sy;
  return [P.bx + x * c - y * s, P.by + x * s + y * c];
}

// IK à deux segments ; si le pied est hors d'atteinte, la patte s'étire vers lui et le pied est ramené.
function ik(h, f, bend) {
  let dx = f[0] - h[0];
  let dy = f[1] - h[1];
  let d = Math.hypot(dx, dy) || 0.001;
  const max = L1 + L2 - 0.01;
  let foot = f;
  if (d > max) { foot = [h[0] + (dx / d) * max, h[1] + (dy / d) * max]; dx = foot[0] - h[0]; dy = foot[1] - h[1]; d = max; }
  const a = Math.acos(Math.min(1, Math.max(-1, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d))));
  const base = Math.atan2(dy, dx);
  const k = base + bend * a;
  return { knee: [h[0] + Math.cos(k) * L1, h[1] + Math.sin(k) * L1], foot };
}

// Pieds pendant la marche / la course : appui (pied posé, glisse vers l'arrière) puis envol (pied levé vers l'avant).
export const GAITS = {
  walk: { stride: 22, lift: 7, stance: 0.62, offsets: [0.25, 0.75, 0, 0.5] },
  run: { stride: 40, lift: 11, stance: 0.38, offsets: [0.5, 0.6, 0, 0.1] },
};
export function gaitFeet(gait, phase) {
  return STAND_FEET.map(([bx], i) => {
    const p = (phase + gait.offsets[i]) % 1;
    if (p < gait.stance) {
      const u = p / gait.stance;
      return [bx + gait.stride * (0.5 - u), 0];
    }
    const u = (p - gait.stance) / (1 - gait.stance);
    const e = u * u * (3 - 2 * u);
    return [bx + gait.stride * (-0.5 + e), -gait.lift * Math.sin(Math.PI * u)];
  });
}

export function lerpPose(P, T, a) {
  for (const k of Object.keys(T)) {
    if (k === 'feet') continue;
    P[k] += (T[k] - P[k]) * a;
  }
  for (let i = 0; i < 4; i++) {
    P.feet[i][0] += (T.feet[i][0] - P.feet[i][0]) * a;
    P.feet[i][1] += (T.feet[i][1] - P.feet[i][1]) * a;
  }
}

const f1 = (v) => v.toFixed(1);
const pt = (p) => `${f1(p[0])} ${f1(p[1])}`;

// ------------------------------------------------------------------------------------------------ rendu
// R = références des nœuds SVG ; P = pose finale ; extra = { t, facing, gx, gy, earAdd, blink, tailWave }
export function render(R, P, extra) {
  const { t, facing } = extra;
  R.root.setAttribute('transform', `scale(${f1(facing * 100) / 100} 1)`);
  // courbe blanche de la cuisse : visible quand le chat est assis (comme sur la référence)
  R.thigh.setAttribute('opacity', Math.max(0, Math.min(1, -P.pitch / 28)).toFixed(2));
  R.body.setAttribute('transform', `translate(${f1(P.bx)} ${f1(P.by)}) rotate(${f1(P.pitch)}) scale(${P.sx.toFixed(3)} ${P.sy.toFixed(3)})`);

  for (let i = 0; i < 4; i++) {
    const hip = bodyToLocal(P, ANCHORS[i][0], ANCHORS[i][1]);
    const { knee, foot } = ik(hip, P.feet[i], i < 2 ? P.fBend : P.hBend);
    const d = `M${pt(hip)} L${pt(knee)} L${pt(foot)}`;
    const pawT = `translate(${f1(foot[0] + 1.5)} ${f1(foot[1] - 2)})`;
    R.legs[i].setAttribute('d', d);
    R.paws[i].setAttribute('transform', pawT);
    // liseré blanc des pattes proches (sépare la patte du corps, comme sur l'illustration de référence)
    if (R.legHalos[i]) { R.legHalos[i].setAttribute('d', d); R.pawHalos[i].setAttribute('transform', pawT); }
  }

  // queue : chaîne de segments, ondulation qui se propage de la base vers le bout
  const base = bodyToLocal(P, TAIL[0], TAIL[1]);
  let a = (P.tBase + P.pitch) * D;
  const pts = [base];
  for (let i = 1; i <= TAIL_SEGS; i++) {
    // le bout de la queue s'enroule (forme de point d'interrogation de la référence)
    const tip = i >= TAIL_SEGS - 2 ? 13 * Math.sign(P.tCurl || 1) : 0;
    a += (P.tCurl + tip + P.tAmp * Math.sin(t * P.tSpeed - i * 0.55) * (0.4 + i / TAIL_SEGS)) * D;
    const prev = pts[i - 1];
    // la queue se pose sur le sol au lieu de le traverser
    pts.push([prev[0] + Math.cos(a) * TAIL_LEN, Math.min(-3, prev[1] + Math.sin(a) * TAIL_LEN)]);
  }
  let d = `M${pt(pts[0])}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const m = [(pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2];
    d += ` Q${pt(pts[i])} ${pt(m)}`;
  }
  d += ` L${pt(pts[pts.length - 1])}`;
  R.tail.setAttribute('d', d);
  R.tailBase.setAttribute('d', `M${pt(pts[0])} Q${pt(pts[1])} ${pt(pts[2])} L${pt(pts[3])}`);   // base plus épaisse

  // tête
  const neck = bodyToLocal(P, NECK[0], NECK[1]);
  const hc = [neck[0] + 10 + P.hx, neck[1] - 16 + P.hy];
  R.head.setAttribute('transform', `translate(${pt(hc)}) rotate(${f1(P.hrot)}) scale(1.26)`);
  R.earF.setAttribute('transform', `rotate(${f1(P.earF + extra.earAdd * 0.6)} -10 -11)`);
  R.earN.setAttribute('transform', `rotate(${f1(P.earN + extra.earAdd)} 10 -11)`);
  const open = Math.max(0.06, Math.min(1, P.eye * extra.blink));
  R.eyes.forEach((e, i) => e.setAttribute('transform', `translate(${i ? 8 : -7} -1.5) scale(1 ${open.toFixed(2)})`));
  R.pupils.forEach((p) => {
    p.setAttribute('cx', f1(extra.gx * 1.6));
    p.setAttribute('cy', f1(extra.gy * 1.4));
    p.setAttribute('r', (3.3 * P.pupil).toFixed(2));
  });
  const happy = Math.max(0, Math.min(1, P.happy));
  R.eyeWrap.setAttribute('opacity', (1 - happy).toFixed(2));
  R.happy.setAttribute('opacity', happy.toFixed(2));
  R.tongue.setAttribute('opacity', Math.max(0, Math.min(1, P.tongue)).toFixed(2));

  // « z z z » du sommeil (hors du groupe retourné, pour ne pas écrire les lettres à l'envers)
  R.zz.forEach((z, i) => {
    const ph = (t * 0.45 + i / 3) % 1;
    const op = Math.max(0, P.zz) * Math.sin(Math.PI * ph);
    z.setAttribute('opacity', op.toFixed(2));
    z.setAttribute('x', f1(facing * (hc[0] + 6 + ph * 14 + i * 2)));
    z.setAttribute('y', f1(hc[1] - 14 - ph * 26));
  });
  return { head: hc };
}
