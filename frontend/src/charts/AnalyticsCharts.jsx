import {
  Bar, BarChart, CartesianGrid, Cell, ErrorBar, LabelList, Legend, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { C, CLASS_COLORS, axis, tooltipStyle } from './theme.js';

const frn = (v, d = 1) => Number(v).toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d });

const H = (h, child) => <div className="chart-box" style={{ height: h }}><ResponsiveContainer>{child}</ResponsiveContainer></div>;

export function ClassBarChart({ data }) {
  const max = Math.max(...data.map((d) => d.count));
  return H(290,
    <BarChart data={data} margin={{ top: 24, right: 8, left: 0, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey="code" {...axis} />
      <YAxis {...axis} />
      <Tooltip {...tooltipStyle} formatter={(v, _n, p) => [`${v} enregistrements (${frn(p.payload.percent)} %)`, p.payload.name || p.payload.code]} />
      <Bar dataKey="count" radius={[6, 6, 0, 0]} barSize={46}>
        {data.map((d) => <Cell key={d.code} fill={d.count === max ? C.dark : C.main} />)}
        <LabelList dataKey="percent" position="top" formatter={(v) => `${frn(v)} %`} style={{ fill: C.text, fontSize: 12, fontWeight: 600 }} />
      </Bar>
    </BarChart>);
}

export function SplitClassChart({ data }) {
  return H(290,
    <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey="code" {...axis} />
      <YAxis {...axis} />
      <Tooltip {...tooltipStyle} />
      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
      <Bar dataKey="train" name="Entraînement" fill={C.dark} radius={[4, 4, 0, 0]} />
      <Bar dataKey="validation" name="Validation" fill={C.main} radius={[4, 4, 0, 0]} />
      <Bar dataKey="test" name="Test (réservé)" fill={C.pale} stroke={C.soft} radius={[4, 4, 0, 0]} />
    </BarChart>);
}

export function HistogramChart({ data, xKey = 'bin', height = 250 }) {
  return H(height,
    <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey={xKey} {...axis} interval={0} tick={{ fill: C.text2, fontSize: 11 }} />
      <YAxis {...axis} />
      <Tooltip {...tooltipStyle} formatter={(v) => [v, 'Enregistrements']} />
      <Bar dataKey="count" fill={C.main} radius={[5, 5, 0, 0]} />
    </BarChart>);
}

export function DonutChart({ data }) {
  const colors = { Femme: C.dark, Homme: C.soft, Inconnu: C.neutral };
  return H(250,
    <PieChart>
      <Pie data={data} dataKey="count" nameKey="label" innerRadius={62} outerRadius={95} paddingAngle={2} stroke="#fff">
        {data.map((d) => <Cell key={d.label} fill={colors[d.label] || C.main} />)}
      </Pie>
      <Tooltip {...tooltipStyle} formatter={(v, n, p) => [`${v} (${frn(p.payload.percent)} %)`, n]} />
      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
    </PieChart>);
}

export function CategoryBarChart({ data, height = 250, unknownLabel = 'Inconnu' }) {
  return H(height,
    <BarChart data={data} margin={{ top: 20, right: 8, left: 0, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey="label" {...axis} tick={{ fill: C.text2, fontSize: 11.5 }} />
      <YAxis {...axis} />
      <Tooltip {...tooltipStyle} formatter={(v, _n, p) => [`${v} (${frn(p.payload.percent)} %)`, 'Enregistrements']} />
      <Bar dataKey="count" radius={[5, 5, 0, 0]}>
        {data.map((d) => <Cell key={d.label} fill={d.label === unknownLabel ? C.neutral : C.main} />)}
        <LabelList dataKey="count" position="top" style={{ fill: C.text2, fontSize: 11 }} />
      </Bar>
    </BarChart>);
}

export function RegionStackedChart({ data, classes }) {
  return H(Math.max(320, data.length * 28),
    <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }}>
      <CartesianGrid horizontal={false} stroke={C.grid} />
      <XAxis type="number" {...axis} />
      <YAxis type="category" dataKey="label" width={84} {...axis} tick={{ fill: C.text, fontSize: 12 }} />
      <Tooltip {...tooltipStyle} />
      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
      {classes.map((c, i) => <Bar key={c} dataKey={c} stackId="a" fill={CLASS_COLORS[c]} radius={i === classes.length - 1 ? [0, 4, 4, 0] : 0} />)}
    </BarChart>);
}

export function YesNoChart({ data }) {
  return H(Math.max(320, data.length * 27),
    <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }} stackOffset="expand">
      <CartesianGrid horizontal={false} stroke={C.grid} />
      <XAxis type="number" {...axis} tickFormatter={(v) => `${Math.round(v * 100)} %`} />
      <YAxis type="category" dataKey="label" width={130} {...axis} tick={{ fill: C.text, fontSize: 12 }} />
      <Tooltip {...tooltipStyle} />
      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
      <Bar dataKey="Oui" stackId="a" fill={C.dark} />
      <Bar dataKey="Non" stackId="a" fill={C.soft} />
      <Bar dataKey="Inconnu" stackId="a" fill={C.neutral} />
    </BarChart>);
}

export function MissingChart({ data }) {
  return H(Math.max(260, data.length * 26),
    <BarChart data={data} layout="vertical" margin={{ top: 4, right: 40, left: 8, bottom: 0 }}>
      <CartesianGrid horizontal={false} stroke={C.grid} />
      <XAxis type="number" domain={[0, 100]} tickFormatter={(v) => `${v} %`} {...axis} />
      <YAxis type="category" dataKey="column" width={150} {...axis} tick={{ fill: C.text, fontSize: 11.5 }} />
      <Tooltip {...tooltipStyle} formatter={(v, n) => [`${frn(v)} %`, n]} />
      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
      <Bar dataKey="missing_percent" name="Cellule vide" stackId="a" fill={C.warm} />
      <Bar dataKey="unk_percent" name="Saisi « UNK »" stackId="a" fill={C.neutral} radius={[0, 4, 4, 0]} />
    </BarChart>);
}

export function MetricCompareChart({ data, metric, label }) {
  const rows = data.map((d) => ({ ...d, value: d[metric], err: d.sd ? d.sd[metric] : 0 }));
  return H(270,
    <BarChart data={rows} margin={{ top: 22, right: 8, left: -8, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey="short" {...axis} interval={0} angle={-28} textAnchor="end" height={52} tick={{ fill: C.text2, fontSize: 10.5 }} />
      <YAxis domain={[0, 1]} {...axis} tickFormatter={(v) => frn(v, 1)} />
      <Tooltip {...tooltipStyle} formatter={(v, _n, p) => [`${frn(v, 3)}${p.payload.err ? ` ± ${frn(p.payload.err, 3)}` : ''}`, label]}
        labelFormatter={(_l, p) => p?.[0]?.payload?.model} />
      <Bar dataKey="value" radius={[6, 6, 0, 0]} maxBarSize={40}>
        {rows.map((d) => <Cell key={d.code} fill={d.highlight ? C.dark : C.soft} />)}
        <ErrorBar dataKey="err" width={6} stroke={C.text2} />
        <LabelList dataKey="value" position="top" offset={8} formatter={(v) => frn(v, 2)} style={{ fill: C.text, fontSize: 10.5, fontWeight: 600 }} />
      </Bar>
    </BarChart>);
}

export function PerClassChart({ data }) {
  return H(300,
    <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey="code" {...axis} />
      <YAxis domain={[0, 1]} {...axis} tickFormatter={(v) => frn(v, 1)} />
      <Tooltip {...tooltipStyle} formatter={(v, n) => [frn(v, 3), n]} />
      <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
      <Bar dataKey="precision" name="Précision" fill={C.soft} radius={[4, 4, 0, 0]} />
      <Bar dataKey="recall" name="Rappel" fill={C.main} radius={[4, 4, 0, 0]} />
      <Bar dataKey="f1" name="Score F1" fill={C.dark} radius={[4, 4, 0, 0]} />
    </BarChart>);
}

export function PatientRecordsChart({ data }) {
  return H(230,
    <BarChart data={data} margin={{ top: 18, right: 8, left: 0, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke={C.grid} />
      <XAxis dataKey="images" {...axis} label={{ value: 'enregistrements par patient', position: 'insideBottom', offset: -2, fill: C.text2, fontSize: 11 }} />
      <YAxis {...axis} />
      <Tooltip {...tooltipStyle} formatter={(v) => [v, 'Patients']} labelFormatter={(l) => `${l} enregistrement(s)`} />
      <Bar dataKey="patients" fill={C.main} radius={[5, 5, 0, 0]}>
        <LabelList dataKey="patients" position="top" style={{ fill: C.text2, fontSize: 11 }} />
      </Bar>
    </BarChart>);
}

export function ConfusionMatrix({ labels, matrix }) {
  const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  return (
    <div className="table-wrap">
      <div className="cm" style={{ gridTemplateColumns: `90px repeat(${labels.length}, minmax(52px, 1fr))`, minWidth: 480 }}>
        <div className="cm-axis" style={{ alignSelf: 'end' }}>Réel ↓ / Prédit →</div>
        {labels.map((l) => <div key={`h${l}`} className="cm-head">{l}</div>)}
        {matrix.map((row, i) => [
          <div key={`r${i}`} className="cm-head" style={{ justifyContent: 'start' }}>{labels[i]} <span className="muted" style={{ fontWeight: 400 }}>&nbsp;({rowSums[i]})</span></div>,
          ...row.map((v, j) => {
            const share = rowSums[i] ? v / rowSums[i] : 0;
            const diag = i === j;
            const bg = diag ? `rgba(53,107,72,${0.12 + 0.78 * share})` : v ? `rgba(217,178,106,${0.10 + 0.7 * share})` : '#fafcfa';
            const fg = diag && share > 0.5 ? '#fff' : '#17231b';
            return (
              <div key={`${i}-${j}`} className={`cm-cell ${diag ? 'diag' : ''}`} style={{ background: bg, color: fg }}
                title={`Réel ${labels[i]}, prédit ${labels[j]} : ${v} (${frn(100 * share, 1)} % des ${labels[i]} réels)`}>
                {v}
              </div>
            );
          }),
        ])}
      </div>
      <div className="legend">
        <span><i style={{ background: 'rgba(53,107,72,0.7)' }} />Correct (plus foncé = part plus grande de la classe réelle)</span>
        <span><i style={{ background: 'rgba(217,178,106,0.6)' }} />Erreur de classification</span>
      </div>
    </div>
  );
}
