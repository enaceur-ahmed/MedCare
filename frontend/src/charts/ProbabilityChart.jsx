import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { C, axis, tooltipStyle } from './theme.js';

// Barres horizontales des six probabilités ; la classe proposée est en vert foncé.
export default function ProbabilityChart({ probabilities, predicted }) {
  const data = [...probabilities]
    .sort((a, b) => b.probability - a.probability)
    .map((p) => ({ ...p, label: `${p.code} · ${p.name}`, value: +(100 * p.probability).toFixed(2) }));
  return (
    <div className="chart-box" style={{ height: 280 }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 56, left: 8, bottom: 4 }}>
          <XAxis type="number" domain={[0, 100]} tickFormatter={(v) => `${v} %`} {...axis} />
          <YAxis type="category" dataKey="label" width={250} {...axis} tick={{ fill: C.text, fontSize: 12.5 }} />
          <Tooltip {...tooltipStyle} formatter={(v) => [`${v.toLocaleString('fr-FR', { maximumFractionDigits: 2 })} %`, 'Sortie du modèle']} />
          <Bar dataKey="value" radius={[0, 6, 6, 0]} barSize={22} background={{ fill: C.bg, radius: 6 }}>
            {data.map((d) => <Cell key={d.code} fill={d.code === predicted ? C.dark : C.soft} />)}
            <LabelList dataKey="value" position="right" formatter={(v) => `${v.toLocaleString('fr-FR', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} %`} style={{ fill: C.text, fontSize: 12.5, fontWeight: 600 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
