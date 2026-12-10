import React, { useState } from 'react';
import { SEGMENT_COLORS } from '../lib/mlEngine';

export interface ScatterPoint {
  x: number;
  y: number;
  group: string;
  label?: string;
}

export const ScatterPlot2D: React.FC<{
  points: ScatterPoint[];
  xLabel: string;
  yLabel: string;
  height?: number;
}> = ({ points, xLabel, yLabel, height = 340 }) => {
  const [hovered, setHovered] = useState<{ pt: ScatterPoint; sx: number; sy: number } | null>(null);

  if (points.length === 0) {
    return <div className="text-sm text-slate-400 py-12 text-center">No data points available.</div>;
  }

  const width = 680;
  const pad = { top: 20, right: 24, bottom: 44, left: 60 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  const groups = Array.from(new Set(points.map((p) => p.group)));
  const colorMap = new Map<string, string>();
  groups.forEach((g, idx) => colorMap.set(g, SEGMENT_COLORS[idx % SEGMENT_COLORS.length]));

  const toSX = (v: number) => pad.left + ((v - minX) / spanX) * plotW;
  const toSY = (v: number) => pad.top + plotH - ((v - minY) / spanY) * plotH;

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minX + t * spanX);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * spanY);

  const fmtTick = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(0)}k` : v.toFixed(1));

  return (
    <div className="relative">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto overflow-visible">
        {yTicks.map((tv, i) => {
          const sy = toSY(tv);
          return (
            <g key={`y-${i}`}>
              <line x1={pad.left} x2={width - pad.right} y1={sy} y2={sy} stroke="#1B2232" strokeWidth={1} />
              <text x={pad.left - 8} y={sy + 4} textAnchor="end" fill="#64748B" fontSize={10.5} className="font-mono tabular-nums">
                {fmtTick(tv)}
              </text>
            </g>
          );
        })}
        {xTicks.map((tv, i) => {
          const sx = toSX(tv);
          return (
            <g key={`x-${i}`}>
              <line x1={sx} x2={sx} y1={pad.top} y2={pad.top + plotH} stroke="#1B2232" strokeWidth={1} />
              <text x={sx} y={height - 18} textAnchor="middle" fill="#64748B" fontSize={10.5} className="font-mono tabular-nums">
                {fmtTick(tv)}
              </text>
            </g>
          );
        })}

        <text x={pad.left + plotW / 2} y={height - 2} textAnchor="middle" fill="#94A3B8" fontSize={11}>
          {xLabel}
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize={11}
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        >
          {yLabel}
        </text>

        {points.map((pt, idx) => {
          const sx = toSX(pt.x);
          const sy = toSY(pt.y);
          const color = colorMap.get(pt.group) ?? '#6366F1';
          return (
            <circle
              key={idx}
              cx={sx}
              cy={sy}
              r={3.8}
              fill={color}
              fillOpacity={0.78}
              stroke="#090B10"
              strokeWidth={0.6}
              className="cursor-pointer transition-opacity"
              onMouseEnter={() => setHovered({ pt, sx, sy })}
              onMouseLeave={() => setHovered(null)}
            />
          );
        })}
      </svg>

      {hovered && (
        <div
          className="pointer-events-none absolute z-20 rounded-lg border border-[#2B354B] bg-[#151A26] px-3 py-2 text-xs text-slate-200 shadow-lg"
          style={{
            left: `${Math.min(78, Math.max(8, (hovered.sx / width) * 100))}%`,
            top: `${Math.max(4, (hovered.sy / height) * 100 - 16)}%`,
          }}
        >
          {hovered.pt.label && <div className="font-medium text-white mb-0.5">{hovered.pt.label}</div>}
          <div className="text-slate-400">{hovered.pt.group}</div>
          <div className="font-mono tabular-nums mt-1 text-[11px]">
            {xLabel}: {hovered.pt.x.toLocaleString(undefined, { maximumFractionDigits: 1 })} · {yLabel}:{' '}
            {hovered.pt.y.toLocaleString(undefined, { maximumFractionDigits: 1 })}
          </div>
        </div>
      )}

      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-slate-400">
        {groups.map((g) => (
          <div key={g} className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: colorMap.get(g) }} />
            <span>{g}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

export const HistogramChart: React.FC<{
  values: number[];
  bins?: number;
  color?: string;
  label: string;
}> = ({ values, bins = 18, color = '#6366F1', label }) => {
  if (values.length === 0) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const step = span / bins;
  const counts = new Array<number>(bins).fill(0);

  for (const v of values) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor((v - min) / step)));
    counts[idx]++;
  }
  const maxCount = Math.max(...counts, 1);

  return (
    <div>
      <div className="flex items-end gap-1 h-40 pt-4">
        {counts.map((c, idx) => {
          const pct = (c / maxCount) * 100;
          const lo = min + idx * step;
          const hi = lo + step;
          return (
            <div key={idx} className="group relative flex-1 h-full flex items-end">
              <div
                className="w-full rounded-t-sm transition-opacity opacity-85 group-hover:opacity-100"
                style={{ height: `${Math.max(pct, c > 0 ? 4 : 0)}%`, backgroundColor: color }}
                title={`${label} [${lo.toFixed(0)} – ${hi.toFixed(0)}]: ${c} customers`}
              />
            </div>
          );
        })}
      </div>
      <div className="mt-2 flex justify-between text-[11px] font-mono tabular-nums text-slate-500">
        <span>{min.toLocaleString(undefined, { maximumFractionDigits: 0 })}</span>
        <span>{((min + max) / 2).toLocaleString(undefined, { maximumFractionDigits: 0 })}</span>
        <span>{max.toLocaleString(undefined, { maximumFractionDigits: 0 })}</span>
      </div>
    </div>
  );
};

export const HorizontalBarChart: React.FC<{
  items: { label: string; value: number; subLabel?: string; color?: string }[];
}> = ({ items }) => {
  const maxVal = Math.max(...items.map((i) => i.value), 1);
  return (
    <div className="space-y-3">
      {items.map((item, idx) => {
        const pct = (item.value / maxVal) * 100;
        const barColor = item.color ?? SEGMENT_COLORS[idx % SEGMENT_COLORS.length];
        return (
          <div key={item.label}>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="text-slate-200 font-medium truncate pr-2">{item.label}</span>
              <span className="font-mono tabular-nums text-slate-400 shrink-0">
                {item.value.toLocaleString()} {item.subLabel ? `(${item.subLabel})` : ''}
              </span>
            </div>
            <div className="h-2 w-full rounded-full bg-[#171C28] overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-200"
                style={{ width: `${pct}%`, backgroundColor: barColor }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
};

export const DualCurveChart: React.FC<{
  data: { k: number; inertia: number; silhouette: number }[];
  activeK: number;
}> = ({ data, activeK }) => {
  if (data.length === 0) return null;
  const w = 540;
  const h = 210;
  const pad = { top: 18, right: 48, bottom: 32, left: 48 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const minIn = Math.min(...data.map((d) => d.inertia));
  const maxIn = Math.max(...data.map((d) => d.inertia));
  const minSil = Math.min(...data.map((d) => d.silhouette));
  const maxSil = Math.max(...data.map((d) => d.silhouette));

  const xPos = (idx: number) => pad.left + (idx / Math.max(data.length - 1, 1)) * pw;
  const yIn = (val: number) => pad.top + ph - ((val - minIn) / (maxIn - minIn || 1)) * ph;
  const ySil = (val: number) => pad.top + ph - ((val - minSil) / (maxSil - minSil || 1)) * ph;

  const inertiaPath = data.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i)} ${yIn(d.inertia)}`).join(' ');
  const silPath = data.map((d, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i)} ${ySil(d.silhouette)}`).join(' ');

  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
        {data.map((d, i) => {
          const sx = xPos(i);
          return (
            <g key={d.k}>
              <line x1={sx} x2={sx} y1={pad.top} y2={pad.top + ph} stroke={d.k === activeK ? '#334155' : '#181E2B'} strokeDasharray={d.k === activeK ? '3 3' : undefined} />
              <text x={sx} y={h - 10} textAnchor="middle" fill={d.k === activeK ? '#F8FAFC' : '#64748B'} fontSize={10.5} className="font-mono">
                K={d.k}
              </text>
            </g>
          );
        })}
        <path d={inertiaPath} fill="none" stroke="#6366F1" strokeWidth={2.2} />
        <path d={silPath} fill="none" stroke="#10B981" strokeWidth={2.2} />
        {data.map((d, i) => (
          <g key={`pts-${d.k}`}>
            <circle cx={xPos(i)} cy={yIn(d.inertia)} r={d.k === activeK ? 4.5 : 3} fill="#6366F1" />
            <circle cx={xPos(i)} cy={ySil(d.silhouette)} r={d.k === activeK ? 4.5 : 3} fill="#10B981" />
          </g>
        ))}
      </svg>
      <div className="mt-1 flex items-center justify-between text-xs text-slate-400">
        <span className="flex items-center gap-2">
          <span className="inline-block h-2 w-4 rounded-sm bg-[#6366F1]" /> Elbow Inertia (SSE)
        </span>
        <span className="flex items-center gap-2">
          <span className="inline-block h-2 w-4 rounded-sm bg-[#10B981]" /> Silhouette Score
        </span>
      </div>
    </div>
  );
};
