export type CustomerRow = Record<string, string | number | null>;

export interface ColumnMapping {
  customerId: string | null;
  gender: string | null;
  age: string | null;
  annualIncome: string | null;
  spendingScore: string | null;
  purchaseFrequency: string | null;
  totalPurchases: string | null;
  recency: string | null;
  monetaryValue: string | null;
  preferredCategory: string | null;
}

export interface ValidationSummary {
  rowCount: number;
  colCount: number;
  missingCells: number;
  duplicateCount: number;
  numericCols: string[];
  categoricalCols: string[];
  idCols: string[];
}

export interface SegmentProfile {
  clusterId: number;
  segment: string;
  customers: number;
  sharePct: number;
  avgAge: number | null;
  avgIncome: number | null;
  avgSpendingScore: number | null;
  avgFrequency: number | null;
  avgRecency: number | null;
  avgMonetary: number | null;
  totalRevenue: number | null;
}

export interface MarketingPlaybook {
  segment: string;
  customers: number;
  sharePct: number;
  objective: string;
  channels: string;
  measuredBehavior: string[];
  recommendedTactics: string[];
}

export interface ClusteringOutput {
  k: number;
  scaler: 'StandardScaler' | 'MinMaxScaler';
  selectedFeatures: string[];
  labels: number[];
  centroidsScaled: number[][];
  featureMeans: number[];
  featureStds: number[];
  featureMins: number[];
  featureMaxs: number[];
  silhouetteScore: number;
  elbowSeries: { k: number; inertia: number; silhouette: number }[];
  pcaCoords: { pc1: number; pc2: number; segment: string; label: string }[];
  pcaVariance: [number, number];
  clusterToSegment: Record<number, string>;
  profiles: SegmentProfile[];
}

export const SEGMENT_COLORS = [
  '#6366F1',
  '#22D3EE',
  '#10B981',
  '#F59E0B',
  '#F43F5E',
  '#A855F7',
  '#38BDF8',
  '#FB923C',
];

export function parseCSV(text: string): { headers: string[]; rows: CustomerRow[] } {
  const lines = text
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((l) => l.trim().length > 0);

  if (lines.length < 2) {
    throw new Error('CSV must include a header row and at least one data row.');
  }

  const splitLine = (line: string): string[] => {
    const result: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === ',' && !inQuotes) {
        result.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    result.push(current.trim());
    return result;
  };

  const headers = splitLine(lines[0]);
  const rows: CustomerRow[] = [];

  for (let i = 1; i < lines.length; i++) {
    const vals = splitLine(lines[i]);
    const row: CustomerRow = {};
    headers.forEach((h, idx) => {
      const raw = vals[idx] ?? '';
      if (raw === '' || raw.toLowerCase() === 'null' || raw.toLowerCase() === 'nan') {
        row[h] = null;
      } else {
        const num = Number(raw);
        row[h] = !Number.isNaN(num) && raw !== '' ? num : raw;
      }
    });
    rows.push(row);
  }

  return { headers, rows };
}

export function analyzeDataset(headers: string[], rows: CustomerRow[]): ValidationSummary {
  const numericCols: string[] = [];
  const categoricalCols: string[] = [];
  const idCols: string[] = [];
  let missingCells = 0;

  const seen = new Set<string>();
  let duplicateCount = 0;
  for (const r of rows) {
    const sig = headers.map((h) => String(r[h] ?? '')).join('|');
    if (seen.has(sig)) duplicateCount++;
    else seen.add(sig);
  }

  for (const col of headers) {
    let nonNull = 0;
    let numericCount = 0;
    const unique = new Set<string>();
    for (const r of rows) {
      const v = r[col];
      if (v === null || v === undefined || v === '') {
        missingCells++;
      } else {
        nonNull++;
        unique.add(String(v));
        if (typeof v === 'number' && Number.isFinite(v)) {
          numericCount++;
        }
      }
    }
    const lower = col.toLowerCase();
    const isId = /(^id$|_id$|customerid|cust_id|userid)/.test(lower);
    const ratio = nonNull > 0 ? unique.size / nonNull : 0;

    if (nonNull > 0 && numericCount / nonNull > 0.85) {
      if (isId && ratio > 0.85) idCols.push(col);
      else numericCols.push(col);
    } else {
      if (isId || (ratio > 0.9 && rows.length > 30)) idCols.push(col);
      else categoricalCols.push(col);
    }
  }

  return {
    rowCount: rows.length,
    colCount: headers.length,
    missingCells,
    duplicateCount,
    numericCols,
    categoricalCols,
    idCols,
  };
}

export function autoMapColumns(headers: string[], numericCols: string[]): ColumnMapping {
  const used = new Set<string>();
  const findCol = (patterns: RegExp[], requireNumeric: boolean): string | null => {
    for (const col of headers) {
      if (used.has(col)) continue;
      if (requireNumeric && !numericCols.includes(col)) continue;
      const norm = col.toLowerCase().trim();
      if (patterns.some((p) => p.test(norm))) {
        used.add(col);
        return col;
      }
    }
    return null;
  };

  return {
    customerId: findCol([/customer[_\s-]*id/, /cust[_\s-]*id/, /^id$/, /user[_\s-]*id/], false),
    gender: findCol([/gender/, /genre/, /sex/], false),
    age: findCol([/^age$/, /customer[_\s-]*age/], true),
    annualIncome: findCol([/annual[_\s-]*income/, /income/, /salary/], true),
    spendingScore: findCol([/spending[_\s-]*score/, /spend[_\s-]*score/, /score/], true),
    purchaseFrequency: findCol([/purchase[_\s-]*freq/, /frequency/, /visits/], true),
    totalPurchases: findCol([/total[_\s-]*purchases/, /total[_\s-]*orders/, /purchases/], true),
    recency: findCol([/recency/, /days[_\s-]*since/], true),
    monetaryValue: findCol([/monetary/, /total[_\s-]*spend/, /ltv/, /revenue/, /amount/], true),
    preferredCategory: findCol([/category/, /department/, /product[_\s-]*line/], false),
  };
}

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function sqDist(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

function runSingleKMeans(X: number[][], k: number, seed = 42): { labels: number[]; centroids: number[][]; inertia: number } {
  const rng = seededRandom(seed);
  const n = X.length;
  const dims = X[0].length;

  // K-Means++ initialization
  const centroids: number[][] = [];
  centroids.push([...X[Math.floor(rng() * n)]]);

  while (centroids.length < k) {
    const dists = X.map((pt) => {
      let best = Infinity;
      for (const c of centroids) {
        const d = sqDist(pt, c);
        if (d < best) best = d;
      }
      return best;
    });
    const total = dists.reduce((a, b) => a + b, 0) || 1;
    let target = rng() * total;
    let chosen = 0;
    for (let i = 0; i < n; i++) {
      target -= dists[i];
      if (target <= 0) {
        chosen = i;
        break;
      }
    }
    centroids.push([...X[chosen]]);
  }

  let labels = new Array<number>(n).fill(0);
  for (let iter = 0; iter < 60; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = sqDist(X[i], centroids[c]);
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      if (labels[i] !== bestC) {
        labels[i] = bestC;
        changed = true;
      }
    }

    const sums = Array.from({ length: k }, () => new Array<number>(dims).fill(0));
    const counts = new Array<number>(k).fill(0);
    for (let i = 0; i < n; i++) {
      const c = labels[i];
      counts[c]++;
      for (let d = 0; d < dims; d++) sums[c][d] += X[i][d];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        for (let d = 0; d < dims; d++) centroids[c][d] = sums[c][d] / counts[c];
      }
    }
    if (!changed) break;
  }

  let inertia = 0;
  for (let i = 0; i < n; i++) {
    inertia += sqDist(X[i], centroids[labels[i]]);
  }
  return { labels, centroids, inertia };
}

function computeSilhouette(X: number[][], labels: number[]): number {
  const n = X.length;
  const unique = Array.from(new Set(labels));
  if (unique.length < 2 || n <= unique.length) return 0;

  // Sample up to 350 points deterministically for instant responsive UI
  const step = n > 350 ? Math.ceil(n / 350) : 1;
  let totalSil = 0;
  let count = 0;

  for (let i = 0; i < n; i += step) {
    const ci = labels[i];
    let aSum = 0;
    let aCount = 0;
    const bSums: Record<number, number> = {};
    const bCounts: Record<number, number> = {};

    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const dist = Math.sqrt(sqDist(X[i], X[j]));
      const cj = labels[j];
      if (cj === ci) {
        aSum += dist;
        aCount++;
      } else {
        bSums[cj] = (bSums[cj] ?? 0) + dist;
        bCounts[cj] = (bCounts[cj] ?? 0) + 1;
      }
    }

    const a = aCount > 0 ? aSum / aCount : 0;
    let b = Infinity;
    for (const cKey of Object.keys(bSums)) {
      const cId = Number(cKey);
      const avg = bSums[cId] / bCounts[cId];
      if (avg < b) b = avg;
    }
    const denom = Math.max(a, b);
    const s = denom > 0 && Number.isFinite(b) ? (b - a) / denom : 0;
    totalSil += s;
    count++;
  }

  return count > 0 ? totalSil / count : 0;
}

function computePCA2D(X: number[][]): { coords: [number, number][]; varianceRatio: [number, number] } {
  const n = X.length;
  const d = X[0].length;
  if (d < 2 || n < 2) {
    return { coords: X.map((r) => [r[0] ?? 0, r[1] ?? 0]), varianceRatio: [100, 0] };
  }

  // Center matrix
  const means = new Array<number>(d).fill(0);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) means[j] += X[i][j] / n;
  const centered = X.map((row) => row.map((v, j) => v - means[j]));

  // Covariance matrix (d x d)
  const cov = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) {
        cov[a][b] += centered[i][a] * centered[i][b];
      }
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      cov[a][b] /= Math.max(n - 1, 1);
      cov[b][a] = cov[a][b];
    }
  }

  const totalVar = cov.reduce((acc, row, idx) => acc + row[idx], 0) || 1;

  const powerIteration = (mat: number[][]): { vec: number[]; val: number } => {
    let v = Array.from({ length: d }, (_, idx) => (idx === 0 ? 1 : 0.35 / (idx + 1)));
    let norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
    v = v.map((x) => x / norm);
    let val = 0;
    for (let iter = 0; iter < 50; iter++) {
      const next = new Array<number>(d).fill(0);
      for (let r = 0; r < d; r++) {
        for (let c = 0; c < d; c++) next[r] += mat[r][c] * v[c];
      }
      norm = Math.sqrt(next.reduce((s, x) => s + x * x, 0)) || 1;
      v = next.map((x) => x / norm);
      val = 0;
      for (let r = 0; r < d; r++) {
        let mv = 0;
        for (let c = 0; c < d; c++) mv += mat[r][c] * v[c];
        val += v[r] * mv;
      }
    }
    return { vec: v, val };
  };

  const pc1 = powerIteration(cov);
  const deflated = cov.map((row, r) =>
    row.map((val, c) => val - pc1.val * pc1.vec[r] * pc1.vec[c])
  );
  const pc2 = powerIteration(deflated);

  const coords: [number, number][] = centered.map((row) => {
    const x1 = row.reduce((s, val, idx) => s + val * pc1.vec[idx], 0);
    const x2 = row.reduce((s, val, idx) => s + val * pc2.vec[idx], 0);
    return [x1, x2];
  });

  const v1 = Math.max(0, Math.min(100, (pc1.val / totalVar) * 100));
  const v2 = Math.max(0, Math.min(100 - v1, (pc2.val / totalVar) * 100));
  return { coords, varianceRatio: [Number(v1.toFixed(1)), Number(v2.toFixed(1))] };
}

export function runClusteringPipeline(
  rows: CustomerRow[],
  mapping: ColumnMapping,
  selectedFeatures: string[],
  k: number,
  scaler: 'StandardScaler' | 'MinMaxScaler' = 'StandardScaler'
): ClusteringOutput {
  const n = rows.length;
  const dims = selectedFeatures.length;

  // Impute numeric medians
  const medians: number[] = [];
  for (const col of selectedFeatures) {
    const vals = rows
      .map((r) => r[col])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      .sort((a, b) => a - b);
    medians.push(vals.length > 0 ? vals[Math.floor(vals.length / 2)] : 0);
  }

  const rawMatrix: number[][] = rows.map((r) =>
    selectedFeatures.map((col, idx) => {
      const v = r[col];
      return typeof v === 'number' && Number.isFinite(v) ? v : medians[idx];
    })
  );

  const featureMeans = new Array<number>(dims).fill(0);
  const featureStds = new Array<number>(dims).fill(1);
  const featureMins = new Array<number>(dims).fill(Infinity);
  const featureMaxs = new Array<number>(dims).fill(-Infinity);

  for (let d = 0; d < dims; d++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const val = rawMatrix[i][d];
      sum += val;
      if (val < featureMins[d]) featureMins[d] = val;
      if (val > featureMaxs[d]) featureMaxs[d] = val;
    }
    featureMeans[d] = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const diff = rawMatrix[i][d] - featureMeans[d];
      sq += diff * diff;
    }
    featureStds[d] = Math.sqrt(sq / n) || 1;
  }

  const scaledMatrix: number[][] = rawMatrix.map((row) =>
    row.map((val, d) => {
      if (scaler === 'StandardScaler') {
        return (val - featureMeans[d]) / featureStds[d];
      }
      const span = featureMaxs[d] - featureMins[d] || 1;
      return (val - featureMins[d]) / span;
    })
  );

  // Sweep K=2..7 for Elbow + Silhouette diagnostics
  const elbowSeries: { k: number; inertia: number; silhouette: number }[] = [];
  for (let kk = 2; kk <= Math.min(7, n - 1); kk++) {
    const res = runSingleKMeans(scaledMatrix, kk, 42);
    elbowSeries.push({
      k: kk,
      inertia: Number(res.inertia.toFixed(1)),
      silhouette: Number(computeSilhouette(scaledMatrix, res.labels).toFixed(3)),
    });
  }

  const primary = runSingleKMeans(scaledMatrix, k, 42);
  const silhouetteScore = Number(computeSilhouette(scaledMatrix, primary.labels).toFixed(3));

  // Behavioral segment naming using dataset z-scores
  const avgOf = (col: string | null, subset: CustomerRow[]): number | null => {
    if (!col) return null;
    const nums = subset.map((r) => r[col]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (nums.length === 0) return null;
    return nums.reduce((a, b) => a + b, 0) / nums.length;
  };
  const stdOf = (col: string | null): number => {
    if (!col) return 1;
    const nums = rows.map((r) => r[col]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (nums.length < 2) return 1;
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    const v = nums.reduce((s, x) => s + (x - mean) ** 2, 0) / nums.length;
    return Math.sqrt(v) || 1;
  };

  const baseInc = avgOf(mapping.annualIncome, rows) ?? 0;
  const stdInc = stdOf(mapping.annualIncome);
  const baseSp = avgOf(mapping.spendingScore, rows) ?? 0;
  const stdSp = stdOf(mapping.spendingScore);
  const baseFreq = avgOf(mapping.purchaseFrequency, rows) ?? 0;
  const stdFreq = stdOf(mapping.purchaseFrequency);
  const baseRec = avgOf(mapping.recency, rows) ?? 0;
  const stdRec = stdOf(mapping.recency);

  const clusterMeta = Array.from({ length: k }, (_, cid) => {
    const subset = rows.filter((_, idx) => primary.labels[idx] === cid);
    const inc = avgOf(mapping.annualIncome, subset);
    const sp = avgOf(mapping.spendingScore, subset);
    const fq = avgOf(mapping.purchaseFrequency, subset);
    const rec = avgOf(mapping.recency, subset);

    const zInc = inc !== null && mapping.annualIncome ? (inc - baseInc) / stdInc : 0;
    const zSp = sp !== null && mapping.spendingScore ? (sp - baseSp) / stdSp : 0;
    const zFreq = fq !== null && mapping.purchaseFrequency ? (fq - baseFreq) / stdFreq : 0;
    const zRec = rec !== null && mapping.recency ? (rec - baseRec) / stdRec : 0;

    return {
      cid,
      zInc,
      zSp,
      zFreq,
      zRec,
      valueScore: zInc + zSp + zFreq - 0.5 * zRec,
    };
  }).sort((a, b) => b.valueScore - a.valueScore);

  const clusterToSegment: Record<number, string> = {};
  const usedNames: Record<string, number> = {};

  for (const item of clusterMeta) {
    let baseName = 'Core Regulars';
    if (mapping.recency && item.zRec > 0.75 && item.zSp < -0.25) {
      baseName = 'At-Risk Customers';
    } else if (item.zInc >= 0.45 && item.zSp >= 0.35) {
      baseName = 'Premium Customers';
    } else if (item.zInc >= 0.45 && item.zSp < -0.25) {
      baseName = 'High Income Low Spenders';
    } else if (item.zSp >= 0.35 && item.zInc < 0.45) {
      baseName = 'Potential Loyalists';
    } else if (item.zInc < -0.35 && item.zSp >= -0.35) {
      baseName = 'Budget Customers';
    } else if (item.zSp < -0.45 && item.zFreq < -0.35) {
      baseName = 'At-Risk Customers';
    }

    if (usedNames[baseName]) {
      usedNames[baseName]++;
      clusterToSegment[item.cid] = `${baseName} (Tier ${usedNames[baseName]})`;
    } else {
      usedNames[baseName] = 1;
      clusterToSegment[item.cid] = baseName;
    }
  }

  const profiles: SegmentProfile[] = Array.from({ length: k }, (_, cid) => {
    const subset = rows.filter((_, idx) => primary.labels[idx] === cid);
    const monVals = mapping.monetaryValue
      ? subset
          .map((r) => r[mapping.monetaryValue!])
          .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      : [];
    const totalRevenue = monVals.length > 0 ? monVals.reduce((a, b) => a + b, 0) : null;

    return {
      clusterId: cid,
      segment: clusterToSegment[cid],
      customers: subset.length,
      sharePct: Number(((subset.length / n) * 100).toFixed(1)),
      avgAge: avgOf(mapping.age, subset),
      avgIncome: avgOf(mapping.annualIncome, subset),
      avgSpendingScore: avgOf(mapping.spendingScore, subset),
      avgFrequency: avgOf(mapping.purchaseFrequency, subset),
      avgRecency: avgOf(mapping.recency, subset),
      avgMonetary: avgOf(mapping.monetaryValue, subset),
      totalRevenue,
    };
  }).sort((a, b) => b.customers - a.customers);

  const pca = computePCA2D(scaledMatrix);
  const pcaCoords = pca.coords.map(([pc1, pc2], idx) => ({
    pc1,
    pc2,
    segment: clusterToSegment[primary.labels[idx]],
    label: mapping.customerId ? String(rows[idx][mapping.customerId] ?? `Row ${idx + 1}`) : `Row ${idx + 1}`,
  }));

  return {
    k,
    scaler,
    selectedFeatures,
    labels: primary.labels,
    centroidsScaled: primary.centroids,
    featureMeans,
    featureStds,
    featureMins,
    featureMaxs,
    silhouetteScore,
    elbowSeries,
    pcaCoords,
    pcaVariance: pca.varianceRatio,
    clusterToSegment,
    profiles,
  };
}

export function predictSingleCustomer(
  inputValues: Record<string, number>,
  clustering: ClusteringOutput
): { clusterId: number; segment: string } {
  const scaled = clustering.selectedFeatures.map((feat, d) => {
    const val = inputValues[feat] ?? clustering.featureMeans[d];
    if (clustering.scaler === 'StandardScaler') {
      return (val - clustering.featureMeans[d]) / clustering.featureStds[d];
    }
    const span = clustering.featureMaxs[d] - clustering.featureMins[d] || 1;
    return (val - clustering.featureMins[d]) / span;
  });

  let bestCluster = 0;
  let bestDist = Infinity;
  clustering.centroidsScaled.forEach((centroid, cid) => {
    const dist = sqDist(scaled, centroid);
    if (dist < bestDist) {
      bestDist = dist;
      bestCluster = cid;
    }
  });

  return {
    clusterId: bestCluster,
    segment: clustering.clusterToSegment[bestCluster] ?? `Cluster ${bestCluster}`,
  };
}

export function generateMarketingPlaybooks(
  profiles: SegmentProfile[],
  rows: CustomerRow[],
  mapping: ColumnMapping
): MarketingPlaybook[] {
  const meanOf = (col: string | null): number | null => {
    if (!col) return null;
    const nums = rows.map((r) => r[col]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    return nums.length > 0 ? nums.reduce((a, b) => a + b, 0) / nums.length : null;
  };
  const baseInc = meanOf(mapping.annualIncome);
  const baseSp = meanOf(mapping.spendingScore);
  const baseFq = meanOf(mapping.purchaseFrequency);
  const baseRec = meanOf(mapping.recency);

  return profiles.map((p) => {
    const measured: string[] = [
      `${p.customers.toLocaleString()} customers (${p.sharePct.toFixed(1)}% of total customer base).`,
    ];
    if (p.avgIncome !== null && baseInc !== null) {
      const pct = ((p.avgIncome - baseInc) / Math.max(baseInc, 1)) * 100;
      measured.push(`Mean annual income: $${Math.round(p.avgIncome).toLocaleString()} (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}% vs overall average).`);
    }
    if (p.avgSpendingScore !== null && baseSp !== null) {
      const diff = p.avgSpendingScore - baseSp;
      measured.push(`Mean spending score: ${p.avgSpendingScore.toFixed(1)}/100 (${diff >= 0 ? '+' : ''}${diff.toFixed(1)} pts vs baseline).`);
    }
    if (p.avgFrequency !== null && baseFq !== null) {
      measured.push(`Purchase frequency averages ${p.avgFrequency.toFixed(1)} orders/yr (baseline ${baseFq.toFixed(1)}).`);
    }
    if (p.avgRecency !== null && baseRec !== null) {
      measured.push(`Last purchase recency averages ${Math.round(p.avgRecency)} days (baseline ${Math.round(baseRec)} days).`);
    }

    let objective = 'Steady Engagement & Gradual Tier Migration';
    let channels = 'Lifecycle Email · Dynamic Web Merchandising';
    let tactics = [
      'Deliver replenishment reminders calibrated to observed order cadence.',
      'Test value-threshold upsells to migrate engaged buyers toward Loyalist tiers.',
      'Protect margins by avoiding blanket percentage discounts.',
    ];

    if (p.segment.includes('Premium')) {
      objective = 'Retention, Advocacy & Margin Expansion';
      channels = 'VIP Concierge · Early-Access Portal · Private Events';
      tactics = [
        'Offer invite-only VIP membership with priority fulfillment and dedicated support.',
        'Grant 72-hour early access to flagship launches and limited-edition collections.',
        'Replace broad discounts with experiential perks and high-touch referral rewards.',
      ];
    } else if (p.segment.includes('Potential Loyalist')) {
      objective = 'Frequency Lift & Habit Formation';
      channels = 'Personalized Email · Product Recommendations · SMS Drops';
      tactics = [
        'Enroll customers in points-per-order loyalty milestones to accelerate repeat orders.',
        'Deliver personalized cross-sell recommendations anchored on primary categories.',
        'Run member-exclusive 48-hour previews instead of margin-eroding markdowns.',
      ];
    } else if (p.segment.includes('High Income Low Spender')) {
      objective = 'Wallet-Share Conversion & Value Discovery';
      channels = 'Curated Lookbooks · Assisted Demos · Executive Briefings';
      tactics = [
        'Deploy personalized premium product demonstrations highlighting craft and durability.',
        'Provide complimentary white-glove onboarding or private consultations.',
        'Test complimentary upgrade incentives over standard coupon codes.',
      ];
    } else if (p.segment.includes('At-Risk')) {
      objective = 'Churn Prevention & Automated Win-Back';
      channels = 'Triggered Win-Back Email · Retargeting · SMS Incentive';
      tactics = [
        'Trigger multi-step win-back sequence tailored to elevated recency windows.',
        'Include a time-boxed comeback credit or free shipping voucher to lower re-entry friction.',
        'Capture churn drivers via a concise 1-click pulse survey.',
      ];
    } else if (p.segment.includes('Budget')) {
      objective = 'Basket Size Growth & Seasonal Capture';
      channels = 'Promotional Digest · Bundle Merchandising · Seasonal Campaigns';
      tactics = [
        'Promote multi-item value bundles and threshold free-shipping tiers to raise average order value.',
        'Time flash offers and seasonal clearances around monthly payday cycles.',
        'Highlight subscription savings and everyday essential multipacks.',
      ];
    }

    return {
      segment: p.segment,
      customers: p.customers,
      sharePct: p.sharePct,
      objective,
      channels,
      measuredBehavior: measured,
      recommendedTactics: tactics,
    };
  });
}

export function pearsonCorrelation(x: number[], y: number[]): number {
  const n = Math.min(x.length, y.length);
  if (n < 3) return 0;
  const mx = x.reduce((a, b) => a + b, 0) / n;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const a = x[i] - mx;
    const b = y[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  const denom = Math.sqrt(dx * dy);
  return denom > 0 ? num / denom : 0;
}
