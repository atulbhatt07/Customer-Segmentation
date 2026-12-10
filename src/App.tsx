import React, { useEffect, useMemo, useState } from 'react';
import {
  BarChart3,
  Code2,
  Database,
  Download,
  FileSpreadsheet,
  LayoutDashboard,
  Layers,
  Menu,
  Search,
  Sparkles,
  Target,
  Upload,
  UserCheck,
  X,
} from 'lucide-react';
import {
  DualCurveChart,
  HistogramChart,
  HorizontalBarChart,
  ScatterPlot2D,
} from './components/Charts';
import { ProjectSourceView } from './components/ProjectSourceView';
import {
  analyzeDataset,
  autoMapColumns,
  ColumnMapping,
  CustomerRow,
  generateMarketingPlaybooks,
  parseCSV,
  pearsonCorrelation,
  predictSingleCustomer,
  runClusteringPipeline,
  SEGMENT_COLORS,
} from './lib/mlEngine';

type NavTab =
  | 'overview'
  | 'dataset'
  | 'eda'
  | 'clustering'
  | 'marketing'
  | 'explorer'
  | 'source';

const NAV_ITEMS: { id: NavTab; label: string; icon: React.FC<{ className?: string }> }[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'dataset', label: 'Dataset & Mapping', icon: Database },
  { id: 'eda', label: 'Exploratory Analysis', icon: BarChart3 },
  { id: 'clustering', label: 'Clustering & PCA', icon: Layers },
  { id: 'marketing', label: 'Targeted Marketing', icon: Target },
  { id: 'explorer', label: 'Explorer & Predictor', icon: UserCheck },
  { id: 'source', label: 'Python Source & ZIP', icon: Code2 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [datasetName, setDatasetName] = useState<string>('sample_customers.csv (Synthetic)');
  const [headers, setHeaders] = useState<string[]>([]);
  const [rows, setRows] = useState<CustomerRow[]>([]);
  const [mapping, setMapping] = useState<ColumnMapping>({
    customerId: null,
    gender: null,
    age: null,
    annualIncome: null,
    spendingScore: null,
    purchaseFrequency: null,
    totalPurchases: null,
    recency: null,
    monetaryValue: null,
    preferredCategory: null,
  });

  const [kClusters, setKClusters] = useState<number>(5);
  const [scaler, setScaler] = useState<'StandardScaler' | 'MinMaxScaler'>('StandardScaler');
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);

  // EDA controls
  const [edaUniCol, setEdaUniCol] = useState<string>('');
  const [edaBiX, setEdaBiX] = useState<string>('');
  const [edaBiY, setEdaBiY] = useState<string>('');

  // Explorer & Predictor controls
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [segmentFilter, setSegmentFilter] = useState<string>('ALL');
  const [predictorInputs, setPredictorInputs] = useState<Record<string, number>>({});
  const [predictionResult, setPredictionResult] = useState<{ clusterId: number; segment: string } | null>(null);

  const applyParsedDataset = (parsedHeaders: string[], parsedRows: CustomerRow[], name: string) => {
    const val = analyzeDataset(parsedHeaders, parsedRows);
    if (val.rowCount < 15 || val.numericCols.length < 2) {
      setLoadError('Dataset must contain at least 15 rows and 2 numeric columns.');
      return;
    }
    const autoMap = autoMapColumns(parsedHeaders, val.numericCols);
    const defaultClusterCols = val.numericCols
      .filter((c) => !/(customerid|^id$)/i.test(c))
      .slice(0, 6);

    setHeaders(parsedHeaders);
    setRows(parsedRows);
    setDatasetName(name);
    setMapping(autoMap);
    setSelectedFeatures(defaultClusterCols.length >= 2 ? defaultClusterCols : val.numericCols.slice(0, 2));
    setEdaUniCol(autoMap.annualIncome ?? val.numericCols[0]);
    setEdaBiX(autoMap.annualIncome ?? val.numericCols[0]);
    setEdaBiY(autoMap.spendingScore ?? val.numericCols[Math.min(1, val.numericCols.length - 1)]);
    setSegmentFilter('ALL');
    setPredictionResult(null);
    setLoadError(null);

    const defaults: Record<string, number> = {};
    for (const col of val.numericCols) {
      const nums = parsedRows
        .map((r) => r[col])
        .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
        .sort((a, b) => a - b);
      defaults[col] = nums.length > 0 ? nums[Math.floor(nums.length / 2)] : 0;
    }
    setPredictorInputs(defaults);
  };

  useEffect(() => {
    fetch('/sample_customers.csv')
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load sample dataset.');
        return res.text();
      })
      .then((csvText) => {
        const parsed = parseCSV(csvText);
        applyParsedDataset(parsed.headers, parsed.rows, 'sample_customers.csv (Synthetic)');
      })
      .catch((err) => setLoadError(err instanceof Error ? err.message : 'Unable to load dataset.'))
      .finally(() => setIsLoading(false));
  }, []);

  const validation = useMemo(() => analyzeDataset(headers, rows), [headers, rows]);

  const clustering = useMemo(() => {
    if (rows.length < 15 || selectedFeatures.length < 2) return null;
    return runClusteringPipeline(rows, mapping, selectedFeatures, kClusters, scaler);
  }, [rows, mapping, selectedFeatures, kClusters, scaler]);

  const playbooks = useMemo(() => {
    if (!clustering) return [];
    return generateMarketingPlaybooks(clustering.profiles, rows, mapping);
  }, [clustering, rows, mapping]);

  const handleFileUpload = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result ?? '');
        const parsed = parseCSV(text);
        applyParsedDataset(parsed.headers, parsed.rows, file.name);
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : 'Could not parse CSV file.');
      }
    };
    reader.readAsText(file);
  };

  const downloadCSV = (filename: string, exportRows: CustomerRow[], includeSegment: boolean) => {
    if (exportRows.length === 0) return;
    const cols = includeSegment ? [...headers, 'Cluster', 'Segment'] : headers;
    const lines = [cols.join(',')];
    exportRows.forEach((r, idx) => {
      const vals = headers.map((h) => {
        const raw = r[h] ?? '';
        const str = String(raw);
        return str.includes(',') ? `"${str.replace(/"/g, '""')}"` : str;
      });
      if (includeSegment && clustering) {
        const cid = clustering.labels[idx] ?? 0;
        const seg = clustering.clusterToSegment[cid] ?? `Cluster ${cid}`;
        vals.push(String(cid), `"${seg}"`);
      }
      lines.push(vals.join(','));
    });
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Overview KPI calculations
  const overviewStats = useMemo(() => {
    const avgOf = (col: string | null): number | null => {
      if (!col) return null;
      const vals = rows.map((r) => r[col]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
      return vals.length > 0 ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    };
    const genderCounts: Record<string, number> = {};
    if (mapping.gender) {
      for (const r of rows) {
        const g = String(r[mapping.gender] ?? 'Unspecified');
        genderCounts[g] = (genderCounts[g] ?? 0) + 1;
      }
    }
    const topSeg =
      clustering?.profiles
        .slice()
        .sort((a, b) => (b.totalRevenue ?? b.avgSpendingScore ?? b.customers) - (a.totalRevenue ?? a.avgSpendingScore ?? a.customers))[0] ?? null;

    return {
      totalCustomers: rows.length,
      avgAge: avgOf(mapping.age),
      avgIncome: avgOf(mapping.annualIncome),
      avgSpend: avgOf(mapping.spendingScore),
      segmentCount: clustering?.profiles.length ?? 0,
      topSegment: topSeg,
      genderItems: Object.entries(genderCounts)
        .sort((a, b) => b[1] - a[1])
        .map(([label, value]) => ({
          label,
          value,
          subLabel: `${((value / Math.max(rows.length, 1)) * 100).toFixed(1)}%`,
        })),
    };
  }, [rows, mapping, clustering]);

  const filteredExplorerRows = useMemo(() => {
    if (!clustering) return [];
    const q = searchQuery.trim().toLowerCase();
    return rows
      .map((r, idx) => {
        const cid = clustering.labels[idx];
        const seg = clustering.clusterToSegment[cid];
        return { row: r, cid, seg };
      })
      .filter(({ row, seg }) => {
        if (segmentFilter !== 'ALL' && seg !== segmentFilter) return false;
        if (!q) return true;
        if (mapping.customerId) {
          return String(row[mapping.customerId] ?? '').toLowerCase().includes(q);
        }
        return Object.values(row).some((v) => String(v ?? '').toLowerCase().includes(q));
      });
  }, [rows, clustering, searchQuery, segmentFilter, mapping.customerId]);

  const activeNavTitle = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Overview';

  return (
    <div className="min-h-screen bg-[#090B10] text-[#E6E9F0] flex">
      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 border-r border-[#1F2637] bg-[#0D1017] flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="px-5 py-5 border-b border-[#1F2637] flex items-center justify-between">
          <div>
            <div className="text-[15px] font-semibold text-white tracking-tight">Customer Segmentation</div>
            <div className="text-xs text-slate-400 mt-0.5">Targeted Marketing ML</div>
          </div>
          <button
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 text-slate-400 hover:text-white"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-[#171C2B] text-white font-medium'
                    : 'text-slate-400 hover:bg-[#131722] hover:text-slate-200'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-indigo-400' : 'text-slate-500'}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-[#1F2637] px-4 py-3.5 text-xs text-slate-400 space-y-1">
          <div className="truncate text-slate-300 font-medium">{datasetName}</div>
          <div className="tabular-nums">
            {rows.length.toLocaleString()} records · {kClusters} clusters
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb left, 1 primary action right */}
        <header className="sticky top-0 z-30 flex items-center justify-between gap-8 border-b border-[#1F2637] bg-[#090B10]/95 backdrop-blur px-6 py-3.5">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 rounded-md border border-[#1F2637] text-slate-300 hover:text-white"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="text-slate-400">Customer Segmentation</span>
              <span className="text-slate-600">/</span>
              <span className="font-medium text-white truncate">{activeNavTitle}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <a
              href="/customer-segmentation.zip"
              download="customer-segmentation.zip"
              className="inline-flex items-center gap-2 rounded-lg bg-[#6366F1] px-4 py-2 text-xs font-medium text-white hover:bg-[#4F46E5] transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              Download Python ZIP
            </a>
          </div>
        </header>

        <main className="flex-1 px-6 py-6 max-w-[1320px] w-full mx-auto space-y-6">
          {loadError && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
              {loadError}
            </div>
          )}

          {isLoading ? (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {Array.from({ length: 6 }).map((_, idx) => (
                <div key={idx} className="h-28 rounded-xl border border-[#1F2637] bg-[#11141D] animate-pulse" />
              ))}
            </div>
          ) : (
            <>
              {/* OVERVIEW */}
              {activeTab === 'overview' && (
                <div className="space-y-6">
                  <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1F2637] pb-4">
                    <div>
                      <h1 className="text-2xl font-bold text-white">Executive Overview</h1>
                      <p className="text-sm text-slate-400 mt-1">
                        Dynamic KPIs, behavioral segment distribution, and purchasing intelligence.
                      </p>
                    </div>
                    <button
                      onClick={() => downloadCSV('customer_segments_labeled.csv', rows, true)}
                      className="inline-flex items-center gap-2 rounded-lg border border-[#273145] bg-[#11141D] px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-[#171C28] transition-colors whitespace-nowrap"
                    >
                      <FileSpreadsheet className="h-3.5 w-3.5 text-indigo-400" />
                      Export Labeled CSV
                    </button>
                  </div>

                  {/* 6 KPI Cards */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="text-xs font-medium text-slate-400">Total Customers</div>
                      <div className="mt-2 text-2xl font-bold text-white tabular-nums">
                        {overviewStats.totalCustomers.toLocaleString()}
                      </div>
                      <div className="mt-1 text-xs text-slate-500 truncate">{datasetName}</div>
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="text-xs font-medium text-slate-400">Average Customer Age</div>
                      <div className="mt-2 text-2xl font-bold text-white tabular-nums">
                        {overviewStats.avgAge !== null ? `${overviewStats.avgAge.toFixed(1)} yrs` : 'N/A'}
                      </div>
                      <div className="mt-1 text-xs text-slate-500">
                        {mapping.age ? `Column: ${mapping.age}` : 'Map Age column'}
                      </div>
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="text-xs font-medium text-slate-400">Average Annual Income</div>
                      <div className="mt-2 text-2xl font-bold text-white tabular-nums">
                        {overviewStats.avgIncome !== null
                          ? `$${Math.round(overviewStats.avgIncome).toLocaleString()}`
                          : 'N/A'}
                      </div>
                      <div className="mt-1 text-xs text-slate-500">
                        {mapping.annualIncome ? `Column: ${mapping.annualIncome}` : 'Map Income column'}
                      </div>
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="text-xs font-medium text-slate-400">Average Spending Score</div>
                      <div className="mt-2 text-2xl font-bold text-white tabular-nums">
                        {overviewStats.avgSpend !== null
                          ? `${overviewStats.avgSpend.toFixed(1)} / 100`
                          : 'N/A'}
                      </div>
                      <div className="mt-1 text-xs text-slate-500">Behavioral propensity index</div>
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="text-xs font-medium text-slate-400">Customer Segments</div>
                      <div className="mt-2 text-2xl font-bold text-white tabular-nums">
                        {overviewStats.segmentCount}
                      </div>
                      <div className="mt-1 text-xs text-slate-500 tabular-nums">
                        K-Means Silhouette: {clustering?.silhouetteScore.toFixed(3) ?? 'N/A'}
                      </div>
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="text-xs font-medium text-slate-400">Highest Value Segment</div>
                      <div className="mt-2 text-xl font-bold text-white truncate">
                        {overviewStats.topSegment?.segment ?? 'N/A'}
                      </div>
                      <div className="mt-1 text-xs text-slate-500 tabular-nums">
                        {overviewStats.topSegment?.totalRevenue
                          ? `$${Math.round(overviewStats.topSegment.totalRevenue).toLocaleString()} total spend`
                          : `${overviewStats.topSegment?.customers ?? 0} customers`}
                      </div>
                    </div>
                  </div>

                  {/* Distribution Grid */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-4">Customer Segment Distribution</h3>
                      <HorizontalBarChart
                        items={(clustering?.profiles ?? []).map((p, idx) => ({
                          label: p.segment,
                          value: p.customers,
                          subLabel: `${p.sharePct}%`,
                          color: SEGMENT_COLORS[idx % SEGMENT_COLORS.length],
                        }))}
                      />
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-4">Gender Distribution</h3>
                      {overviewStats.genderItems.length > 0 ? (
                        <HorizontalBarChart items={overviewStats.genderItems} />
                      ) : (
                        <p className="text-sm text-slate-400">No Gender column mapped in current dataset.</p>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-1">
                        Annual Income Distribution
                      </h3>
                      <p className="text-xs text-slate-400 mb-2">Frequency histogram across active records</p>
                      {mapping.annualIncome ? (
                        <HistogramChart
                          values={rows
                            .map((r) => r[mapping.annualIncome!])
                            .filter((v): v is number => typeof v === 'number')}
                          color="#6366F1"
                          label={mapping.annualIncome}
                        />
                      ) : (
                        <p className="text-sm text-slate-400 py-8">Map an Annual Income column.</p>
                      )}
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-1">
                        Spending Score Distribution
                      </h3>
                      <p className="text-xs text-slate-400 mb-2">Propensity spread across 1–100 scale</p>
                      {mapping.spendingScore ? (
                        <HistogramChart
                          values={rows
                            .map((r) => r[mapping.spendingScore!])
                            .filter((v): v is number => typeof v === 'number')}
                          color="#22D3EE"
                          label={mapping.spendingScore}
                        />
                      ) : (
                        <p className="text-sm text-slate-400 py-8">Map a Spending Score column.</p>
                      )}
                    </div>
                  </div>

                  {/* Top Customer Insights */}
                  {clustering && (
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-3">Automated Customer Insights</h3>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-sm text-slate-300">
                        <div className="rounded-lg border border-[#1B2232] bg-[#0D1017] p-3.5">
                          Largest segment is <span className="font-semibold text-white">{clustering.profiles[0]?.segment}</span>{' '}
                          with <span className="tabular-nums font-semibold text-white">{clustering.profiles[0]?.customers}</span>{' '}
                          customers ({clustering.profiles[0]?.sharePct}%).
                        </div>
                        {mapping.annualIncome && mapping.spendingScore && (
                          <div className="rounded-lg border border-[#1B2232] bg-[#0D1017] p-3.5">
                            Income vs. Spending correlation is{' '}
                            <span className="font-mono tabular-nums font-semibold text-white">
                              r ={' '}
                              {pearsonCorrelation(
                                rows.map((r) => Number(r[mapping.annualIncome!] ?? 0)),
                                rows.map((r) => Number(r[mapping.spendingScore!] ?? 0))
                              ).toFixed(2)}
                            </span>
                            , confirming distinct behavioral tiers within similar income bands.
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* DATASET & MAPPING */}
              {activeTab === 'dataset' && (
                <div className="space-y-6">
                  <div className="border-b border-[#1F2637] pb-4">
                    <h1 className="text-2xl font-bold text-white">Dataset Management & Schema Mapping</h1>
                    <p className="text-sm text-slate-400 mt-1">
                      Drag and drop any customer CSV file, inspect data quality, and map column roles.
                    </p>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                    <label
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        const f = e.dataTransfer.files?.[0];
                        if (f) handleFileUpload(f);
                      }}
                      className="lg:col-span-2 flex flex-col items-center justify-center rounded-xl border border-dashed border-[#334155] bg-[#11141D] p-8 text-center cursor-pointer hover:border-indigo-500 transition-colors"
                    >
                      <Upload className="h-6 w-6 text-indigo-400 mb-2" />
                      <div className="text-sm font-medium text-white">Drag and drop a CSV dataset here, or click to browse</div>
                      <div className="text-xs text-slate-400 mt-1">
                        Supports CustomerID, Gender, Age, Annual Income, Spending Score, RFM columns, or custom schemas
                      </div>
                      <input
                        type="file"
                        accept=".csv"
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) handleFileUpload(f);
                        }}
                      />
                    </label>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5 flex flex-col justify-between">
                      <div>
                        <h3 className="text-sm font-semibold text-white">Data Quality Audit</h3>
                        <div className="mt-3 space-y-2 text-xs text-slate-300 tabular-nums">
                          <div className="flex justify-between">
                            <span className="text-slate-400">Records</span>
                            <span>{validation.rowCount.toLocaleString()}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Numeric / Categorical</span>
                            <span>{validation.numericCols.length} / {validation.categoricalCols.length}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Missing Cells</span>
                            <span>{validation.missingCells}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Exact Duplicates</span>
                            <span>{validation.duplicateCount}</span>
                          </div>
                        </div>
                      </div>
                      <button
                        onClick={() => downloadCSV('cleaned_customers.csv', rows, false)}
                        className="mt-4 w-full rounded-lg border border-[#273145] bg-[#161B26] py-2 text-xs font-medium text-slate-200 hover:bg-[#1E2536] transition-colors"
                      >
                        Download Cleaned CSV
                      </button>
                    </div>
                  </div>

                  {/* Column Mapping */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                    <h3 className="text-sm font-semibold text-white mb-4">Flexible Column Role Mapping</h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                      {(
                        [
                          ['customerId', 'Customer ID'],
                          ['gender', 'Gender'],
                          ['age', 'Age'],
                          ['annualIncome', 'Annual Income'],
                          ['spendingScore', 'Spending Score'],
                          ['purchaseFrequency', 'Purchase Frequency'],
                          ['totalPurchases', 'Total Purchases'],
                          ['recency', 'Recency'],
                          ['monetaryValue', 'Monetary Value'],
                          ['preferredCategory', 'Category'],
                        ] as [keyof ColumnMapping, string][]
                      ).map(([key, label]) => (
                        <div key={key}>
                          <label className="block text-xs text-slate-400 mb-1">{label}</label>
                          <select
                            value={mapping[key] ?? ''}
                            onChange={(e) =>
                              setMapping((prev) => ({ ...prev, [key]: e.target.value || null }))
                            }
                            className="w-full rounded-lg border border-[#273145] bg-[#0D1017] px-2.5 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                          >
                            <option value="">(None)</option>
                            {headers.map((h) => (
                              <option key={h} value={h}>
                                {h}
                              </option>
                            ))}
                          </select>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Data Preview Table */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] overflow-hidden">
                    <div className="px-5 py-3.5 border-b border-[#1F2637] text-sm font-semibold text-white">
                      Dataset Preview (First 15 Rows)
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-[#0D1017] text-slate-400 border-b border-[#1F2637]">
                          <tr>
                            {headers.map((h) => (
                              <th key={h} className="px-4 py-2.5 font-medium whitespace-nowrap">
                                {h}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#171C28]">
                          {rows.slice(0, 15).map((r, idx) => (
                            <tr key={idx} className="hover:bg-[#151A26]">
                              {headers.map((h) => (
                                <td key={h} className="px-4 py-2 text-slate-200 whitespace-nowrap tabular-nums">
                                  {String(r[h] ?? '—')}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* EXPLORATORY DATA ANALYSIS */}
              {activeTab === 'eda' && (
                <div className="space-y-6">
                  <div className="border-b border-[#1F2637] pb-4">
                    <h1 className="text-2xl font-bold text-white">Exploratory Data Analysis</h1>
                    <p className="text-sm text-slate-400 mt-1">
                      Univariate distributions, bivariate correlations, and feature correlation matrix.
                    </p>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    {/* Univariate */}
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="flex items-center justify-between gap-4 mb-3">
                        <h3 className="text-sm font-semibold text-white">Univariate Distribution</h3>
                        <select
                          value={edaUniCol}
                          onChange={(e) => setEdaUniCol(e.target.value)}
                          className="rounded-lg border border-[#273145] bg-[#0D1017] px-2.5 py-1.5 text-xs text-white"
                        >
                          {validation.numericCols.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </div>
                      {edaUniCol && (
                        <>
                          <HistogramChart
                            values={rows
                              .map((r) => r[edaUniCol])
                              .filter((v): v is number => typeof v === 'number')}
                            label={edaUniCol}
                            color="#6366F1"
                          />
                          {(() => {
                            const vals = rows
                              .map((r) => r[edaUniCol])
                              .filter((v): v is number => typeof v === 'number')
                              .sort((a, b) => a - b);
                            if (vals.length === 0) return null;
                            const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
                            const median = vals[Math.floor(vals.length / 2)];
                            return (
                              <div className="mt-4 grid grid-cols-3 gap-2 text-xs tabular-nums border-t border-[#1F2637] pt-3">
                                <div>
                                  <div className="text-slate-400">Mean</div>
                                  <div className="text-white font-semibold mt-0.5">{mean.toFixed(1)}</div>
                                </div>
                                <div>
                                  <div className="text-slate-400">Median</div>
                                  <div className="text-white font-semibold mt-0.5">{median.toFixed(1)}</div>
                                </div>
                                <div>
                                  <div className="text-slate-400">Min / Max</div>
                                  <div className="text-white font-semibold mt-0.5">
                                    {vals[0].toFixed(0)} / {vals[vals.length - 1].toFixed(0)}
                                  </div>
                                </div>
                              </div>
                            );
                          })()}
                        </>
                      )}
                    </div>

                    {/* Bivariate Scatter */}
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                        <h3 className="text-sm font-semibold text-white">Bivariate Scatter & Correlation</h3>
                        <div className="flex items-center gap-2">
                          <select
                            value={edaBiX}
                            onChange={(e) => setEdaBiX(e.target.value)}
                            className="rounded-lg border border-[#273145] bg-[#0D1017] px-2 py-1 text-xs text-white"
                          >
                            {validation.numericCols.map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                          <span className="text-xs text-slate-500">vs</span>
                          <select
                            value={edaBiY}
                            onChange={(e) => setEdaBiY(e.target.value)}
                            className="rounded-lg border border-[#273145] bg-[#0D1017] px-2 py-1 text-xs text-white"
                          >
                            {validation.numericCols.map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                      {edaBiX && edaBiY && clustering && (
                        <>
                          <ScatterPlot2D
                            points={rows.map((r, i) => ({
                              x: Number(r[edaBiX] ?? 0),
                              y: Number(r[edaBiY] ?? 0),
                              group: clustering.clusterToSegment[clustering.labels[i]],
                              label: mapping.customerId ? String(r[mapping.customerId] ?? '') : undefined,
                            }))}
                            xLabel={edaBiX}
                            yLabel={edaBiY}
                            height={290}
                          />
                          <div className="mt-2 text-xs text-slate-400">
                            Pearson correlation:{' '}
                            <span className="font-mono text-white tabular-nums">
                              r ={' '}
                              {pearsonCorrelation(
                                rows.map((r) => Number(r[edaBiX] ?? 0)),
                                rows.map((r) => Number(r[edaBiY] ?? 0))
                              ).toFixed(3)}
                            </span>
                          </div>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Correlation Matrix */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5 overflow-x-auto">
                    <h3 className="text-sm font-semibold text-white mb-4">Multivariate Pearson Correlation Matrix</h3>
                    <table className="w-full text-xs tabular-nums">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-slate-400">Feature</th>
                          {validation.numericCols.map((c) => (
                            <th key={c} className="p-2 text-center text-slate-400 font-medium whitespace-nowrap">
                              {c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {validation.numericCols.map((rowCol) => (
                          <tr key={rowCol} className="border-t border-[#171C28]">
                            <td className="p-2 font-medium text-slate-200 whitespace-nowrap">{rowCol}</td>
                            {validation.numericCols.map((colCol) => {
                              const r = pearsonCorrelation(
                                rows.map((x) => Number(x[rowCol] ?? 0)),
                                rows.map((x) => Number(x[colCol] ?? 0))
                              );
                              const bg =
                                r >= 0
                                  ? `rgba(99, 102, 241, ${Math.abs(r) * 0.45})`
                                  : `rgba(244, 63, 94, ${Math.abs(r) * 0.45})`;
                              return (
                                <td
                                  key={colCol}
                                  className="p-2 text-center font-mono text-white"
                                  style={{ backgroundColor: bg }}
                                >
                                  {r.toFixed(2)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* CLUSTERING & PCA */}
              {activeTab === 'clustering' && clustering && (
                <div className="space-y-6">
                  <div className="border-b border-[#1F2637] pb-4">
                    <h1 className="text-2xl font-bold text-white">ML Clustering & PCA Visualization</h1>
                    <p className="text-sm text-slate-400 mt-1">
                      Tune K-Means++ clusters, scaling pipeline, and explore PCA 2D projections and behavioral profiles.
                    </p>
                  </div>

                  {/* Controls */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5 grid grid-cols-1 lg:grid-cols-3 gap-6">
                    <div>
                      <label className="block text-xs font-medium text-slate-300 mb-2">
                        Number of Clusters (K = {kClusters})
                      </label>
                      <input
                        type="range"
                        min={2}
                        max={7}
                        value={kClusters}
                        onChange={(e) => setKClusters(Number(e.target.value))}
                        className="w-full accent-indigo-500"
                      />
                      <div className="mt-2 text-xs text-slate-400 tabular-nums">
                        Mean Silhouette Score: <span className="text-white font-semibold">{clustering.silhouetteScore.toFixed(3)}</span>
                      </div>
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-slate-300 mb-2">Feature Scaling</label>
                      <div className="flex gap-2">
                        {(['StandardScaler', 'MinMaxScaler'] as const).map((sc) => (
                          <button
                            key={sc}
                            onClick={() => setScaler(sc)}
                            className={`px-3 py-2 rounded-lg text-xs font-medium border transition-colors ${
                              scaler === sc
                                ? 'bg-[#6366F1] border-[#6366F1] text-white'
                                : 'bg-[#0D1017] border-[#273145] text-slate-300 hover:text-white'
                            }`}
                          >
                            {sc}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-slate-300 mb-2">
                        Clustering Features (select 2+)
                      </label>
                      <div className="flex flex-wrap gap-1.5">
                        {validation.numericCols.map((col) => {
                          const active = selectedFeatures.includes(col);
                          return (
                            <button
                              key={col}
                              onClick={() => {
                                setSelectedFeatures((prev) => {
                                  if (prev.includes(col)) {
                                    return prev.length > 2 ? prev.filter((c) => c !== col) : prev;
                                  }
                                  return [...prev, col];
                                });
                              }}
                              className={`px-2.5 py-1 rounded-md text-xs border transition-colors ${
                                active
                                  ? 'bg-[#1D2438] border-indigo-500/60 text-white'
                                  : 'bg-[#0D1017] border-[#273145] text-slate-400'
                              }`}
                            >
                              {col}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  {/* Charts: PCA & Elbow/Silhouette */}
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-1">
                        PCA 2D Cluster Projection
                      </h3>
                      <p className="text-xs text-slate-400 mb-3 tabular-nums">
                        Explained variance: PC1 {clustering.pcaVariance[0]}% · PC2 {clustering.pcaVariance[1]}%
                      </p>
                      <ScatterPlot2D
                        points={clustering.pcaCoords.map((pt) => ({
                          x: pt.pc1,
                          y: pt.pc2,
                          group: pt.segment,
                          label: pt.label,
                        }))}
                        xLabel="Principal Component 1"
                        yLabel="Principal Component 2"
                        height={310}
                      />
                    </div>

                    <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                      <h3 className="text-sm font-semibold text-white mb-1">
                        Elbow Method & Silhouette Optimization
                      </h3>
                      <p className="text-xs text-slate-400 mb-3">
                        Evaluates K = 2..7 across scaled behavioral dimensions
                      </p>
                      <DualCurveChart data={clustering.elbowSeries} activeK={kClusters} />
                    </div>
                  </div>

                  {/* Segment Profiles Table */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] overflow-hidden">
                    <div className="px-5 py-3.5 border-b border-[#1F2637] text-sm font-semibold text-white">
                      Behavioral Customer Segment Profiles
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs tabular-nums">
                        <thead className="bg-[#0D1017] text-slate-400 border-b border-[#1F2637]">
                          <tr>
                            <th className="px-4 py-3 font-medium">Segment</th>
                            <th className="px-4 py-3 font-medium text-right">Customers</th>
                            <th className="px-4 py-3 font-medium text-right">Share</th>
                            <th className="px-4 py-3 font-medium text-right">Avg Age</th>
                            <th className="px-4 py-3 font-medium text-right">Avg Income</th>
                            <th className="px-4 py-3 font-medium text-right">Avg Spend Score</th>
                            <th className="px-4 py-3 font-medium text-right">Avg Frequency</th>
                            <th className="px-4 py-3 font-medium text-right">Avg Recency</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#171C28]">
                          {clustering.profiles.map((p) => (
                            <tr key={p.clusterId} className="hover:bg-[#151A26]">
                              <td className="px-4 py-3 font-medium text-white whitespace-nowrap">{p.segment}</td>
                              <td className="px-4 py-3 text-right text-slate-200">{p.customers.toLocaleString()}</td>
                              <td className="px-4 py-3 text-right text-slate-300">{p.sharePct}%</td>
                              <td className="px-4 py-3 text-right text-slate-300">
                                {p.avgAge !== null ? p.avgAge.toFixed(1) : '—'}
                              </td>
                              <td className="px-4 py-3 text-right text-slate-200">
                                {p.avgIncome !== null ? `$${Math.round(p.avgIncome).toLocaleString()}` : '—'}
                              </td>
                              <td className="px-4 py-3 text-right text-slate-200">
                                {p.avgSpendingScore !== null ? p.avgSpendingScore.toFixed(1) : '—'}
                              </td>
                              <td className="px-4 py-3 text-right text-slate-300">
                                {p.avgFrequency !== null ? p.avgFrequency.toFixed(1) : '—'}
                              </td>
                              <td className="px-4 py-3 text-right text-slate-300">
                                {p.avgRecency !== null ? `${Math.round(p.avgRecency)} d` : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* TARGETED MARKETING */}
              {activeTab === 'marketing' && (
                <div className="space-y-6">
                  <div className="border-b border-[#1F2637] pb-4">
                    <h1 className="text-2xl font-bold text-white">Targeted Marketing Playbooks</h1>
                    <p className="text-sm text-slate-400 mt-1">
                      Campaign strategies grounded in measured segment behavior, clearly separated from inferred growth tactics.
                    </p>
                  </div>

                  <div className="space-y-4">
                    {playbooks.map((pb) => (
                      <div key={pb.segment} className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                        <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#1B2232] pb-3.5 mb-4">
                          <div>
                            <h3 className="text-base font-semibold text-white">{pb.segment}</h3>
                            <p className="text-xs text-slate-400 mt-0.5">
                              {pb.objective} · {pb.channels}
                            </p>
                          </div>
                          <div className="text-sm font-mono tabular-nums text-slate-200">
                            {pb.customers.toLocaleString()} customers ({pb.sharePct}%)
                          </div>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-sm">
                          <div>
                            <div className="text-xs font-semibold text-slate-300 mb-2">
                              Measured Purchasing Behavior
                            </div>
                            <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                              {pb.measuredBehavior.map((m, i) => (
                                <li key={i}>· {m}</li>
                              ))}
                            </ul>
                          </div>
                          <div>
                            <div className="text-xs font-semibold text-indigo-300 mb-2">
                              Inferred Marketing Opportunities
                            </div>
                            <ul className="space-y-1.5 text-xs text-slate-300 leading-relaxed">
                              {pb.recommendedTactics.map((t, i) => (
                                <li key={i}>· {t}</li>
                              ))}
                            </ul>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* EXPLORER & PREDICTOR */}
              {activeTab === 'explorer' && clustering && (
                <div className="space-y-6">
                  <div className="border-b border-[#1F2637] pb-4">
                    <h1 className="text-2xl font-bold text-white">Customer Explorer & Live Segment Predictor</h1>
                    <p className="text-sm text-slate-400 mt-1">
                      Filter segmented records or classify a new customer using the active scaling & centroid model.
                    </p>
                  </div>

                  {/* Individual Predictor */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
                    <div className="flex items-center gap-2 mb-4">
                      <Sparkles className="h-4 w-4 text-indigo-400" />
                      <h3 className="text-sm font-semibold text-white">Predict New Customer Segment</h3>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                      {clustering.selectedFeatures.map((feat) => (
                        <div key={feat}>
                          <label className="block text-xs text-slate-400 mb-1 truncate" title={feat}>
                            {feat}
                          </label>
                          <input
                            type="number"
                            value={predictorInputs[feat] ?? 0}
                            onChange={(e) =>
                              setPredictorInputs((prev) => ({
                                ...prev,
                                [feat]: Number(e.target.value),
                              }))
                            }
                            className="w-full rounded-lg border border-[#273145] bg-[#0D1017] px-2.5 py-2 text-xs text-white font-mono tabular-nums focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                      ))}
                    </div>

                    <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
                      <button
                        onClick={() => setPredictionResult(predictSingleCustomer(predictorInputs, clustering))}
                        className="rounded-lg bg-[#6366F1] px-4 py-2 text-xs font-medium text-white hover:bg-[#4F46E5] transition-colors"
                      >
                        Predict Customer Segment
                      </button>

                      {predictionResult && (
                        <div className="text-sm text-slate-200">
                          Assigned Segment:{' '}
                          <span className="font-semibold text-white">{predictionResult.segment}</span>{' '}
                          <span className="text-xs text-slate-400 font-mono">
                            (Cluster {predictionResult.clusterId})
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Customer Explorer */}
                  <div className="rounded-xl border border-[#1F2637] bg-[#11141D] overflow-hidden">
                    <div className="p-4 border-b border-[#1F2637] flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-3">
                        <div className="relative">
                          <Search className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                          <input
                            type="text"
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            placeholder="Search Customer ID..."
                            className="rounded-lg border border-[#273145] bg-[#0D1017] pl-8 pr-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                        <select
                          value={segmentFilter}
                          onChange={(e) => setSegmentFilter(e.target.value)}
                          className="rounded-lg border border-[#273145] bg-[#0D1017] px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="ALL">All Segments ({rows.length})</option>
                          {clustering.profiles.map((p) => (
                            <option key={p.segment} value={p.segment}>
                              {p.segment} ({p.customers})
                            </option>
                          ))}
                        </select>
                      </div>

                      <button
                        onClick={() =>
                          downloadCSV(
                            'filtered_customer_segments.csv',
                            filteredExplorerRows.map((x) => x.row),
                            false
                          )
                        }
                        className="rounded-lg border border-[#273145] bg-[#161B26] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-[#1E2536]"
                      >
                        Export Filtered ({filteredExplorerRows.length})
                      </button>
                    </div>

                    <div className="overflow-x-auto max-h-[420px]">
                      <table className="w-full text-left text-xs tabular-nums">
                        <thead className="sticky top-0 bg-[#0D1017] text-slate-400 border-b border-[#1F2637]">
                          <tr>
                            <th className="px-4 py-2.5 font-medium">Segment</th>
                            {headers.map((h) => (
                              <th key={h} className="px-4 py-2.5 font-medium whitespace-nowrap">
                                {h}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#171C28]">
                          {filteredExplorerRows.slice(0, 80).map(({ row, seg }, idx) => (
                            <tr key={idx} className="hover:bg-[#151A26]">
                              <td className="px-4 py-2 font-medium text-indigo-300 whitespace-nowrap">{seg}</td>
                              {headers.map((h) => (
                                <td key={h} className="px-4 py-2 text-slate-200 whitespace-nowrap">
                                  {String(row[h] ?? '—')}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* PYTHON SOURCE & ZIP */}
              {activeTab === 'source' && <ProjectSourceView />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
