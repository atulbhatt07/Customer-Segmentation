import React, { useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderOpen, Terminal } from 'lucide-react';
import projectFiles from '../data/projectManifest.json';

interface ProjectFileEntry {
  path: string;
  content: string;
  size: number;
  isPreview: boolean;
}

const MACOS_COMMANDS = `python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py`;

export const ProjectSourceView: React.FC = () => {
  const files = projectFiles as ProjectFileEntry[];
  const [selectedPath, setSelectedPath] = useState<string>(files[0]?.path ?? 'app.py');
  const [copiedFile, setCopiedFile] = useState<boolean>(false);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];

  const handleCopyCode = async () => {
    if (!activeFile) return;
    await navigator.clipboard.writeText(activeFile.content);
    setCopiedFile(true);
    setTimeout(() => setCopiedFile(false), 1800);
  };

  const handleCopyCmd = async () => {
    await navigator.clipboard.writeText(MACOS_COMMANDS);
    setCopiedCmd(true);
    setTimeout(() => setCopiedCmd(false), 1800);
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h2 className="text-lg font-semibold text-white">Complete Python & Streamlit Codebase</h2>
              <p className="text-sm text-slate-400 mt-1">
                Verified Python 3.11 modular project ({files.length} files) including scikit-learn clustering, Plotly EDA,
                fpdf2 PDF export, and 600-row synthetic sample dataset.
              </p>
            </div>
            <a
              href="/customer-segmentation.zip"
              download="customer-segmentation.zip"
              className="inline-flex items-center gap-2 rounded-lg bg-[#6366F1] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#4F46E5] transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="h-4 w-4" />
              Download Project ZIP
            </a>
          </div>
        </div>

        <div className="rounded-xl border border-[#1F2637] bg-[#11141D] p-5">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
              <Terminal className="h-3.5 w-3.5 text-slate-400" /> macOS Terminal Setup
            </span>
            <button
              onClick={handleCopyCmd}
              className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-white transition-colors"
            >
              {copiedCmd ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              {copiedCmd ? 'Copied' : 'Copy'}
            </button>
          </div>
          <pre className="rounded-lg bg-[#090B10] border border-[#1B2232] p-3 text-[11.5px] leading-relaxed text-slate-300 font-mono overflow-x-auto">
            {MACOS_COMMANDS}
          </pre>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-4 rounded-xl border border-[#1F2637] bg-[#11141D] p-3">
          <div className="flex items-center gap-2 px-2 py-1.5 text-xs font-medium text-slate-400 border-b border-[#1F2637] mb-2">
            <FolderOpen className="h-3.5 w-3.5" />
            <span>customer-segmentation/</span>
          </div>
          <div className="space-y-0.5 max-h-[540px] overflow-y-auto">
            {files.map((file) => {
              const isActive = file.path === activeFile?.path;
              return (
                <button
                  key={file.path}
                  onClick={() => setSelectedPath(file.path)}
                  className={`w-full flex items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs transition-colors ${
                    isActive
                      ? 'bg-[#1B2133] text-white font-medium'
                      : 'text-slate-400 hover:bg-[#161B26] hover:text-slate-200'
                  }`}
                >
                  <span className="flex items-center gap-2 truncate">
                    <FileCode2 className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                    <span className="truncate font-mono text-[11.5px]">{file.path}</span>
                  </span>
                  <span className="font-mono tabular-nums text-[10.5px] text-slate-500 ml-2 shrink-0">
                    {(file.size / 1024).toFixed(1)} KB
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-8 rounded-xl border border-[#1F2637] bg-[#11141D] overflow-hidden">
          <div className="flex items-center justify-between border-b border-[#1F2637] px-4 py-3">
            <div className="flex items-center gap-3 min-w-0">
              <span className="font-mono text-xs text-white truncate">{activeFile?.path}</span>
              {activeFile?.isPreview && (
                <a
                  href="/sample_customers.csv"
                  download="sample_customers.csv"
                  className="text-xs text-indigo-400 hover:text-indigo-300 underline whitespace-nowrap"
                >
                  Download Full CSV
                </a>
              )}
            </div>
            <button
              onClick={handleCopyCode}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#273145] bg-[#161B26] px-2.5 py-1.5 text-xs text-slate-200 hover:bg-[#1E2536] transition-colors shrink-0"
            >
              {copiedFile ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              {copiedFile ? 'Copied' : 'Copy File'}
            </button>
          </div>
          <pre className="p-4 text-[12px] leading-relaxed text-slate-200 font-mono overflow-auto max-h-[540px] bg-[#0B0E15]">
            <code>{activeFile?.content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
};
