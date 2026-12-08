import { useEffect, useState } from 'react';
import { AlertTriangle, Check, ChevronDown, ChevronRight, Folder, Loader2, X } from 'lucide-react';

/** An earlier task of the capture whose masks are on disk. */
export interface MaskSource {
  outputId: string;
  /** Its masks folder: <output dir>/ma_masks/<task id>/<dataset name>. */
  dir: string;
  /** How many of the selected sequences have masks there. */
  done: number;
  total: number;
}

/** One sequence of the /api/masks/check response. */
interface SeqCheck {
  name: string;
  found: boolean;
  missing: string[];
  cameras: number;
  people: number;
  frames: number;
  size: [number, number] | null;
  maxValue: number | null;
}
interface CheckResult { dir: string; exists: boolean; sequences: SeqCheck[] }

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  useMasks: boolean;
  onUseMasksChange: (on: boolean) => void;
  masksDir: string;
  onMasksDirChange: (dir: string) => void;
  /** Sequences and cameras of the task: what the folder has to hold. */
  seqNames: string[];
  cameras: string[];
  sources: MaskSource[];
  /** A cluster run reads the folder on the cluster, which this machine may not see. */
  clusterRun: boolean;
  /** Take these cameras out of the task (they have no masks in any sequence). */
  onDropCameras: (cameras: string[]) => void;
}

const CHECK_DEBOUNCE_MS = 400;

/**
 * "Advanced settings" of the new-task form, at the end of Run details.
 * One setting so far: read masks made earlier (ma_2d.ma_masks_dir) in place of
 * running the mask step. Shows the folder layout ma_2d accepts and checks the
 * typed folder against the task's sequences and cameras.
 */
export function AdvancedSettings({
  open, onOpenChange, useMasks, onUseMasksChange, masksDir, onMasksDirChange,
  seqNames, cameras, sources, clusterRun, onDropCameras,
}: Props) {
  const [check, setCheck] = useState<CheckResult | null>(null);
  const [checking, setChecking] = useState(false);
  const dir = masksDir.trim();
  const seqKey = seqNames.join('\n');
  const camKey = cameras.join('\n');

  useEffect(() => {
    if (!useMasks || !dir || seqNames.length === 0) { setCheck(null); setChecking(false); return; }
    const controller = new AbortController();
    setChecking(true);
    const timer = window.setTimeout(async () => {
      try {
        const res = await fetch('/api/masks/check', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dir, seqNames, cameras }),
          signal: controller.signal,
        });
        const data = res.ok ? await res.json() : null;
        if (!controller.signal.aborted) { setCheck(data); setChecking(false); }
      } catch (err: any) {
        if (err?.name !== 'AbortError') { setCheck(null); setChecking(false); }
      }
    }, CHECK_DEBOUNCE_MS);
    return () => { window.clearTimeout(timer); controller.abort(); };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [useMasks, dir, seqKey, camKey]);

  return (
    // A plain text toggle in the column of the fields above (the empty rail is the label column).
    <div className="flex items-start gap-4">
      <div className="w-32 flex-shrink-0" />
      <div className="flex-1 min-w-0">
      <button
        type="button"
        onClick={() => onOpenChange(!open)}
        aria-expanded={open}
        className="inline-flex items-center gap-1 text-xs text-foreground-muted hover:text-foreground transition-colors"
      >
        {open ? <ChevronDown className="w-3.5 h-3.5 text-foreground-faint" /> : <ChevronRight className="w-3.5 h-3.5 text-foreground-faint" />}
        Advanced settings
        {useMasks && (
          <span className="ml-1.5 px-1.5 py-0.5 rounded bg-primary-muted border border-primary/40 text-primary text-[10px]">
            existing masks
          </span>
        )}
      </button>
      {open && (
        <div className="mt-2.5 pl-3 border-l border-border-subtle space-y-3">
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={useMasks}
              onChange={(e) => onUseMasksChange(e.target.checked)}
              className="mt-0.5 w-3 h-3 accent-primary"
            />
            <span className="min-w-0">
              <span className="block text-foreground-muted text-xs">Use existing masks</span>
              <span className="block text-foreground-faint text-[11px] leading-snug mt-0.5">
                Skips the mask step and reads masks you already have: from an earlier task, or made
                with another tool.
              </span>
            </span>
          </label>

          {useMasks && (
            <div className="pl-5 space-y-3">
              <div className="space-y-1.5">
                <label htmlFor="existing-masks-dir" className="block text-foreground-subtle text-[10px] uppercase tracking-wider font-medium">
                  Masks folder
                </label>
                <div className="relative">
                  <input
                    id="existing-masks-dir"
                    type="text"
                    value={masksDir}
                    onChange={(e) => onMasksDirChange(e.target.value)}
                    placeholder="/full/path/to/the/folder that holds one folder per sequence"
                    spellCheck={false}
                    className="w-full bg-surface-2 border border-border rounded-md px-3 py-2 pr-9 text-foreground text-sm focus:outline-none focus:border-primary/60 focus:ring-2 focus:ring-primary/20 transition-colors placeholder:text-foreground-faint"
                  />
                  <Folder className="absolute right-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-foreground-subtle pointer-events-none" />
                </div>
                {clusterRun && (
                  <p className="text-foreground-faint text-[11px] leading-snug">
                    Cluster task: the cluster must be able to read this folder. Type its path as this machine sees it or as the cluster sees it.
                  </p>
                )}
                {sources.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-foreground-faint text-[11px]">Masks of an earlier task:</span>
                    {sources.slice(0, 8).map((s) => (
                      <button
                        key={s.outputId}
                        type="button"
                        onClick={() => onMasksDirChange(s.dir)}
                        title={s.dir}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border transition-colors ${
                          dir === s.dir
                            ? 'bg-primary-muted-strong border-primary/55 text-primary'
                            : 'bg-surface-2 border-border text-foreground-muted hover:border-border-strong hover:text-foreground'
                        }`}
                      >
                        <span className="font-mono">{s.outputId}</span>
                        <span className="opacity-60">·</span>
                        <span className="tabular-nums">{s.done}/{s.total} sequences</span>
                      </button>
                    ))}
                  </div>
                )}
                <div aria-live="polite">
                  <CheckStatus
                    dir={dir} checking={checking} check={check}
                    noSequences={seqNames.length === 0} clusterRun={clusterRun} onDropCameras={onDropCameras}
                  />
                </div>
              </div>

              <LayoutGuide root={dir} seqNames={seqNames} cameras={cameras} />
            </div>
          )}
        </div>
      )}
      </div>
    </div>
  );
}

function CheckStatus({ dir, checking, check, noSequences, clusterRun, onDropCameras }: {
  dir: string; checking: boolean; check: CheckResult | null; noSequences: boolean; clusterRun: boolean;
  onDropCameras: (cameras: string[]) => void;
}) {
  if (!dir) return <p className="text-foreground-faint text-[11px]">Type the folder, or pick an earlier task, and it is checked here.</p>;
  if (noSequences) return <p className="text-foreground-faint text-[11px]">Select sequences above and the folder is checked against them.</p>;
  if (checking) {
    return (
      <div className="inline-flex items-center gap-1.5 text-[11px] text-foreground-muted">
        <Loader2 className="w-3 h-3 animate-spin" aria-hidden />
        Checking the folder…
      </div>
    );
  }
  if (!check) return <p className="text-foreground-faint text-[11px]">The folder could not be checked.</p>;

  const bad = 'inline-flex items-start gap-1.5 px-2 py-0.5 rounded-md bg-status-failed-bg ring-1 ring-inset ring-status-failed/30 text-status-failed text-[11px] max-w-full';
  if (!check.exists) {
    return (
      <div className="space-y-1">
        <div className={bad}>
          <X className="w-3 h-3 flex-shrink-0 mt-0.5" aria-hidden />
          <span className="break-all">Folder not found on this machine: {check.dir}</span>
        </div>
        {clusterRun && (
          <p className="text-foreground-faint text-[11px]">
            A cluster run reads the folder on the cluster. If it exists only there, this message is expected.
          </p>
        )}
      </div>
    );
  }

  const total = check.sequences.length;
  // A camera with no masks in any sequence is named once, not once per sequence.
  const found = check.sequences.filter((s) => s.found);
  const noMasksAnywhere = found.length > 0
    ? found[0].missing.filter((c) => found.every((s) => s.missing.includes(c)))
    : [];
  const problems = check.sequences.filter(
    (s) => !s.found || s.cameras === 0 || s.missing.some((c) => !noMasksAnywhere.includes(c)),
  );
  const ready = check.sequences.filter((s) => !problems.includes(s));
  const lowValue = check.sequences.find((s) => s.maxValue !== null && s.maxValue > 0 && s.maxValue < 255);
  const span = (values: number[]) => {
    const lo = Math.min(...values), hi = Math.max(...values);
    return lo === hi ? `${lo}` : `${lo} to ${hi}`;
  };
  const few = (names: string[]) => `${names.slice(0, 6).join(', ')}${names.length > 6 ? ` and ${names.length - 6} more` : ''}`;
  const size = ready.find((s) => s.size)?.size;

  return (
    <div className="space-y-1.5">
      {problems.length === 0 && noMasksAnywhere.length === 0 && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-status-completed-bg ring-1 ring-inset ring-status-completed/30 text-status-completed text-[11px]">
            <Check className="w-3 h-3" aria-hidden />
            Masks found for {total === 1 ? 'the sequence' : `all ${total} sequences`}
          </div>
          <span className="text-foreground-faint text-[11px]">
            {span(ready.map((s) => s.cameras))} cameras · {span(ready.map((s) => s.people))} people
            {size ? ` · ${size[0]} x ${size[1]} px` : ''}
          </span>
        </div>
      )}
      {noMasksAnywhere.length > 0 && (
        <div className="space-y-1">
          <div className={bad}>
            <X className="w-3 h-3 flex-shrink-0 mt-0.5" aria-hidden />
            <span>
              No masks for camera{noMasksAnywhere.length === 1 ? '' : 's'} {few(noMasksAnywhere)}.
              The task fails at 2D Landmarks for a camera without masks.
            </span>
          </div>
          <div>
            <button
              type="button"
              onClick={() => onDropCameras(noMasksAnywhere)}
              className="px-2.5 py-1 text-[11px] rounded border border-border text-foreground-muted hover:text-foreground hover:border-border-strong transition-colors"
            >
              Run without {noMasksAnywhere.length === 1 ? 'this camera' : `these ${noMasksAnywhere.length} cameras`}
            </button>
          </div>
        </div>
      )}
      {problems.length > 0 && (
        <div className="space-y-1">
          <div className={bad}>
            <X className="w-3 h-3 flex-shrink-0 mt-0.5" aria-hidden />
            <span>Masks are missing for {problems.length} of {total} sequence{total === 1 ? '' : 's'}</span>
          </div>
          <ul className="text-[11px] text-foreground-muted space-y-0.5">
            {problems.slice(0, 6).map((s) => {
              const missing = s.missing.filter((c) => !noMasksAnywhere.includes(c));
              return (
                <li key={s.name} className="break-all">
                  <span className="font-mono text-foreground">{s.name}</span>
                  {': '}
                  {!s.found ? 'no folder with this name' : missing.length > 0 ? `no masks for ${few(missing)}` : 'no camera folders with masks'}
                </li>
              );
            })}
            {problems.length > 6 && <li>and {problems.length - 6} more</li>}
          </ul>
        </div>
      )}
      {lowValue && (
        <div className="flex items-start gap-1.5 text-yellow-400 text-[11px]">
          <AlertTriangle className="w-3 h-3 flex-shrink-0 mt-0.5" aria-hidden />
          <span>
            A mask of <span className="font-mono">{lowValue.name}</span> has {lowValue.maxValue} as its
            brightest value. A person must be 255 (white), otherwise the mask is read as almost empty.
          </span>
        </div>
      )}
    </div>
  );
}

/** The folder layout ma_2d reads, drawn with the task's own sequence and camera names. */
function LayoutGuide({ root, seqNames, cameras }: { root: string; seqNames: string[]; cameras: string[] }) {
  const seq = seqNames[0] ?? '<sequence>';
  const cam1 = cameras[0] ?? '<camera>';
  const cam2 = cameras[1] ?? '<another camera>';
  const lines: [string, string][] = [
    [`${root.replace(/\/+$/, '') || '<masks folder>'}/`, 'the folder you give above'],
    [`├─ ${seq}/`, 'one folder per sequence, named as in Seq Names'],
    [`│  ├─ ${cam1}/`, 'one folder per camera, named as in Cameras'],
    ['│  │  └─ masks/', 'one zip or the PNG files, see below'],
    [`│  └─ ${cam2}/`, ''],
    ['│     └─ masks/', ''],
    [`└─ ${seqNames[1] ?? '<next sequence>'}/`, ''],
  ];
  const masksFolder: [string, string][] = [
    ['Either one zip', 'masks/\n└─ masks.zip'],
    ['Or the PNG files', 'masks/\n├─ mask_0000_01.png\n├─ mask_0000_02.png\n└─ mask_0001_01.png'],
  ];
  return (
    <div className="rounded-md border border-border-subtle bg-surface-2/40 p-3 space-y-2.5 text-[11px] text-foreground-muted leading-relaxed">
      <div className="text-foreground-faint uppercase tracking-[0.14em] text-[10px]">How the folder has to look</div>
      <div className="overflow-x-auto">
        <div className="min-w-max space-y-px">
          {lines.map(([path, note], i) => (
            <div key={i} className="flex items-baseline gap-4">
              <span className="font-mono text-foreground-subtle whitespace-pre text-[10.5px]">{path}</span>
              {note && <span className="text-foreground-faint whitespace-nowrap">{note}</span>}
            </div>
          ))}
        </div>
      </div>
      <div>
        Each <span className="font-mono">masks/</span> folder holds one of the two:
        <div className="mt-1 flex flex-wrap gap-x-12 gap-y-2">
          {masksFolder.map(([label, tree]) => (
            <div key={label}>
              <div className="text-foreground">{label}</div>
              <pre className="font-mono text-foreground-subtle text-[10.5px] leading-relaxed">{tree}</pre>
            </div>
          ))}
        </div>
      </div>
      <ul className="space-y-1 list-disc pl-4">
        <li>
          <span className="text-foreground">File name:</span>{' '}
          <span className="font-mono">mask_&lt;frame&gt;_&lt;person&gt;.png</span>. Frames start at{' '}
          <span className="font-mono">0000</span> (the task's first frame), people at{' '}
          <span className="font-mono">01</span>.
        </li>
        <li>
          <span className="text-foreground">Picture:</span> one grey PNG per person and frame, as wide and high as
          the camera image. The person is 255 (white), the background is 0 (black).
        </li>
        <li>
          <span className="text-foreground">Same person, same number</span> in every camera and every frame.
        </li>
        <li>
          <span className="text-foreground">Zip:</span> <span className="font-mono">masks.zip</span> holds the PNG
          files directly, with no folder inside it.
        </li>
        <li>A frame with no file for a person is read as: this person is not visible there.</li>
      </ul>
      <p className="text-foreground-faint">
        The mask step writes this same layout, so the masks of an earlier task work as they are. Their folder
        is <span className="font-mono">&lt;output dir&gt;/ma_masks/&lt;task id&gt;/&lt;dataset name&gt;</span>.
      </p>
    </div>
  );
}
