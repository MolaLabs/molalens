import { affectedColumns, RowPreview } from "./records";
import {
  useId,
  useImperativeHandle,
  useRef,
  type Ref,
  useState,
  type ComponentType,
} from "react";
import {
  Facts,
  Header,
  Tabs,
  fmt,
  list,
  num,
  obj,
  scope,
  size,
  str,
  title,
  type Data,
  type PanelProps,
  type ViewerProps,
  type ViewerState,
} from "./core";
import { Classes, Columns, DatasetView } from "./data";
import { ExportDialog } from "./export";
import { Checks, Graph, ModelView, nonfinite } from "./model";
import { validateReport, type Report } from "./schema";

export function FileInspector({
  file,
  onFile,
}: {
  file: Data;
  onFile?: ViewerProps["onFile"];
}) {
  return (
    <div className="lv-card">
      <h2>{fmt(file.path)}</h2>
      <Facts
        items={{
          Format: file.format,
          Size: file.size_bytes == null ? undefined : size(file.size_bytes),
          Checksum: file.hash,
          ...obj(file.stats),
        }}
      />
      {onFile && (
        <button
          className="lv-link"
          onClick={() => onFile(str(file.path), obj(file.locator))}
        >
          Open in Files →
        </button>
      )}
    </div>
  );
}
function FieldPicker({
  name,
  value,
  choices,
  onChange,
  input,
}: {
  name: string;
  value: string;
  choices: string[];
  onChange: (value: string) => void;
  input?: Ref<HTMLInputElement>;
}) {
  const id = useId();
  const [open, setOpen] = useState(false),
    [search, setSearch] = useState(""),
    [cursor, setCursor] = useState(-1);
  const items = choices
    .filter((s) => s.toLowerCase().includes(search.toLowerCase()))
    .slice(0, 100);
  function choose(value: string) {
    onChange(value);
    setOpen(false);
    setSearch("");
    setCursor(-1);
  }
  return (
    <div
      className="lv-combo"
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) {
          setOpen(false);
          setSearch("");
          setCursor(-1);
        }
      }}
    >
      <input
        aria-label={name}
        ref={input}
        value={value}
        role="combobox"
        aria-controls={id}
        aria-expanded={open}
        aria-autocomplete="list"
        aria-activedescendant={cursor >= 0 ? id + "-" + cursor : undefined}
        placeholder={choices.length ? "Select column" : "Enter a column"}
        onFocus={(e) => {
          e.target.select();
          setOpen(true);
        }}
        onClick={() => setOpen(true)}
        onChange={(e) => {
          onChange(e.target.value);
          setSearch(e.target.value);
          setCursor(-1);
          setOpen(true);
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            setOpen(false);
          }
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            setOpen(true);
            const next = Math.max(
              -1,
              Math.min(
                items.length - 1,
                cursor + (e.key === "ArrowDown" ? 1 : -1),
              ),
            );
            setCursor(next);
            requestAnimationFrame(() =>
              document
                .getElementById(id + "-" + next)
                ?.scrollIntoView({ block: "nearest" }),
            );
          }
          if (open && e.key === "Enter") {
            e.preventDefault();
            choose(items[cursor] ?? value);
          }
        }}
      />
      <button
        type="button"
        aria-label={value ? "Clear " + name : "Choose " + name}
        onClick={() => (value ? choose("") : setOpen(!open))}
      >
        {value ? "×" : "⌄"}
      </button>
      {open && items.length > 0 && (
        <div role="listbox" id={id}>
          {items.map((s, i) => (
            <button
              type="button"
              id={id + "-" + i}
              key={s}
              role="option"
              aria-selected={cursor === i || (cursor < 0 && s === value)}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => choose(s)}
            >
              {s}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
type SplitPicker = { open: () => void };
function Spec({
  report,
  onConfirm,
  splitPicker,
}: PanelProps & { splitPicker?: Ref<SplitPicker> }) {
  const splitInput = useRef<HTMLInputElement>(null);
  useImperativeHandle(splitPicker, () => ({
    open: () => {
      setEdit(true);
      requestAnimationFrame(() => splitInput.current?.focus());
    },
  }));
  const names: Record<string, string> = {
    label: "Label column",
    split: "Split column",
    id: "ID column",
    licence: "Licence",
  };
  const columns = [
    ...new Set(
      [
        ...list(report.structure.fields),
        ...list(report.spec.fields),
        ...list(obj(report.spec.inferred).fields),
      ]
        .map((field) => str(field.name))
        .filter(Boolean),
    ),
  ];

  const { spec, kind } = report;
  const inferred = obj(spec.inferred),
    confirmed = obj(spec.confirmed),
    declared = obj(spec.declared);
  const [edit, setEdit] = useState(false),
    [values, setValues] = useState<Data>({});
  const fields =
    kind === "dataset"
      ? ["label", "split", "id", "licence"]
      : ["task", "input_modality", "output_modality"];
  const data = Object.fromEntries(
    Object.entries({ ...inferred, ...declared, ...confirmed }).filter(
      ([k, v]) => v != null && !["fields", "classes"].includes(k),
    ),
  );
  const controls = Object.fromEntries(
    Object.entries(data).filter(([k]) => fields.includes(k)),
  );
  const editable = Object.keys(controls).length > 0;
  const hasData = Object.keys(data).length > 0;
  if (kind === "dataset") {
    const effective = (k: string) => str(values[k] ?? data[k]);
    const changed = fields.some((k) => effective(k) !== str(data[k]));
    const valid = fields.every(
      (k) =>
        !effective(k) ||
        (!!effective(k).trim() &&
          effective(k).length <= 1024 &&
          !effective(k).includes("\0")),
    );
    return (
      <section className="lv-card">
        <div className="lv-tools">
          <h2>Column roles</h2>
          {onConfirm && !edit && (
            <button
              onClick={() => {
                setValues({});
                setEdit(true);
              }}
            >
              Edit
            </button>
          )}
        </div>
        {edit ? (
          <>
            <div className="lv-roles">
              {fields.map((k) => (
                <div key={k}>
                  <span>{names[k]}</span>
                  {k === "licence" ? (
                    <input
                      aria-label={names[k]}
                      placeholder="Enter licence"
                      value={effective(k)}
                      onChange={(e) =>
                        setValues({ ...values, [k]: e.target.value })
                      }
                    />
                  ) : (
                    <FieldPicker
                      input={k === "split" ? splitInput : undefined}
                      name={names[k]}
                      value={effective(k)}
                      choices={columns}
                      onChange={(v) => setValues({ ...values, [k]: v })}
                    />
                  )}
                </div>
              ))}
            </div>
            <div className="lv-actions">
              <button
                onClick={() => {
                  setValues({});
                  setEdit(false);
                }}
              >
                Cancel
              </button>
              <button
                className="lv-primary"
                disabled={!valid || !changed}
                onClick={() => {
                  onConfirm?.({ ...confirmed, ...controls, ...values });
                  setEdit(false);
                  setValues({});
                }}
              >
                Save roles
              </button>
            </div>
          </>
        ) : (
          <Facts
            items={Object.fromEntries(
              fields.map((k) => [
                names[k],
                str(data[k]) || (k === "licence" ? "Not set" : "Unassigned"),
              ]),
            )}
          />
        )}
        <details>
          <summary>All fields</summary>
          <Facts items={spec} />
        </details>
      </section>
    );
  }

  return (
    <div className="lv-card">
      <div className="lv-tools">
        <h2>Interface</h2>
        {onConfirm && (
          <>
            <button
              onClick={() => {
                setValues({});
                setEdit(!edit);
              }}
            >
              {edit ? "Cancel" : "Change"}
            </button>
            <button
              disabled={!editable && !Object.keys(values).length}
              onClick={() => {
                onConfirm({ ...confirmed, ...controls, ...values });
                setEdit(false);
              }}
            >
              Confirm
            </button>
          </>
        )}
      </div>
      {edit ? (
        <>
          {fields.map((k) => (
            <label key={k} className="lv-spec-field">
              {names[k] ?? k}
              <input
                ref={k === "split" ? splitInput : undefined}
                value={str(values[k] ?? data[k])}
                onChange={(e) => setValues({ ...values, [k]: e.target.value })}
              />
            </label>
          ))}
        </>
      ) : !hasData ? (
        <p>
          No declared input or output.{" "}
          {onConfirm ? "Use Change to add details." : ""}
        </p>
      ) : (
        <Facts
          items={Object.fromEntries(
            Object.entries(data).map(([k, v]) => [
              k +
                (k in confirmed
                  ? " · confirmed"
                  : k in declared
                    ? " · declared"
                    : " · inferred"),
              v,
            ]),
          )}
        />
      )}
      <details>
        <summary>All fields</summary>
        <Facts items={spec} />
      </details>
    </div>
  );
}
function ReportChecks({
  state,
  report,
  update,
  page,
  chooseSplit,
  shownCoverage,
}: PanelProps & { chooseSplit?: () => void; shownCoverage?:Data }) {
  const noSplit =
    report.kind === "dataset" &&
    !report.spec.split &&
    !Object.keys(obj(report.stats.splits)).length &&
    !report.modalities.includes("image");
  const splitMissing = (check: Data) =>
    noSplit && check.name === "split leakage" && check.status === "unknown";
  const samples = tabsFor(report).includes("Samples") ? "Samples" : "Rows";
  const affected = new Set(
    report.previews.flatMap((row) =>
      Array.isArray(row.issues) ? row.issues : [],
    ),
  );
  return (
    <Checks
      shownCoverage={shownCoverage}
      checks={report.checks.map((check) =>
        splitMissing(check)
          ? {
              ...check,
              unavailable: true,
              message: "No split recorded.",
            }
          : { ...check, affected: affectedColumns(report, str(check.name)) },
      )}
      action={(check) => {
        if (splitMissing(check) && chooseSplit)
          return { label: "Choose split column →", run: chooseSplit };
        const name = str(check.name);
        if (report.kind === "model") {
          if (name !== "Weights are finite") return;
          const bad = check.status === "fail";
          const layers = list(report.structure.layers);
          if (!layers.length) return;
          const layer =
            (bad ? layers.find(nonfinite) : layers.find((l) => l.reason)) ??
            layers[0];
          const showBad = bad && nonfinite(layer);
          return {
            label: showBad ? "Show affected tensors →" : "Inspect tensors →",
            run: () =>
              update({
                tab: "Layers",
                field: str(layer.name),
                query: {},
                layers: { nonfinite: showBad, grouped: false },
              }),
          };
        }
        if (!affected.has(name) && (!page || num(check.count) <= 0)) return;
        if (name === "split leakage" && report.modalities.includes("image"))
          return {
            label: "Compare splits →",
            run: () =>
              update({
                tab: samples,
                leakage: { query: { sort: "path" } },
              }),
          };
        return {
          label: samples === "Rows" ? "Preview →" : "Show examples →",
          run: () =>
            update({
              tab: samples,
              query: { issue: name },
              issueField:
                affectedColumns(report, name).length === 1
                  ? affectedColumns(report, name)[0]
                  : undefined,
              rowFields: { ...state.rowFields, closed: false },
              scroll: 0,
              selection: undefined,
            }),
        };
      }}
    />
  );
}

function classCount(r: Report) {
  const count =
    obj(r.spec.measured).class_count ??
    (list(r.stats.classes).length || undefined);
  const label =
    obj(r.spec.confirmed).label ??
    r.spec.label ??
    obj(r.spec.declared).label ??
    obj(r.spec.inferred).label;
  return count === 0 && !label && !r.modalities.includes("image")
    ? "Not declared"
    : count;
}

function Overview(props: PanelProps) {
  const splitPicker = useRef<SplitPicker>(null);
  const { report: r, update } = props;
  const image = r.modalities.includes("image");
  const cover = Object.fromEntries(
    Object.entries(r.coverage).map(([k, v]) => {
      const c = obj(v);
      if (c.unit === "bytes" && c.processed != null)
        return [
          k === "identify" ? "File identification" : k,
          [
            fmt(c.processed) + " B read",
            c.total != null ? fmt(c.total) + " B file" : "",
            c.complete === false ? "partial" : "",
          ]
            .filter(Boolean)
            .join(" · "),
        ];
      if (k === "sample" && c.method === "all records" && c.processed != null)
        return [
          "Rows scanned",
          fmt(c.processed) + (c.total == null ? "" : " of " + fmt(c.total)),
        ];
      const detail = [
        c.processed == null
          ? ""
          : fmt(c.processed) + (c.total == null ? "" : " of " + fmt(c.total)),
        str(c.unit),
        str(c.method),
        c.seed == null || c.method === "all records"
          ? ""
          : "seed " + fmt(c.seed),
        c.complete === false ? "partial" : "",
      ]
        .filter(Boolean)
        .join(" · ");
      return [k, detail || fmt(v)];
    }),
  );
  const classes = list(r.stats.classes),
    max = classes.reduce((n, c) => Math.max(n, numImages(c)), 1);
  function numImages(c: Data) {
    return typeof c.images === "number" ? c.images : 0;
  }
  return (
    <>
      {(r.kind === "model" || !props.tab) && (
        <div className="lv-meta">
          {Object.entries(
            r.kind === "model"
              ? {
                  Format: r.structure.format,
                  Tensors: r.stats.tensors,
                  Parameters: r.stats.params,
                }
              : {
                  Rows: r.structure.rows,
                  Columns: list(r.structure.fields).length || undefined,
                  Classes: classCount(r),
                },
          )
            .filter(([, v]) => v != null)
            .map(([k, v]) => (
              <div key={k}>
                <small>{k}</small>
                {fmt(v)}
              </div>
            ))}
        </div>
      )}
      {r.kind === "dataset" && !image && !r.modalities.includes("text") && (
        <RowPreview {...props} />
      )}
      <div className="lv-duo">
        <div>
          <ReportChecks
            {...props}
            shownCoverage={props.tab && r.kind==="dataset" ? obj(r.coverage.sample) : undefined}
            chooseSplit={
              props.onConfirm ? () => splitPicker.current?.open() : undefined
            }
          />
        </div>
        <div>
          <Spec {...props} splitPicker={splitPicker} />
          <details className="lv-card">
            <summary>Scan details</summary>
            <Facts items={cover} />
          </details>
          {!!classes.length && (
            <div className="lv-card">
              <div className="lv-tools">
                <h2>
                  {r.modalities.includes("image")
                    ? "Images per class"
                    : "Label balance"}
                </h2>
                <button
                  className="lv-link"
                  onClick={() => update({ tab: image ? "Classes" : "Columns" })}
                >
                  Explore →
                </button>
              </div>
              {classes.slice(0, 8).map((c) => (
                <button
                  key={str(c.name)}
                  className="lv-tools lv-class"
                  onClick={() =>
                    update({
                      tab: image ? "Samples" : "Rows",
                      query: { label: str(c.name) },
                      scroll: 0,
                      selection: undefined,
                    })
                  }
                >
                  <span>{fmt(c.name)}</span>
                  <progress max={max} value={numImages(c)} />
                  {fmt(c.images)}
                </button>
              ))}
            </div>
          )}
          {Object.keys(obj(r.stats.splits)).length > 0 && (
            <div className="lv-card">
              <h2>Splits</h2>
              <Facts items={obj(r.stats.splits)} />
            </div>
          )}
        </div>
      </div>
    </>
  );
}

const plugins = new Map<string, ComponentType<PanelProps>>();
export function registerViewer(
  modality: string,
  component: ComponentType<PanelProps>,
) {
  plugins.set(modality, component);
  return () => plugins.delete(modality);
}
export function tabsFor(r: Report) {
  const model = r.kind === "model",
    images = r.modalities.includes("image"),
    text = r.modalities.includes("text");
  const graph = list(r.structure.nodes).length > 0;
  return [
    ...(model
      ? ["Layers", ...(graph ? ["Graph"] : [])]
      : images
        ? ["Samples", "Classes"]
        : text
          ? ["Samples", "Columns"]
          : ["Columns", "Rows"]),
    "Checks",
    "Spec",
  ];
}
export function LensViewer(props: ViewerProps) {
  const r = validateReport(props.report);
  const [state, set] = useState<ViewerState>(props.initialState ?? {}),
    [review, showReview] = useState(false);
  const tabs = tabsFor(r),
    controlled = !!props.tab;
  const samples = tabs.includes("Samples") ? "Samples" : "Rows";
  const explore = tabs.includes("Layers")
    ? "Layers"
    : tabs.includes("Classes")
      ? "Classes"
      : "Columns";
  const outer = (t: string) =>
    t === samples
      ? "Preview"
      : ["Overview", "Checks", "Spec"].includes(t)
        ? "Overview"
        : "Explore";
  const fallback =
    props.tab === "Explore"
      ? explore
      : props.tab === "Preview"
        ? samples
        : props.tab || tabs[0];
  const active =
    state.tab &&
    (controlled ? outer(state.tab) === props.tab : tabs.includes(state.tab))
      ? state.tab
      : fallback;
  function update(patch: ViewerState) {
    const next = { ...state, ...patch };
    if (patch.query) {
      next.leakage = undefined;
      next.zoom = 1;
    }
    set(next);
    props.onStateChange?.(next);
    if (patch.tab)
      props.onTabChange?.(controlled ? outer(patch.tab) : patch.tab);
  }
  const panel = { ...props, report: r, state, update };
  const measured = [r.coverage.sample, r.coverage.scan].some(
    (part) => obj(part).complete === true,
  );
  const warnings = r.warnings.filter((w) => {
    if (measured && w.startsWith("Partial folder inspection.")) return false;
    return (
      active !== "Layers" ||
      !r.structure.safe_mode ||
      !w.startsWith("Safe mode.")
    );
  });
  if (
    obj(r.spec.confirmed).label != null &&
    obj(r.spec.confirmed).label !== r.spec.label
  ) {
    warnings.unshift(
      "Class counts and filters describe the original label " +
        (str(r.spec.label) || "selection") +
        ". Compatibility uses the confirmed label.",
    );
  }
  if (
    obj(r.spec.confirmed).split != null &&
    obj(r.spec.confirmed).split !== r.spec.split
  ) {
    warnings.unshift(
      "Split counts and leakage describe the original split. Reinspect with the new split to measure them.",
    );
  }
  const Plugin = plugins.get(r.modalities.find((m) => plugins.has(m)) ?? "");
  const meta =
    r.kind === "model"
      ? {
          Model: r.structure.format,
          Params: r.stats.params,
          Tensors: r.stats.tensors,
          Task:
            obj(r.spec.confirmed).task ??
            obj(r.spec.declared).task ??
            obj(r.spec.inferred).task,
        }
      : {
          Kind: r.modalities.join(" · "),
          Rows: r.structure.rows,
          Columns: list(r.structure.fields).length || undefined,
          Label:
            obj(r.spec.confirmed).label ??
            r.spec.label ??
            obj(r.spec.inferred).label,
          Classes: classCount(r),
        };
  const sample=obj(r.coverage.sample)
  const overview=active==="Overview" && r.kind==="dataset"
  const scan=overview && sample.method==="all records" && sample.processed!=null && sample.processed===sample.total && sample.complete!==false ? fmt(sample.processed)+(sample.processed===1?" row scanned":" rows scanned") : scope(r)
  const classes=overview ? classCount(r) : undefined
  const exportButton = props.hideExport ? null : props.renderExport ? props.renderExport(() => showReview(true)) : (
    <button onClick={() => showReview(true)}>Export report</button>
  );
  return (
    <div className="lens-viewer">
      {!controlled && (
        <Header
          name={title(r)}
          items={{
            ...meta,
            Files:
              typeof r.structure.files === "number"
                ? r.structure.files
                : undefined,
            Size:
              r.source.size_bytes == null
                ? undefined
                : size(r.source.size_bytes),
          }}
        >
          {exportButton}
        </Header>
      )}
      <div className="lv-tools">
        {!controlled ? (
          <Tabs tabs={tabs} active={active} change={(tab) => update({ tab })} />
        ) : props.tab === "Explore" && tabs.includes("Graph") ? (
          <Tabs
            tabs={["Layers", "Graph"]}
            active={active}
            change={(tab) => update({ tab })}
          />
        ) : (
          <div className="lv-scan">
            <span>{scan}{typeof classes==="number" && " · Classes "+fmt(classes)}</span>
            {overview && props.overviewActions}
          </div>
        )}
        {controlled && exportButton}
      </div>
      {warnings.length > 0 && (
        <div className="lv-notice">
          {warnings.slice(0, 3).map((w, i) => (
            <p key={i}>{w}</p>
          ))}
          {warnings.length > 3 && (
            <details>
              <summary>{warnings.length - 3} more warnings</summary>
              {warnings.slice(3).map((w, i) => (
                <p key={i}>{w}</p>
              ))}
            </details>
          )}
        </div>
      )}
      {active === "Checks" ? (
        <ReportChecks {...panel} />
      ) : active === "Spec" ? (
        <Spec {...panel} />
      ) : active === "Overview" ? (
        <Overview {...panel} />
      ) : Plugin ? (
        <Plugin {...panel} />
      ) : active === "Graph" ? (
        <Graph report={r} />
      ) : active === "Layers" ? (
        <ModelView {...panel} />
      ) : active === "Columns" ? (
        <Columns {...panel} />
      ) : active === "Classes" ? (
        <Classes {...panel} />
      ) : (
        <DatasetView {...panel} />
      )}
      {review && (
        <ExportDialog
          report={r}
          state={{ ...state, tab: active }}
          close={() => showReview(false)}
        />
      )}
    </div>
  );
}
