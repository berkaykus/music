import { useEffect, useId, useRef, type ReactNode } from "react";

const PATHS = {
  play: "M7 4.5v15l12.5-7.5z",
  pause: "M6.5 4.5h4v15h-4zM13.5 4.5h4v15h-4z",
  start: "M5 5h2.5v14H5zM19 5v14L8.5 12z",
  download: "M11 3h2v9.200l3.300-3.300 1.400 1.400L12 16l-5.700-5.700 1.400-1.400 3.300 3.300zM4 18.5h16v2H4z",
  trash: "M9 3h6l1 2h4v2H4V5h4zM5.5 8.5h13L17.5 21h-11zM9.5 11v7.5h1.5V11zM13 11v7.5h1.5V11z",
  back: "M10.5 5.5 12 7l-4 4h12v2H8l4 4-1.5 1.5L4 12z",
  close: "m6.400 5 5.600 5.600L17.600 5 19 6.400 13.400 12l5.600 5.600-1.400 1.400-5.600-5.600L6.400 19 5 17.600l5.600-5.600L5 6.400z",
};

export function Icon({ name }: { name: keyof typeof PATHS }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={PATHS[name]} fillRule="evenodd" />
    </svg>
  );
}

export interface Option<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
}

/** One choice out of a few, as native radio buttons. */
export function Segmented<T extends string>(props: {
  legend: string;
  name: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
  showLegend?: boolean;
}) {
  return (
    <fieldset className="segmented">
      <legend className={props.showLegend ? "field-label" : "sr-only"}>{props.legend}</legend>
      <div className="segmented-options">
        {props.options.map((o) => (
          <label key={o.value}>
            <input
              type="radio"
              name={props.name}
              value={o.value}
              checked={o.value === props.value}
              disabled={o.disabled}
              onChange={() => props.onChange(o.value)}
            />
            <span>{o.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** Native modal dialog: focus stays inside and returns to the opener on close. */
export function Dialog(props: {
  title: string;
  className?: string;
  /** While true, Escape does not close the dialog. */
  locked?: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const title = useId();
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return (
    <dialog
      ref={ref}
      className={props.className}
      aria-labelledby={title}
      onKeyDown={(e) => {
        if (e.key !== "Escape") return;
        e.stopPropagation(); // a dialog opened from another one closes alone
        e.preventDefault();
        if (!props.locked) props.onClose();
      }}
      onCancel={(e) => {
        if (e.target !== e.currentTarget) return;
        e.preventDefault();
        if (!props.locked) props.onClose();
      }}
    >
      <h2 id={title}>{props.title}</h2>
      {props.children}
    </dialog>
  );
}
