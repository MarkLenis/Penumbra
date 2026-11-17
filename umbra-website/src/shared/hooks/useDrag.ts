import { useCallback, useRef } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

export interface DragPoint {
  /** position inside the track element, 0..1 on each axis (clamped) */
  fx: number;
  fy: number;
  /** movement since the drag started, in CSS pixels */
  dx: number;
  dy: number;
}

interface Options {
  /** the element the fractions are measured in; defaults to the element the handlers sit on */
  track?: () => Element | null;
  onStart?: (p: DragPoint) => void;
  onDrag: (p: DragPoint) => void;
  onEnd?: (p: DragPoint) => void;
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

/** One drag for the whole site: Pointer Events, so mouse, touch and pen behave alike. The element that gets
 *  these handlers needs `touch-action: none`. Keyboard access is not here: every draggable also has a native
 *  input (a range or a button) that changes the same state. */
export function useDrag({ track, onStart, onDrag, onEnd }: Options) {
  const start = useRef<{ x: number; y: number; id: number } | null>(null);

  const point = useCallback(
    (e: ReactPointerEvent<Element>): DragPoint => {
      const el = track?.() ?? e.currentTarget;
      const r = el.getBoundingClientRect();
      const s = start.current;
      return {
        fx: clamp01((e.clientX - r.left) / (r.width || 1)),
        fy: clamp01((e.clientY - r.top) / (r.height || 1)),
        dx: s ? e.clientX - s.x : 0,
        dy: s ? e.clientY - s.y : 0,
      };
    },
    [track],
  );

  const finish = (e: ReactPointerEvent<Element>) => {
    if (start.current?.id !== e.pointerId) return;
    const p = point(e);
    start.current = null;
    onEnd?.(p);
  };

  return {
    onPointerDown: (e: ReactPointerEvent<Element>) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // capture is a convenience (the drag follows the pointer outside the element); without it the drag still works
      }
      start.current = { x: e.clientX, y: e.clientY, id: e.pointerId };
      const p = point(e);
      onStart?.(p);
      onDrag(p);
    },
    onPointerMove: (e: ReactPointerEvent<Element>) => {
      if (start.current?.id !== e.pointerId) return;
      onDrag(point(e));
    },
    onPointerUp: finish,
    onPointerCancel: finish,
  };
}
