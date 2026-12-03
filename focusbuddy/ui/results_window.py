"""Results window: previous sessions, filters, totals, charts, comparison, export.

Owned by Author #2: Aradhana (Ara) Anandkumar.

Open it from the main window's "Previous sessions" button:

    from focusbuddy.ui.results_window import ResultsWindow
    ResultsWindow(self)            # self = the Tk root / MainWindow

Or straight to one session's results (e.g. right after End session):

    ResultsWindow(self, session_id=finished_session_id)

Or on its own for testing (uses demo data if you pass --data-dir):

    python -m focusbuddy.ui.results_window --data-dir demo_data --out-dir demo_output
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Dict, Optional

import pandas as pd

import config
from focusbuddy.analysis import stats, suggestions, visualize

ALL_SESSIONS = "All sessions in filter"
ALL_SUBJECTS = "All"
CHART_FILES = {
    "Session timeline": "focus_timeline.png",
    "Focus by subject": "focus_by_subject.png",
    "Focus over time": "focus_over_time.png",
    "You vs. public data": "comparison_with_external_data.png",
}


def _fmt_min(minutes: float) -> str:
    minutes = float(minutes or 0)
    h, m = divmod(int(round(minutes)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def _fmt_pct(value: float) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.0f}%"


class ResultsWindow(tk.Toplevel):
    def __init__(self, master: Optional[tk.Misc] = None,
                 data_dir: Optional[Path] = None, out_dir: Optional[Path] = None,
                 session_id: Optional[str] = None) -> None:
        super().__init__(master)
        self.title(f"{config.APP_NAME} — Previous sessions")
        self.geometry("980x780")
        self.minsize(760, 600)

        self.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
        self.out_dir = Path(out_dir) if out_dir else config.OUTPUT_DIR
        self.data: Dict[str, pd.DataFrame] = {}
        self.summary = pd.DataFrame()
        self.filtered = pd.DataFrame()
        self.benchmarks: Optional[pd.DataFrame] = None
        self._session_ids: Dict[str, str] = {}   # dropdown text → session_id
        self._photo = None                        # keep a reference or Tk drops the image

        self._build()
        self.reload()
        if session_id:
            self.show_session(session_id)

    # ------------------------------------------------------------ layout
    def _build(self) -> None:
        pad = {"padx": 8, "pady": 4}
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Filters
        filt = ttk.LabelFrame(root, text="Filter", padding=8)
        filt.pack(fill="x")
        ttk.Label(filt, text="Subject").grid(row=0, column=0, sticky="w", **pad)
        self.subject_var = tk.StringVar(value=ALL_SUBJECTS)
        self.subject_box = ttk.Combobox(filt, textvariable=self.subject_var, state="readonly", width=18)
        self.subject_box.grid(row=0, column=1, **pad)
        ttk.Label(filt, text="From (YYYY-MM-DD)").grid(row=0, column=2, sticky="w", **pad)
        self.from_var = tk.StringVar()
        ttk.Entry(filt, textvariable=self.from_var, width=12).grid(row=0, column=3, **pad)
        ttk.Label(filt, text="To").grid(row=0, column=4, sticky="w", **pad)
        self.to_var = tk.StringVar()
        ttk.Entry(filt, textvariable=self.to_var, width=12).grid(row=0, column=5, **pad)
        ttk.Button(filt, text="Apply", command=self.apply_filters).grid(row=0, column=6, **pad)
        ttk.Button(filt, text="Reset", command=self.reset_filters).grid(row=0, column=7, **pad)

        # Session picker
        sess = ttk.Frame(root)
        sess.pack(fill="x", pady=(8, 0))
        ttk.Label(sess, text="Session").pack(side="left", padx=(0, 8))
        self.session_var = tk.StringVar(value=ALL_SESSIONS)
        self.session_box = ttk.Combobox(sess, textvariable=self.session_var, state="readonly", width=60)
        self.session_box.pack(side="left", fill="x", expand=True)
        self.session_box.bind("<<ComboboxSelected>>", lambda _e: self._on_session_picked())
        ttk.Button(sess, text="Latest session", command=self.show_latest).pack(side="left", padx=(8, 0))
        ttk.Button(sess, text="Reload CSVs", command=self.reload).pack(side="left", padx=8)

        # Totals
        tot = ttk.LabelFrame(root, text="Totals", padding=8)
        tot.pack(fill="x", pady=8)
        self.total_vars: Dict[str, tk.StringVar] = {}
        fields = [("Sessions", "session_count"), ("Study time", "study_min"),
                  ("Focus time", "focused_min"), ("Distraction time", "distracted_min"),
                  ("Away time", "away_min"), ("Focus %", "focus_pct"),
                  ("Distractions", "distraction_count"), ("Goals completed", "goal_completion_rate")]
        for i, (label, key) in enumerate(fields):
            r, c = divmod(i, 4)
            cell = ttk.Frame(tot)
            cell.grid(row=r, column=c, sticky="w", padx=12, pady=4)
            ttk.Label(cell, text=label, foreground="#666666").pack(anchor="w")
            var = tk.StringVar(value="—")
            ttk.Label(cell, textvariable=var, font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
            self.total_vars[key] = var
        for c in range(4):
            tot.columnconfigure(c, weight=1)
        self.session_detail = ttk.Label(tot, text="", foreground="#666666", wraplength=820)
        self.session_detail.grid(row=2, column=0, columnspan=4, sticky="w", padx=12, pady=(4, 0))

        # Actions
        act = ttk.Frame(root)
        act.pack(fill="x")
        ttk.Button(act, text="Generate charts", command=self.generate_charts).pack(side="left")
        ttk.Button(act, text="Compare with public data", command=self.compare_external).pack(side="left", padx=6)
        ttk.Button(act, text="Export CSV", command=self.export_csv).pack(side="left")
        ttk.Button(act, text="Open output folder", command=self.open_output).pack(side="left", padx=6)

        # Charts + suggestions
        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True, pady=8)
        chart_tab = ttk.Frame(tabs, padding=6)
        tabs.add(chart_tab, text="Charts")
        top = ttk.Frame(chart_tab)
        top.pack(fill="x")
        ttk.Label(top, text="Show").pack(side="left")
        self.chart_var = tk.StringVar(value="Session timeline")
        chart_box = ttk.Combobox(top, textvariable=self.chart_var, values=list(CHART_FILES),
                                 state="readonly", width=24)
        chart_box.pack(side="left", padx=6)
        chart_box.bind("<<ComboboxSelected>>", lambda _e: self.show_chart())
        self.chart_label = ttk.Label(chart_tab, anchor="center",
                                     text="Click “Generate charts” to draw charts for the current filter.")
        self.chart_label.pack(fill="both", expand=True)
        self.chart_label.bind("<Configure>", lambda _e: self.show_chart())

        sugg_tab = ttk.Frame(tabs, padding=6)
        tabs.add(sugg_tab, text="Suggestions")
        self.sugg_text = tk.Text(sugg_tab, wrap="word", height=10, relief="flat", padx=8, pady=8)
        self.sugg_text.pack(fill="both", expand=True)
        self.tabs = tabs

        # Footer
        self.status = ttk.Label(root, text="", foreground="#666666")
        self.status.pack(fill="x")
        ttk.Label(root, text=config.DISCLAIMER, foreground="#888888", wraplength=860,
                  font=("TkDefaultFont", 8)).pack(fill="x")

    # ------------------------------------------------------------ data
    def reload(self) -> None:
        try:
            self.data = stats.load_data(self.data_dir)
            self.summary = stats.session_summary(self.data)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not read CSVs", str(exc), parent=self)
            self.summary = pd.DataFrame()
        subjects = sorted(self.summary["subject"].unique()) if not self.summary.empty else []
        self.subject_box["values"] = [ALL_SUBJECTS] + subjects
        if self.subject_var.get() not in self.subject_box["values"]:
            self.subject_var.set(ALL_SUBJECTS)
        self.apply_filters()

    def _check_date(self, text: str) -> Optional[str]:
        text = text.strip()
        if not text:
            return None
        try:
            return pd.to_datetime(text, format="%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            raise ValueError(f"'{text}' is not a date like 2026-11-30")

    def apply_filters(self) -> None:
        try:
            date_from = self._check_date(self.from_var.get())
            date_to = self._check_date(self.to_var.get())
        except ValueError as exc:
            messagebox.showwarning("Date filter", str(exc), parent=self)
            return
        self.filtered = stats.filter_sessions(self.summary, self.subject_var.get(), date_from, date_to)

        self._session_ids = {}
        if not self.filtered.empty:
            for _, r in self.filtered.sort_values("start_time", ascending=False).iterrows():
                when = r["start_time"].strftime("%b %d %H:%M") if pd.notna(r["start_time"]) else "?"
                text = f"{when} · {r['subject']} · {_fmt_min(r['study_min'])} · {r['session_id']}"
                self._session_ids[text] = r["session_id"]
        self.session_box["values"] = [ALL_SESSIONS] + list(self._session_ids)
        self.session_var.set(ALL_SESSIONS)
        self.show_totals()
        self._set_status(f"{len(self.filtered)} of {len(self.summary)} sessions match the filter.")

    def reset_filters(self) -> None:
        self.subject_var.set(ALL_SUBJECTS)
        self.from_var.set("")
        self.to_var.set("")
        self.apply_filters()

    def selected_session_id(self) -> Optional[str]:
        return self._session_ids.get(self.session_var.get())

    def _selection(self) -> pd.DataFrame:
        sid = self.selected_session_id()
        if sid is None:
            return self.filtered
        return self.filtered[self.filtered["session_id"] == sid]

    # ------------------------------------------------------------ single-session view
    def _on_session_picked(self) -> None:
        self.show_totals()
        sid = self.selected_session_id()
        if sid is not None:
            self._draw_timeline(sid)

    def show_session(self, session_id: str) -> None:
        """Select one session (clearing filters if needed) and show its totals + timeline."""
        if session_id not in self._session_ids.values():
            self.reset_filters()
        for text, sid in self._session_ids.items():
            if sid == session_id:
                self.session_var.set(text)
                self._on_session_picked()
                return
        self._set_status(f"Session {session_id} has no saved data yet.")

    def show_latest(self) -> None:
        if self.summary.empty:
            messagebox.showinfo("No sessions", "No sessions saved yet.", parent=self)
            return
        self.reload()  # pick up a session that just ended
        latest = self.summary.sort_values("start_time")["session_id"].iloc[-1]
        self.show_session(latest)

    def _draw_timeline(self, session_id: str) -> None:
        try:
            visualize.plot_focus_timeline(session_id, self.data, self.summary, self.out_dir)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Could not draw timeline: {exc}")
            return
        self.chart_var.set("Session timeline")
        self.tabs.select(0)
        self.show_chart()

    # ------------------------------------------------------------ totals
    def show_totals(self) -> None:
        sel = self._selection()
        t = stats.totals(sel)
        self.total_vars["session_count"].set(str(t["session_count"]))
        for key in ("study_min", "focused_min", "distracted_min", "away_min"):
            self.total_vars[key].set(_fmt_min(t[key]))
        self.total_vars["focus_pct"].set(_fmt_pct(t["focus_pct"]))
        self.total_vars["distraction_count"].set(str(t["distraction_count"]))
        self.total_vars["goal_completion_rate"].set(_fmt_pct(t["goal_completion_rate"]))

        sid = self.selected_session_id()
        if sid is not None and not sel.empty:
            r = sel.iloc[0]
            rating = "—" if pd.isna(r["self_focus_rating"]) else f"{r['self_focus_rating']:.0f}/5"
            goal = {True: "yes", False: "no"}.get(r["goal_completed"], "—") if pd.notna(r["goal_completed"]) else "—"
            self.session_detail.config(
                text=f"Goal: {r['goal'] or '—'} · completed: {goal} · self-rated focus: {rating} · "
                     f"planned {r['planned_duration_min']:.0f} min · distractions counted only if ≥{stats.MIN_EPISODE:.0f}s")
        else:
            self.session_detail.config(text=f"Distractions are counted only if they last ≥{stats.MIN_EPISODE:.0f}s.")
        self._refresh_suggestions()

    def _refresh_suggestions(self) -> None:
        items = suggestions.habit_suggestions(self.filtered, self.benchmarks)
        self.sugg_text.config(state="normal")
        self.sugg_text.delete("1.0", "end")
        self.sugg_text.insert("end", suggestions.format_suggestions(items))
        if self.benchmarks is None:
            self.sugg_text.insert("end", "\n\nClick “Compare with public data” to add benchmark-based suggestions.")
        self.sugg_text.config(state="disabled")

    # ------------------------------------------------------------ actions
    def generate_charts(self) -> None:
        if self.filtered.empty:
            messagebox.showinfo("No sessions", "No sessions match the current filter.", parent=self)
            return
        try:
            paths = visualize.generate_all(self.filtered, self.data, self.selected_session_id(), self.out_dir)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Chart error", str(exc), parent=self)
            return
        self._set_status(f"Saved {len(paths)} files to {self.out_dir}")
        self.show_chart()

    def compare_external(self) -> None:
        self._set_status("Fetching public student-habits data…")

        def work() -> None:
            try:
                from focusbuddy.data import external
                bench = external.load_external_benchmarks()
                self.after(0, lambda: self._finish_compare(bench, None))
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: self._finish_compare(None, exc))

        threading.Thread(target=work, daemon=True).start()

    def _finish_compare(self, bench: Optional[pd.DataFrame], error: Optional[Exception]) -> None:
        if error is not None:
            self._set_status("Could not fetch public data.")
            messagebox.showerror("Public data", f"Download failed: {error}", parent=self)
            return
        self.benchmarks = bench
        cmp = suggestions.compare_with_public(self.filtered, bench)
        visualize.plot_comparison_with_external(cmp, self.out_dir)
        self.chart_var.set("You vs. public data")
        self.show_chart()
        self._refresh_suggestions()
        self.tabs.select(1)
        self._set_status("Comparison chart saved; suggestions updated with public benchmarks.")

    def export_csv(self) -> None:
        if self.filtered.empty:
            messagebox.showinfo("Nothing to export", "No sessions match the current filter.", parent=self)
            return
        path = stats.export_summary(self.filtered, self.out_dir / "exported_session_summary.csv")
        self._set_status(f"Exported {len(self.filtered)} sessions to {path}")

    def open_output(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = str(self.out_dir)
        if sys.platform.startswith("win"):
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", target])

    # ------------------------------------------------------------ chart preview
    def show_chart(self) -> None:
        path = self.out_dir / CHART_FILES[self.chart_var.get()]
        if not path.exists():
            self._photo = None
            self.chart_label.config(image="", text=f"{path.name} not generated yet.")
            return
        from PIL import Image, ImageTk
        img = Image.open(path)
        max_w = max(self.chart_label.winfo_width() - 10, 300)
        max_h = max(self.chart_label.winfo_height() - 10, 200)
        scale = min(max_w / img.width, max_h / img.height, 1.0)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        self.chart_label.config(image=self._photo, text="")

    def _set_status(self, text: str) -> None:
        self.status.config(text=text)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    root = tk.Tk()
    root.withdraw()
    win = ResultsWindow(root, args.data_dir, args.out_dir)
    win.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
