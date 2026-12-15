"""Shows the stock Isaac Sim panels in Korean: omni.ui has no language layer, so the visible widgets are walked with
ui.Inspector about once a second and any text found in photoreal/ko_ui.json is replaced. Property rows are rebuilt on
every selection change, which is why this keeps running. Unknown strings stay in English and can be dumped."""
import json
import os
import types

import omni.ui as ui

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_ATTR = {"Label": "text", "Button": "text", "ToolButton": "text", "CollapsableFrame": "title", "RadioButton": "text"}


class Translator:
    def __init__(self, log=print):
        with open(os.path.join(HERE, "ko_ui.json"), encoding="utf-8") as f:
            d = json.load(f)
        self.words, self.titles = d["words"], d["windows"]
        self.log = log
        self.frame = 0
        self.seen = set()

    def _walk(self, w, depth=0):
        if w is None or depth > 60:
            return
        name = type(w).__name__
        attr = TEXT_ATTR.get(name)
        if attr:
            t = getattr(w, attr, "")
            if t:
                key = t.strip()
                if key in self.words:
                    if t != self.words[key]:
                        setattr(w, attr, self.words[key])
                elif key.isascii():
                    self.seen.add(key)
        try:
            kids = ui.Inspector.get_children(w)
        except Exception:  # noqa: BLE001
            kids = []
        for k in kids or []:
            self._walk(k, depth + 1)

    def run(self):
        for win in ui.Workspace.get_windows():
            title = getattr(win, "title", "")
            if title not in self.titles and title not in self.titles.values():
                continue
            if getattr(win, "visible", False) and hasattr(win, "frame"):
                self._walk(win.frame)

    def _find_windows(self):
        """Workspace handles have a read-only title; the ui.Window objects are attributes of the extensions' classes."""
        import gc
        import warnings
        found = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # touching lazy module attributes (torch) would warn into the status bar
            for o in gc.get_objects():
                try:
                    if isinstance(o, types.ModuleType):
                        continue
                    if isinstance(o, ui.Window):
                        found[o.title] = o
                    d = getattr(o, "__dict__", None)
                    if isinstance(d, dict):
                        for v in list(d.values()):
                            if isinstance(v, ui.Window):
                                found[v.title] = v
                except Exception:  # noqa: BLE001
                    pass
        return found

    def rename(self):
        """Renaming undocks a window (docking is keyed on the title), so the right column is docked again afterwards."""
        found = self._find_windows()
        names = {}
        for en, ko in self.titles.items():
            w = found.get(en)
            if w is not None:
                try:
                    w.title = ko
                    names[en] = ko
                except Exception as e:  # noqa: BLE001
                    self.log("title rename failed", en, e)
        self.log("renamed:", len(names), "not found:", [t for t in self.titles if t not in names])
        self.names, self.real = names, found

    def layout(self, panel):
        names = self.names
        get = ui.Workspace.get_window
        vp = get("Viewport")
        p = get(panel)
        if vp and p:
            p.dock_in(vp, ui.DockPosition.RIGHT, 0.29)
            for en in ("Stage", "Render Settings", "Layer"):
                w = self.real.get(en)
                if w is not None:
                    w.deferred_dock_in(panel, ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
                    w.dock_tab_bar_visible = True
            prop = get(names.get("Property", "Property"))
            if prop:
                prop.dock_in(p, ui.DockPosition.BOTTOM, 0.36)
            for en in ("Synthetic Data Recorder", "Semantics Schema Editor"):
                h = get(names.get(en, en))
                if h:
                    h.visible = False  # recording tools not used here; still available from the Window menu
            p.focus()
            ui.Workspace.show_window(panel)

    def tick(self):
        self.frame += 1
        if self.frame % 30 == 1:
            self.run()

    def dump(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(self.seen)))
