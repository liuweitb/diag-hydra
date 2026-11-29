"""Top-down preview of a variant for human review: real footprints on a walls-only map.

* every object is drawn with its mesh footprint; changed ones in colour, unchanged ones in grey
* a dashed outline marks where a moved / removed object used to be
* a short tick shows the front of furniture with a defined front (bed foot, chair seat, TV screen, ...)
* the orange line is the camera tour planned on *this* variant (what the rig will actually fly)
* problems are drawn in red at the object, notes in dark yellow
"""
from __future__ import annotations

import numpy as np

from diag.scenes import checks as C
from diag.scenes import geometry as G
from diag.scenes import sdf

STATUS_COLOR = dict(unchanged="#9e9e9e", moved="tab:blue", swapped="tab:purple", added="tab:green",
                    duplicated="tab:olive", removed="tab:red")


def _short(name: str) -> str:
    return name.replace("_01_00", "_").replace("_01_", "_")


def plot_variant(gt: dict, text: str, base_text: str, house: G.House, tour: G.TourPlan | None, path,
                 title: str | None = None, dsg_objects=None, view=None):
    """view: optional ((xmin, xmax), (ymin, ymax)) to zoom in, e.g. on one room."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = house.grid
    ext = grid.extent
    models = {m.name: m for m in sdf.parse_models(text) if not G.is_structure(m.name)}
    base = {m.name: m for m in sdf.parse_models(base_text) if not G.is_structure(m.name)}
    status = {o["id"]: o["status"] for o in gt["objects"]}
    objs = [m for m in models.values() if m.is_object or m.cls == "carpet"]
    fps = house.footprints(objs)

    (x0, x1), (y0, y1) = view or ((-10, 10), (-6.2, 6.0))
    fig, ax = plt.subplots(figsize=(19, 11.5) if view is None else (max(6.0, 1.1 * (x1 - x0)) + 2.5, max(5.0, 1.1 * (y1 - y0))))
    cmap = plt.get_cmap("Pastel1")
    fcolor = {}
    for r in gt["rooms"]:
        fcolor.setdefault(r["id"], len(fcolor))
    for r in gt["rooms"]:
        i = fcolor[r["id"]]
        poly = np.array(r["polygon"] + [r["polygon"][0]])
        ax.fill(poly[:, 0], poly[:, 1], color=cmap(i), alpha=0.25, zorder=0)
        c = np.mean(r["polygon"], axis=0)
        ax.text(c[0], c[1], r.get("name", r["id"]), fontsize=20, alpha=0.3, ha="center", va="center", weight="bold",
                zorder=1, clip_on=True)
        if r.get("region"):
            ax.text(c[0], c[1] - 0.45, f"({r['region']})", fontsize=9, alpha=0.4, ha="center", va="center",
                    zorder=1, clip_on=True)
    ax.imshow(np.ma.masked_where(~(house.structure | house.outside), np.ones(grid.shape)), cmap="gray_r",
              extent=ext, vmin=0, vmax=1, zorder=2, interpolation="nearest")

    def fill(mask, color, alpha, z):
        rgba = np.zeros(grid.shape + (4,))
        rgba[mask] = matplotlib.colors.to_rgba(color, alpha)
        ax.imshow(rgba, extent=ext, zorder=z, interpolation="nearest")

    def outline(mask, color, ls="-", lw=1.0, z=5):
        ys = np.linspace(ext[3], ext[2], grid.shape[0])
        xs = np.linspace(ext[0], ext[1], grid.shape[1])
        ax.contour(xs, ys, mask.astype(float), levels=[0.5], colors=[color], linestyles=ls, linewidths=lw, zorder=z)

    # draw order: carpets, unchanged, changed; ceiling lamps as outlines only
    order = sorted(fps, key=lambda n: (fps[n].zmax >= 0.03, status.get(n, "unchanged") != "unchanged"))
    for n in order:
        fp = fps[n]
        st = status.get(n, "unchanged")
        col = STATUS_COLOR.get(st, "k")
        if n.startswith(C.CEILING):
            outline(fp.mask, col, ls=":", lw=0.8, z=6)
            continue
        flat = fp.zmax < 0.03
        fill(fp.mask, col, 0.12 if flat else (0.35 if st == "unchanged" else 0.55), 3 if flat else 4)
        outline(fp.mask, col, lw=0.6 if st == "unchanged" else 1.3, z=5)
    # ghosts: old position of moved / removed objects
    ghost = [n for n, s in status.items() if s in ("moved", "swapped")] + [o["id"] for o in gt.get("removed", [])]
    base_fps = house.footprints([base[n] for n in ghost if n in base])
    for n, fp in base_fps.items():
        col = STATUS_COLOR["removed"] if n not in models else STATUS_COLOR[status[n]]
        outline(fp.mask, col, ls="--", lw=0.9, z=5)
        if n not in models:
            ax.scatter(*base[n].xy, marker="x", s=50, c=col, zorder=8)
            ax.annotate(f"{_short(n)} removed", base[n].xy, fontsize=7, color=col, xytext=(3, -9),
                        textcoords="offset points", zorder=9)
    for n, s in status.items():
        if s in ("moved", "swapped") and n in base and n in models:
            (bx, by), (x, y) = base[n].xy, models[n].xy
            if np.hypot(x - bx, y - by) > 0.3:
                ax.annotate("", (x, y), (bx, by), zorder=7,
                            arrowprops=dict(arrowstyle="->", color=STATUS_COLOR[s], lw=1.0, alpha=0.7))
    # labels and front ticks
    for n, m in models.items():
        if not (m.is_object or m.cls == "carpet") or n not in fps:
            continue
        st = status.get(n, "unchanged")
        x, y = m.xy
        f = C.front_world(m)
        if f is not None and not n.startswith("TV_"):
            ax.plot([x, x + 0.35 * f[0]], [y, y + 0.35 * f[1]], "-", color="k", lw=1.6, zorder=8, alpha=0.8)
        big = st != "unchanged"
        if fps[n].zmax < 0.03 and not big:
            continue
        ax.annotate(_short(n), (x, y), fontsize=6.5 if big else 5, xytext=(2, 2), textcoords="offset points",
                    color=STATUS_COLOR.get(st, "k") if big else "#555555", weight="bold" if big else None, zorder=9)
    if tour is not None and len(tour.path):
        ax.plot(tour.path[:, 0], tour.path[:, 1], "-", color="tab:orange", lw=1.0, alpha=0.8, zorder=6)
        for (wx, wy), _ in tour.snapped:
            ax.scatter(wx, wy, marker="o", s=14, facecolors="none", edgecolors="tab:orange", zorder=6)
    if dsg_objects is not None:
        for p in dsg_objects:
            ax.scatter(*p[:2], s=45, facecolors="none", edgecolors="tab:cyan", lw=1.2, zorder=7)
        ax.scatter([], [], s=45, facecolors="none", edgecolors="tab:cyan", label="DSG object")
    # issues
    n_prob = n_note = 0
    for i in gt.get("issues", []):
        if i["severity"] == "problem":
            n_prob += 1
        else:
            n_note += 1
        if i["obj"] in models:
            col = "red" if i["severity"] == "problem" else "#b8860b"
            ax.scatter(*models[i["obj"]].xy, s=260, facecolors="none", edgecolors=col, lw=2.0, zorder=10)
    for st, c in STATUS_COLOR.items():
        ax.scatter([], [], marker="s", c=c, label=st)
    ax.plot([], [], "--", c="k", lw=0.9, label="old position")
    ax.plot([], [], "-", c="k", lw=1.6, label="front")
    ax.plot([], [], "-", c="tab:orange", label="planned camera tour")
    ax.scatter([], [], s=120, facecolors="none", edgecolors="red", lw=2, label="problem")
    ax.scatter([], [], s=120, facecolors="none", edgecolors="#b8860b", lw=2, label="note")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks(np.arange(np.ceil(x0), x1 + 0.01, 1.0))
    ax.set_yticks(np.arange(np.ceil(y0), y1 + 0.01, 1.0))
    ax.set_xticks(np.arange(np.ceil(x0 * 2) / 2, x1 + 0.01, 0.5), minor=True)
    ax.set_yticks(np.arange(np.ceil(y0 * 2) / 2, y1 + 0.01, 0.5), minor=True)
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal")
    ax.grid(alpha=0.35)
    ax.grid(alpha=0.12, which="minor")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    lay = ", ".join(f"{k}={v}" for k, v in (gt.get("layouts") or {}).items())
    ttl = title or f"{gt['variant']}: {gt.get('description', '')}"
    ax.set_title(f"{ttl}\nlayouts: {lay or '-'}    problems: {n_prob}   notes: {n_note}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
