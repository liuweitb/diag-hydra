"""diag-attrib sim-demo: replay one failed episode with a mobile robot in Gazebo.

  diag-attrib sim-demo --dataset D [--episode ep00320] [--no-gui] [--speed 0.6]

Phase 1: the robot drives (A* on the house map) to the object the navigator chose: the failure.
Phase 2: the error the logistic attributor ranks first is fixed with its ground-truth oracle, the
         navigator is re-run (live), and the robot drives to the new choice.
The scene is the episode's current scene (dataset/scenes/<scene>/world.sdf) without the ceiling, with a
robot body on the camera rig, a green marker on the true target, an orange one on the navigator's
choice and an overhead camera. Frames are composed into <out>/sim_demo_<episode>.gif.
Requires a sourced hydra_ws install (ros2 on PATH); Hydra itself is not run.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import shutil
import subprocess

import numpy as np

from diag.attrib import run as R
from diag.attrib.baselines import LogRegAttributor
from diag.attrib.demo import SHORT
from diag.attrib.features import feature_matrix
from diag.labels import ERROR_TYPES
from diag.paths import DATASET_DIR, SIM_PKG
from diag.scenes import sdf

GREEN, ORANGE, PURPLE = (0.11, 0.69, 0.48), (0.92, 0.41, 0.20), (0.55, 0.35, 0.85)
OVER = dict(x=0.0, y=-0.2, z=16.0, hfov=1.3, w=960, h=600)

ROBOT_VISUALS = """
        <visual name="demo_base"><pose>0 0 -0.92 0 0 0</pose>
          <geometry><cylinder><radius>0.25</radius><length>0.12</length></cylinder></geometry>
          <material><diffuse>0.15 0.15 0.17 1</diffuse><ambient>0.15 0.15 0.17 1</ambient></material></visual>
        <visual name="demo_front"><pose>0.2 0 -0.85 0 0 0</pose>
          <geometry><box><size>0.08 0.16 0.03</size></box></geometry>
          <material><diffuse>0.16 0.47 0.84 1</diffuse><emissive>0.16 0.47 0.84 1</emissive></material></visual>
        <visual name="demo_column"><pose>-0.05 0 -0.45 0 0 0</pose>
          <geometry><cylinder><radius>0.05</radius><length>0.8</length></cylinder></geometry>
          <material><diffuse>0.6 0.6 0.62 1</diffuse></material></visual>
        <visual name="demo_head"><pose>-0.12 0 0 0 0 0</pose>
          <geometry><box><size>0.12 0.28 0.12</size></box></geometry>
          <material><diffuse>0.92 0.92 0.92 1</diffuse></material></visual>
"""


def marker(name, xy, rgb):
    c = " ".join(f"{v:.2f}" for v in rgb)
    vis = lambda n, pose, geom, extra="": (  # noqa: E731
        f'<visual name="{n}"><pose>{pose}</pose><geometry>{geom}</geometry>'
        f"<material><diffuse>0 0 0 1</diffuse><ambient>0 0 0 1</ambient><emissive>{c} 1</emissive></material>{extra}</visual>")
    return (f'    <model name="{name}"><static>true</static><pose>{xy[0]:.3f} {xy[1]:.3f} 0 0 0 0</pose><link name="l">'
            + vis("disc", "0 0 0.01 0 0 0", "<cylinder><radius>0.45</radius><length>0.02</length></cylinder>",
                  "<transparency>0.25</transparency>")
            + vis("pole", "0 0 1.2 0 0 0", "<cylinder><radius>0.03</radius><length>2.4</length></cylinder>")
            + vis("ball", "0 0 2.5 0 0 0", "<sphere><radius>0.3</radius></sphere>")
            + "</link></model>\n")


def overhead_camera():
    o = OVER
    return (f'    <model name="demo_overhead"><static>true</static><pose>{o["x"]} {o["y"]} {o["z"]} 0 1.5708 1.5708</pose>'
            '<link name="l"><sensor name="cam" type="camera"><topic>demo/overhead</topic><update_rate>5</update_rate>'
            f'<always_on>1</always_on><camera><horizontal_fov>{o["hfov"]}</horizontal_fov>'
            f'<image><width>{o["w"]}</width><height>{o["h"]}</height><format>R8G8B8</format></image>'
            "<clip><near>1</near><far>30</far></clip></camera></sensor></link></model>\n")


TIAGO_MODEL = SIM_PKG.parents[1] / "third_party" / "tiago_model"


def demo_world(scene, start, goals, robot="tiago"):
    text = (DATASET_DIR / "scenes" / scene / "world.sdf").read_text()
    for m in sdf.parse_models(text):
        if "Ceiling" in m.name:
            text = sdf.remove_model(text, m)
    rig = text.index('<model name="camera_rig">')
    if robot == "tiago":
        # replace the floating camera rig by the TIAGo model (same /rig/* topics, see make_tiago_model.py)
        if not (TIAGO_MODEL / "model.sdf").exists():
            raise SystemExit(f"no TIAGo model at {TIAGO_MODEL}: run hydra_ws/src/hydra_aws_sim/scripts/setup_tiago.sh")
        end = text.index("</model>", rig) + len("</model>")
        text = (text[:rig] + f"<include><uri>{TIAGO_MODEL}</uri><name>tiago</name>"
                f"<pose>{start[0]} {start[1]} 0.02 0 0 {start[2]}</pose></include>" + text[end:])
    else:
        text = re.sub(r"(<model name=\"camera_rig\">\s*<pose>)[^<]*(</pose>)",
                      rf"\g<1>{start[0]} {start[1]} 1.0 0 0 {start[2]}\g<2>", text)
        i = text.index("</visual>", rig) + len("</visual>")
        text = text[:i] + ROBOT_VISUALS + text[i:]
    anchor = text.index("<include><uri>" + str(TIAGO_MODEL)) if robot == "tiago" else text.index('<model name="camera_rig">')
    i = text.rfind("\n", 0, anchor) + 1
    extra = "".join(marker(n, xy, c) for n, xy, c in goals) + overhead_camera()
    text = text[:i] + extra + text[i:]
    return re.sub(r"<camera name='gzclient_camera'>.*?</camera>",
                  "<camera name='gzclient_camera'><pose>0.5 -13.5 13 0 0.78 1.5708</pose></camera>", text, flags=re.S)


def to_px(x, y, z=0.0):
    o = OVER
    f = (o["w"] / 2) / math.tan(o["hfov"] / 2)
    d = o["z"] - z
    return o["w"] / 2 + (x - o["x"]) * f / d, o["h"] / 2 - (y - o["y"]) * f / d


def compose_gif(frames_dir, out, story):
    from PIL import Image, ImageDraw, ImageFont

    poses = [json.loads(l) for l in open(frames_dir / "poses.jsonl")]
    if not poses:
        raise SystemExit(f"no frames recorded, see {frames_dir}/launch_console.log")
    xy = np.array([[p["x"], p["y"]] for p in poses])
    g1 = np.array(story["goal1"])
    near_end = np.where(np.linalg.norm(xy - np.array(story["goal2"]), axis=1) < 1.0)[0]
    last = near_end[0] if len(near_end) else len(xy) - 1
    i1 = int(np.argmin(np.linalg.norm(xy[: last + 1] - g1, axis=1)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
        small = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = bold = small = ImageFont.load_default()
    W, Hh, SIDE, TOP = 720, 450, 360, 66
    marks = [(story["target"], (27, 175, 122), "true target"), (story["goal1"], (235, 104, 52), "navigator's choice")]
    if story.get("goal2_marker"):
        marks.append((story["goal2"], (140, 90, 217), "choice after fix"))
    sx = W / OVER["w"]
    palette = None
    frames = []
    for k, p in enumerate(poses):
        step = max(1, math.ceil(len(poses) / 120))        # at most ~120 frames, whatever the run length
        if k % step and k not in (i1, len(poses) - 1):
            continue
        phase = 1 if k <= i1 else 2
        over = Image.open(frames_dir / f"over_{p['i']:05d}.png").convert("RGB").resize((W, Hh))
        d = ImageDraw.Draw(over)
        P = lambda x, y, z: tuple(v * sx for v in to_px(x, y, z))  # noqa: E731
        pts = [P(x, y, story.get('robot_z', 1.0)) for x, y in xy[: k + 1]]
        if len(pts) > 1:
            d.line(pts[: i1 + 1], fill=(235, 104, 52), width=4)
            if k > i1:
                d.line(pts[i1:], fill=(27, 175, 122), width=4)
        for (mx, my), col, name in marks:
            u, v = P(mx, my, 2.5)
            d.ellipse((u - 9, v - 9, u + 9, v + 9), outline="white", width=3)
            tw = d.textlength(name, font=small)
            tx = u + 12 if u + 12 + tw < W - 4 else u - 12 - tw
            d.text((tx, v - 9), name, fill=col, font=small, stroke_width=3, stroke_fill="white")
        u, v = P(p["x"], p["y"], story.get("robot_z", 1.0))
        d.ellipse((u - 17, v - 17, u + 17, v + 17), outline=(42, 120, 214), width=3)
        d.line((u + 17 * math.cos(p["yaw"]), v - 17 * math.sin(p["yaw"]),
                u + 26 * math.cos(p["yaw"]), v - 26 * math.sin(p["yaw"])), fill=(42, 120, 214), width=4)
        robot = Image.open(frames_dir / f"robot_{p['i']:05d}.png").convert("RGB").resize((SIDE, 270))
        canvas = Image.new("RGB", (W + SIDE, Hh + TOP), "white")
        canvas.paste(over, (0, TOP))
        canvas.paste(robot, (W, TOP))
        c = ImageDraw.Draw(canvas)
        c.text((12, 8), f"\u201c{story['instruction']}\u201d", fill=(11, 11, 11), font=bold)
        c.text((12, 38), story[f"phase{phase}"], fill=(205, 84, 32) if phase == 1 else (20, 140, 95), font=font)
        c.text((W + 8, TOP + 272), "robot camera", fill=(82, 81, 78), font=small)
        y = TOP + 296
        c.text((W + 8, y), "diagnosis: P(error) per type (logistic)", fill=(11, 11, 11), font=small)
        for t, pr, true in story["diagnosis"]:
            y += 19
            c.rectangle((W + 160, y + 3, W + 160 + int(pr * 150), y + 14), fill=(42, 120, 214))
            c.text((W + 8, y), f"{'✔' if true else '  '} {SHORT[t][:18]}", fill=(11, 11, 11), font=small)
            c.text((W + 318, y), f"{pr:.2f}", fill=(82, 81, 78), font=small)
        c.text((W + 8, y + 22), "✔ = ground-truth label", fill=(82, 81, 78), font=small)
        hold = 10 if k in (i1, len(poses) - 1) else 1
        if hold > 1:
            banner = story["end1"] if k == i1 else story["end2"]
            c.rectangle((0, TOP + Hh - 40, W, TOP + Hh), fill=(255, 255, 255))
            c.text((12, TOP + Hh - 33), banner, fill=(11, 11, 11), font=bold)
        if palette is None:
            ref = Image.new("RGB", (canvas.width, canvas.height + 20), "white")
            ref.paste(canvas, (0, 0))
            for j, col in enumerate([(235, 104, 52), (27, 175, 122), (42, 120, 214), (140, 90, 217), (20, 140, 95),
                                     (205, 84, 32)]):
                ref.paste(col, (j * 40, canvas.height, j * 40 + 40, canvas.height + 20))
            palette = ref.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
        frames += [canvas.quantize(palette=palette, dither=Image.Dither.NONE)] * hold
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=170, loop=0, optimize=False)


def sim_demo(a):
    from diag.attrib.oracle import replay

    if a.compose_only:   # re-render the GIF from the last recording
        work = DATASET_DIR / "demo" / a.episode
        out = pathlib.Path(a.out) / f"sim_demo_{a.episode}.gif"
        compose_gif(work / "frames", out, json.loads((work / "story.json").read_text()))
        return print(f"GIF -> {out}")
    all_eps = R.load_failed(a.dataset)
    ep = next(e for e in all_eps if e["episode_id"] == a.episode)
    folds = R.fold_of(sorted({e["scene"] for e in all_eps}))
    print("Loading scene graphs, fitting the logistic attributor on the other scene folds ...", flush=True)
    env = R.env_for(all_eps, *R.replay_models(all_eps, fallback=True))
    X, Y = feature_matrix(all_eps, env["graphs"]), R.labels_matrix(all_eps)
    tr = np.array([folds[e["scene"]] != folds[ep["scene"]] for e in all_eps])
    i = next(i for i, e in enumerate(all_eps) if e is ep)
    P = LogRegAttributor().fit(X[tr], Y[tr]).predict_proba(X[i:i + 1])[0]
    top = ERROR_TYPES[int(np.argmax(P))]
    fixed = replay(ep, {top}, env)
    print(f"Top-ranked error: {top} (P={P.max():.2f}); re-run with it fixed -> {fixed['chosen_id']} "
          f"({'success' if fixed['success'] else 'still failed'}, {fixed['distance']} m)")

    goal1 = ep["chosen_position"][:2]
    goal2 = fixed["chosen_position"] or ep["goal"]
    markers = [("demo_true_target", ep["goal"], GREEN), ("demo_choice", goal1, ORANGE)]
    if not fixed["success"]:
        markers.append(("demo_choice_fixed", goal2, PURPLE))
    start = [float(v) for v in a.start.split(",")]
    work = DATASET_DIR / "demo" / ep["episode_id"]
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    (work / "world.sdf").write_text(demo_world(ep["scene"], start, markers, a.robot))
    (work / "waypoints.yaml").write_text(f"waypoints:\n  - [{goal1[0]:.3f}, {goal1[1]:.3f}]\n"
                                         f"  - [{goal2[0]:.3f}, {goal2[1]:.3f}]\n")
    story = dict(
        robot_z=0.0 if a.robot == "tiago" else 1.0,
        instruction=ep["instruction"], goal1=goal1, goal2=goal2, target=ep["goal"],
        goal2_marker=not fixed["success"],
        phase1=f"1) navigator ({ep['config']['llm_model']}) chose {ep['chosen_id']} → driving there   (green = true target)",
        end1=f"FAILED: {ep['distance_to_goal']:.1f} m from the true target",
        phase2=(f"2) fix '{SHORT[top]}' (top diagnosis), re-run navigator"
                + (f" ({env['nav_model']})" if env.get("nav_model") else "") + f" → {fixed['chosen_id']}"),
        end2=("SUCCESS" if fixed["success"] else "still FAILED") + f": {fixed['distance']:.1f} m from the true target",
        diagnosis=[(t, float(P[j]), bool(ep["labels"][t])) for j, t in sorted(enumerate(ERROR_TYPES), key=lambda x: -P[x[0]])])
    (work / "story.json").write_text(json.dumps(story, indent=1))
    print(f"\n  {story['phase1']}\n  {story['end1']}\n  {story['phase2']}\n  {story['end2']}\n")
    script = SIM_PKG / "scripts" / "run_demo.sh"
    print(f"Launching Gazebo ({'GUI' if a.gui else 'headless'}) ...", flush=True)
    rc = subprocess.call([str(script), str(work / "world.sdf"), str(work / "waypoints.yaml"), str(work / "frames"),
                          "1" if a.gui else "0", str(a.speed)], env=os.environ)
    if not (work / "frames" / "poses.jsonl").exists() or (work / "frames" / "poses.jsonl").stat().st_size == 0:
        raise SystemExit(f"no frames were recorded (run_demo.sh exit {rc}); see {work / 'frames' / 'launch_console.log'}")
    out = pathlib.Path(a.out) / f"sim_demo_{ep['episode_id']}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    compose_gif(work / "frames", out, story)
    print(f"{'' if rc == 0 else '(driver did not report finishing) '}GIF -> {out}")
