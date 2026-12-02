"""Render the rollout clips of the project video (storyboard S1, S6, S10, S12) to mp4, without Meshcat.

    python scripts/render_video_clips.py                     # all clips, 4x speed, into results/video/
    python scripts/render_video_clips.py --only S6_soft_4up  # one clip
    python scripts/render_video_clips.py --speed 2 --jobs 4

Each episode runs the policy in-process exactly as `diffusion_policy.eval --watch` does (same scene, same
seeded DDIM noise, so the outcome matches results/dp/*_test_episodes.csv), and logs the joint positions,
the coverage grid and the normal force. Every 0.1 s of simulated time becomes one video frame:
  left   a VTK render of the robot and table; the dirty region is painted pink and the wiped cells white
         (from the depth image, so the arm occludes them correctly);
  right  the top view of the wiping dose and the normal-force trace with the 20 N limit.
The last frame holds the verdict for 2 s. Speed (e.g. "4x speed") is printed in every frame.

Outputs (results/video/):
  episodes/<label>_<table>_<index>.npz    logged episode (reused on the next run; --resim to redo)
  clips/<label>_<table>_<index>_wide_4x.mp4   one full-screen panel per episode (1920x1080)
  clips/<label>_<table>_<index>_tall_4x.mp4   half-width panel (960x1080) for the side-by-side clips
  <clip name>.mp4                             storyboard clips: two tall panels side by side, or a 2x2 grid
Needs ffmpeg on PATH. Clips whose run folder is missing (e.g. c'' before its weights arrive) are skipped.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# storyboard clip -> episodes (label, table, test index). Indices are typical episodes of the s0 test
# results: tilt00_ke1e5 #0 (b wipes, c' chatters past 20 N), tilt20_ke500 #0 (c' wipes, c too slow),
# tilt28_ke2e4 #4 (b leaves 89 % unwiped, c' wipes).
CLIPS = {
    "S1_hard_a_vs_b":      [("a", "tilt00_ke1e5", 0), ("b", "tilt00_ke1e5", 0)],
    "S6_soft_4up":         [("a", "tilt20_ke500", 0), ("c", "tilt20_ke500", 0),
                            ("cp", "tilt20_ke500", 0), ("b", "tilt20_ke500", 0)],
    "S6_hard_4up":         [("a", "tilt00_ke1e5", 0), ("c", "tilt00_ke1e5", 0),
                            ("cp", "tilt00_ke1e5", 0), ("b", "tilt00_ke1e5", 0)],
    "S10_steep_b_vs_cp":   [("b", "tilt28_ke2e4", 4), ("cp", "tilt28_ke2e4", 4)],
    "S12_hard_cp_vs_cpp":  [("cp", "tilt00_ke1e5", 0), ("cpp", "tilt00_ke1e5", 0)],
}
LABEL_NAME = {"a": "(a) measured pose x", "b": "(b) logged command x_d", "c": "(c) x - K^-1 f",
              "cp": "(c') x + K^-1(D xdot - f)", "cpp": "(c'') contact-gated c'"}
STEPS_PER_FRAME = 2          # 2 policy steps = 0.1 s of simulated time per frame
W, H = 1920, 1080
OUT = os.path.join(ROOT, "results", "video")


def run_dir(label, seed=0, K=500):
    return os.path.join(ROOT, "runs", f"K{K}_{label}_s{seed}")


def ckpt_of(run):
    return "40000" if os.path.exists(os.path.join(run, "ema_40000.pt")) else "best"


# ---------------------------------------------------------------------------- 1. simulate and log
def simulate(label, table, index, path, device):
    from diffusion_policy.policy import DiffusionPolicy
    from wipe.config import DT_POLICY, GAINS_BY_KN, T_MAX
    from wipe.data import obs_vector
    from wipe.scene import make_scene
    from wipe.sim import WipeEnv

    run = run_dir(label)
    policy = DiffusionPolicy(run, ckpt_of(run), device=device)
    scene = make_scene(table, "test", index)
    env = WipeEnv(scene, GAINS_BY_KN[policy.cfg["K"]])
    n = scene.arr("n")
    o = env.observe()
    hist = [obs_vector(o["x"], o["xdot"], o["f"], scene)]
    log = dict(t=[], q=[], dose=[], uv=[], u=[], peak=[])

    def snap(o):
        log["t"].append(o["t"]); log["q"].append(o["q"]); log["dose"].append(env.coverage.dose.copy())
        log["uv"].append(scene.to_plane(o["x"])[:2]); log["u"].append(o["u"]); log["peak"].append(env.peak_force)

    snap(o)
    calls = 0
    while env.k * DT_POLICY < T_MAX - 1e-9:
        O = np.stack([hist[max(0, len(hist) - policy.To + i)] for i in range(policy.To)])[None]
        A = policy.act(O, o["x"][None], [scene.seed], [calls])[0]
        calls += 1
        for xd in A[:8]:
            o = env.step(xd)
            hist.append(obs_vector(o["x"], o["xdot"], o["f"], scene))
            if env.k % STEPS_PER_FRAME == 0:
                snap(o)
            if env.k * DT_POLICY >= T_MAX - 1e-9:
                break
    m = env.metrics()
    s = np.array(env.samples)                 # 100 Hz: t, u1, u2, h, fn, p_fric
    np.savez_compressed(path, **{k: np.array(v) for k, v in log.items()}, ft=s[:, 0], fn=s[:, 4],
                        success=m["success"], uncovered=m["uncovered"], peak_fn=m["peak_fn"],
                        n=n, w_min=env.task.w_min, f_max=env.task.f_max, f_des=env.task.f_des)
    print(f"{os.path.basename(path)}: {'SUCCESS' if m['success'] else 'FAIL'} "
          f"u={m['uncovered']:.2f} peak={m['peak_fn']:.1f} N", flush=True)


# ---------------------------------------------------------------------------- 2. render one panel
def camera_eye(scene):
    """In front of the wiped face, on the far side from the robot base (at the origin), so the arm is behind
    the tool rather than between the camera and the region."""
    c, n = scene.arr("c"), scene.arr("n")
    away = np.array([c[0], c[1], 0.0]) / np.linalg.norm(c[:2])
    return c + 0.50 * n + 0.80 * away + np.array([0.0, -0.22, 0.0])


class Renderer:
    """VTK camera on a visual-only copy of the robot and table; paints the dirt from the depth image."""

    def __init__(self, scene, w=1120, h=840, fov_deg=28):
        from pydrake.all import (AddMultibodyPlant, CameraInfo, ClippingRange, ColorRenderCamera, DepthRange,
                                 DepthRenderCamera, DiagramBuilder, MakeRenderEngineVtk, MultibodyPlantConfig,
                                 RenderCameraCore, RenderEngineVtkParams, RgbdSensor, RigidTransform,
                                 RotationMatrix, SceneGraph)
        from wipe.sim import add_robot_and_tool, add_table

        self.scene = scene
        b = DiagramBuilder()
        plant, sg = AddMultibodyPlant(MultibodyPlantConfig(time_step=0.0), b)
        self.model, _ = add_robot_and_tool(plant, None)
        add_table(plant, scene)
        plant.Finalize()
        sg.AddRenderer("vtk", MakeRenderEngineVtk(RenderEngineVtkParams(default_clear_color=[0.93, 0.95, 0.97])))
        c = scene.arr("c")
        eye = camera_eye(scene)
        z = c - eye; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        self.X_WC = RigidTransform(RotationMatrix(np.column_stack([x, np.cross(z, x), z])), eye)
        self.info = CameraInfo(w, h, np.deg2rad(fov_deg))
        core = RenderCameraCore("vtk", self.info, ClippingRange(0.05, 10.0), RigidTransform())
        self.cam = b.AddSystem(RgbdSensor(SceneGraph.world_frame_id(), self.X_WC, ColorRenderCamera(core, False),
                                          DepthRenderCamera(core, DepthRange(0.06, 9.0))))
        b.Connect(sg.get_query_output_port(), self.cam.query_object_input_port())
        self.diagram = b.Build()
        self.ctx = self.diagram.CreateDefaultContext()
        self.plant, self.pctx = plant, plant.GetMyMutableContextFromRoot(self.ctx)
        self.cctx = self.cam.GetMyContextFromRoot(self.ctx)
        # unit rays of every pixel in the world frame, for back-projecting the depth image
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        rays_c = np.stack([(u - self.info.center_x()) / self.info.focal_x(),
                           (v - self.info.center_y()) / self.info.focal_y(), np.ones_like(u, float)], -1)
        self.rays_w = rays_c @ self.X_WC.rotation().matrix().T
        self.eye = eye

    def frame(self, q, dose, w_min):
        self.plant.SetPositions(self.pctx, self.model, q)
        rgb = self.cam.color_image_output_port().Eval(self.cctx).data[:, :, :3].copy()
        depth = self.cam.depth_image_32F_output_port().Eval(self.cctx).data[:, :, 0]
        ok = np.isfinite(depth)
        p = self.eye + self.rays_w * np.where(ok, depth, 0)[..., None]
        uvh = self.scene.to_plane(p)
        L, ng = self.scene.L, dose.shape[0]
        on = ok & (np.abs(uvh[..., 2]) < 2e-3) & (uvh[..., 0] >= 0) & (uvh[..., 0] < L) \
            & (uvh[..., 1] >= 0) & (uvh[..., 1] < L)
        i = np.clip((uvh[..., 0] / L * ng).astype(int), 0, ng - 1)
        j = np.clip((uvh[..., 1] / L * ng).astype(int), 0, ng - 1)
        lvl = np.clip(dose[i, j] / w_min, 0, 1)
        clean = lvl >= 1.0 - 1e-9
        pink = np.array([216, 27, 96]) * (1 - lvl[..., None]) + np.array([251, 217, 230]) * lvl[..., None]
        col = np.where(clean[..., None], np.array([255, 255, 255.0]), pink)
        rgb[on] = np.clip(col[on], 0, 255).astype(np.uint8)
        return rgb


def render_panel(npz, mp4, label, table, index, speed, layout="wide"):
    """wide: 1920x1080, 3D view + top view + force trace. tall: 960x1080, 3D view + force trace (for pairs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from wipe.scene import make_scene

    d = np.load(npz)
    scene = make_scene(table, "test", index)
    tall = layout == "tall"
    FW, (rw, rh) = (W // 2, (960, 720)) if tall else (W, (1120, 840))
    R = Renderer(scene, rw, rh)
    fps = round(speed / (STEPS_PER_FRAME * 0.05))
    w_min, f_max, f_des, L = float(d["w_min"]), float(d["f_max"]), float(d["f_des"]), scene.L

    fig = plt.figure(figsize=(FW / 100, H / 100), dpi=100, facecolor="white")
    if tall:
        ax3 = fig.add_axes([0.0, 0.215, 1.0, 0.667])
        axt = fig.add_axes([0.70, 0.66, 0.27, 0.20])          # small top-view inset over the sky
        axf = fig.add_axes([0.13, 0.055, 0.82, 0.14])
    else:
        ax3 = fig.add_axes([0.0, 0.0, 0.585, 0.88])
        axt = fig.add_axes([0.63, 0.40, 0.33, 0.47])
        axf = fig.add_axes([0.63, 0.08, 0.33, 0.22])
    ax3.axis("off")
    cmap = LinearSegmentedColormap.from_list("dirt", ["#d81b60", "#f06292", "#fbd9e6"]); cmap.set_over("#ffffff")
    im3 = ax3.imshow(np.zeros((rh, rw, 3), np.uint8))
    imt = axt.imshow(np.zeros_like(d["dose"][0]).T, origin="lower", extent=[0, L, 0, L], vmin=0, vmax=1 - 1e-9,
                     cmap=cmap, interpolation="nearest")
    axt.set_facecolor("#d9d9d9"); axt.set_xticks([]); axt.set_yticks([])
    axt.set_title("top view: wiped = white", fontsize=11 if tall else 15, loc="left")
    (trail,) = axt.plot([], [], color="0.25", lw=1.0)
    (dot,) = axt.plot([], [], "o", ms=10, mfc="none", mec="#1565c0", mew=2.5)
    pad = 0.08 * L
    axt.set_xlim(-pad, L + pad); axt.set_ylim(-pad, L + pad); axt.set_aspect("equal")
    ft, fn = d["ft"], d["fn"]
    axf.axhline(f_max, color="#c62828", lw=1.5, ls="--")
    axf.text(0.5, f_max + 1.0, f"{f_max:g} N limit", color="#c62828", fontsize=12)
    axf.axhline(f_des, color="0.5", lw=1, ls=":")
    (fl,) = axf.plot([], [], color="#1565c0", lw=1.2)
    axf.set_xlim(0, 50); axf.set_ylim(-1, max(30.0, float(fn.max()) * 1.08))
    axf.set_xlabel("time [s]", fontsize=12); axf.set_ylabel("normal force [N]", fontsize=12)
    axf.tick_params(labelsize=11)
    for s in ("top", "right"):
        axf.spines[s].set_visible(False)
    fs = 0.8 if tall else 1.0
    fig.text(0.03 if tall else 0.02, 0.955, LABEL_NAME.get(label, label), fontsize=30 * fs, weight="bold",
             va="center")
    fig.text(0.03 if tall else 0.02, 0.915 if tall else 0.905,
             f"table: tilt {scene.tilt_deg:g} deg, k_e = {scene.k_e:g} N/m (test {index})", fontsize=16 * fs,
             color="0.3", va="center")
    fig.text(0.97 if tall else 0.98, 0.955, f"{speed:g}x speed", fontsize=26 * fs, weight="bold", ha="right",
             va="center", color="#1565c0")
    clock = fig.text(0.97 if tall else 0.98, 0.915 if tall else 0.905, "", fontsize=16 * fs * (0.85 if tall else 1),
                     ha="right", va="center", color="0.3", family="monospace")
    verdict = fig.text(0.5 if tall else 0.29, 0.245 if tall else 0.06, "", fontsize=34 * fs, weight="bold",
                       ha="center", va="center", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    verdict.set_visible(False)

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{FW}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "18", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)
    nf = len(d["t"])
    for k in range(nf):
        t = float(d["t"][k])
        im3.set_data(R.frame(d["q"][k], d["dose"][k], w_min))
        imt.set_data((d["dose"][k] / w_min).T)
        uv = d["uv"][: k + 1]
        trail.set_data(uv[:, 0], uv[:, 1]); dot.set_data([uv[-1, 0]], [uv[-1, 1]])
        sel = ft <= t
        fl.set_data(ft[sel], fn[sel])
        clock.set_text(f"t = {t:4.1f} s  unwiped {100 * d['u'][k]:4.0f} %  peak {d['peak'][k]:4.1f} N")
        reps = 1
        if k == nf - 1:
            ok = bool(d["success"])
            why = [] if ok else ([f"{100 * float(d['uncovered']):.0f}% unwiped"] * (float(d["uncovered"]) > 0.1)
                                 + [f"peak {float(d['peak_fn']):.0f} N > {f_max:g} N"] * (float(d["peak_fn"]) > f_max))
            verdict.set_text("SUCCESS" if ok else "FAIL: " + ", ".join(why)); verdict.set_visible(True)
            verdict.set_color("#2e7d32" if ok else "#c62828")
            reps = 2 * fps
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        for _ in range(reps):
            ff.stdin.write(buf)
    ff.stdin.close(); ff.wait()
    plt.close(fig)
    print(f"wrote {os.path.relpath(mp4, ROOT)}", flush=True)


def episode_job(label, table, index, speed, resim, device, layouts):
    tag = f"{label}_{table}_{index}"
    npz = os.path.join(OUT, "episodes", tag + ".npz")
    if resim or not os.path.exists(npz):
        simulate(label, table, index, npz, device)
    out = {}
    for layout in layouts:
        out[layout] = os.path.join(OUT, "clips", f"{tag}_{layout}_{speed:g}x.mp4")
        if resim or not os.path.exists(out[layout]):
            render_panel(npz, out[layout], label, table, index, speed, layout)
    return out


# ---------------------------------------------------------------------------- 3. compose storyboard clips
def compose(name, panels):
    out = os.path.join(OUT, name + ".mp4")
    inp = sum([["-i", p] for p in panels], [])
    if len(panels) == 2:
        filt = "[0:v][1:v]hstack=inputs=2[v]"
    else:
        filt = ("[0:v]scale=960:540[a];[1:v]scale=960:540[b];[2:v]scale=960:540[c];[3:v]scale=960:540[d];"
                "[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inp, "-filter_complex", filt, "-map", "[v]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", out],
                   check=True)
    print(f"wrote {os.path.relpath(out, ROOT)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(CLIPS), help="clips to make (default: all)")
    ap.add_argument("--speed", type=float, default=4.0, help="playback speed vs simulated time")
    ap.add_argument("--jobs", type=int, default=4, help="episodes simulated and rendered in parallel")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resim", action="store_true", help="re-simulate and re-render cached episodes")
    args = ap.parse_args()
    for sub in ("episodes", "clips"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    clips = {k: v for k, v in CLIPS.items() if not args.only or k in args.only}
    for name, eps in list(clips.items()):
        missing = sorted({lab for lab, _, _ in eps if not os.path.isdir(run_dir(lab))})
        if missing:
            print(f"skip {name}: no run folder for {', '.join(missing)}")
            del clips[name]
    episodes = sorted({e for eps in clips.values() for e in eps})
    print(f"{len(episodes)} episodes for {len(clips)} clips, {args.jobs} in parallel", flush=True)
    # every episode gets a full-screen (wide) panel; episodes shown in a pair also get a half-width (tall) one
    layouts = {e: {"wide"} | {"tall" for eps in clips.values() if e in eps and len(eps) == 2} for e in episodes}
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = {e: ex.submit(episode_job, *e, args.speed, args.resim, args.device, sorted(layouts[e]))
                for e in episodes}
        panels = {e: f.result() for e, f in futs.items()}
    for name, eps in clips.items():
        compose(name, [panels[e]["tall" if len(eps) == 2 else "wide"] for e in eps])


if __name__ == "__main__":
    main()
