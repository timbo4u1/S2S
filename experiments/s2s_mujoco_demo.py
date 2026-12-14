#!/usr/bin/env python3
"""
S2S Physical Action Tokenizer Demo — Full Finger Control
Human EMG → S2S certified → gesture classified → MuJoCo fingers move

Gestures mapped to finger configurations:
  REST:        all fingers open/flat
  FINGER FLEX: all fingers curl closed
  FINGER EXT:  fingers spread open
"""
import os, sys, math, random, time
import numpy as np
import scipy.io
import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.expanduser("~/S2S"))
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

MAT_PATH   = os.path.expanduser("~/ninapro_db5/s1/S1_E1_A1.mat")
MODEL_PATH = "/tmp/s2s_hand.xml"
WIN = 500; HZ = 200.0

GESTURE_NAMES = {0:"REST", 1:"FLEX", 2:"EXT"}

# Joint angles per gesture
# Format: [j1, j2, j3] for each finger [thumb, index, middle, ring, little]
GESTURE_CONFIGS = {
    0: {  # REST — fingers naturally relaxed
        "thumb":  [0.2, 0.1],
        "index":  [0.1, 0.0, 0.0],
        "middle": [0.1, 0.0, 0.0],
        "ring":   [0.1, 0.0, 0.0],
        "little": [0.1, 0.0, 0.0],
        "color":  (0.8, 0.6, 0.4),
        "label":  "REST — relaxed hand"
    },
    1: {  # FLEX — power grasp / fist
        "thumb":  [1.0, 0.8],
        "index":  [1.5, 1.2, 1.0],
        "middle": [1.6, 1.3, 1.0],
        "ring":   [1.5, 1.2, 1.0],
        "little": [1.4, 1.1, 0.9],
        "color":  (0.3, 0.7, 0.3),
        "label":  "FLEX — power grasp"
    },
    2: {  # EXT — fingers spread and extended
        "thumb":  [0.0, 0.0],
        "index":  [0.0, 0.0, 0.0],
        "middle": [0.0, 0.0, 0.0],
        "ring":   [0.0, 0.0, 0.0],
        "little": [0.0, 0.0, 0.0],
        "color":  (0.3, 0.4, 0.8),
        "label":  "EXT — fingers extended"
    },
}

def load_and_certify():
    print("Loading NinaPro DB5 s1...")
    d = scipy.io.loadmat(MAT_PATH)
    emg  = d["emg"].astype(np.float32)
    acc  = d["acc"].astype(np.float32)
    stim = d["stimulus"].flatten().astype(int)
    pe   = PhysicsEngine()

    windows = []
    print("Certifying with S2S v1.7.9 (16 laws)...")
    for start in range(0, min(len(emg), 20000)-WIN+1, WIN):
        label = int(stim[start+WIN//2])
        if label >= len(GESTURE_NAMES): continue
        acc_w = acc[start:start+WIN]
        ts = [int(i*1e9/HZ) for i in range(WIN)]
        r = pe.certify(
            imu_raw={"timestamps_ns":ts,
                     "accel":acc_w.tolist(),
                     "gyro":[[0.0,0.0,0.0]]*WIN},
            segment="forearm")
        windows.append({
            "emg":         emg[start:start+WIN],
            "label":       label,
            "tier":        r["tier"],
            "score":       r["physical_law_score"],
            "laws_failed": r.get("laws_failed",[]),
        })
    print(f"  {len(windows)} windows | "
          f"GOLD:{sum(1 for w in windows if w['tier']=='GOLD')} "
          f"SILVER:{sum(1 for w in windows if w['tier']=='SILVER')} "
          f"BRONZE:{sum(1 for w in windows if w['tier']=='BRONZE')}")
    return windows

def train_classifier(windows):
    def feat(emg_win):
        f = []
        for ch in range(emg_win.shape[1]):
            col = emg_win[:,ch].astype(float)
            f += [np.abs(col).mean(),
                  np.sqrt((col**2).mean()),
                  np.abs(np.diff(col)).sum()/len(col)]
        return np.array(f, np.float32)

    X = np.array([feat(w["emg"]) for w in windows
                  if w["tier"] in ("GOLD","SILVER")])
    y = np.array([w["label"] for w in windows
                  if w["tier"] in ("GOLD","SILVER")])
    mu, sigma = X.mean(0), X.std(0)+1e-8
    Xn = (X-mu)/sigma
    ni, nh, no = Xn.shape[1], 128, len(GESTURE_NAMES)
    np.random.seed(42)
    W1 = np.random.randn(nh,ni)*math.sqrt(2/ni)
    b1 = np.zeros(nh)
    W2 = np.random.randn(no,nh)*math.sqrt(2/nh)
    b2 = np.zeros(no)
    lr = 0.005

    def fwd(x):
        h = np.maximum(0, W1@x+b1)
        return h, W2@h+b2

    def sfmx(x):
        x=x-x.max(); e=np.exp(x); return e/e.sum()

    print("Training classifier on certified windows...")
    for ep in range(100):
        perm = np.random.permutation(len(Xn))
        for i in perm:
            h,lg=fwd(Xn[i]); p=sfmx(lg)
            t=np.zeros(no); t[y[i]]=1.0
            d=p-t
            W2-=lr*np.outer(d,h); b2-=lr*d
            dh=(W2.T@d)*(h>0)
            W1-=lr*np.outer(dh,Xn[i]); b1-=lr*dh

    acc_v = sum(np.argmax(sfmx(fwd(Xn[i])[1]))==y[i]
                for i in range(len(y)))/len(y)
    print(f"  Classifier accuracy: {acc_v:.3f}")

    def predict(emg_w):
        x = (feat(emg_w)-mu)/sigma
        _,lg=fwd(x); p=sfmx(lg)
        return int(np.argmax(p)), p
    return predict

def set_fingers(m, d, gesture, alpha=1.0):
    """Set finger joint positions for a gesture with smooth interpolation."""
    cfg = GESTURE_CONFIGS.get(gesture, GESTURE_CONFIGS[0])

    def set_joint(name, angle):
        try:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                adr = m.joint(jid).qposadr
                current = d.qpos[adr]
                d.qpos[adr] = current + alpha*(angle - current)
        except Exception:
            pass

    # Thumb
    th = cfg["thumb"]
    set_joint("thumb_j1", th[0])
    set_joint("thumb_j2", th[1] if len(th)>1 else 0)

    # 4 fingers
    for fname, angles in [
        ("index",  cfg["index"]),
        ("middle", cfg["middle"]),
        ("ring",   cfg["ring"]),
        ("little", cfg["little"]),
    ]:
        for i, ang in enumerate(angles):
            set_joint(f"{fname}_j{i+1}", ang)

def run_demo(windows, predict):
    print("\nLoading hand model...")
    m = mujoco.MjModel.from_xml_path(MODEL_PATH)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)

    # Build sequence: mix of gestures
    sequence = [w for w in windows if w["tier"] in ("GOLD","SILVER")][:80]
    if len(sequence) < 10:
        sequence = windows[:80]

    frame    = [0]
    current_gesture = [0]
    smooth_alpha = 0.15  # smoothing factor

    print(f"Demo: {len(sequence)} certified windows")
    print("Close viewer window to exit.\n")
    print(f"{'Window':>6} | {'Gesture':<15} | {'Tier':<10} | "
          f"{'Score':>5} | {'Laws failed':>11}")
    print("-"*60)

    def controller(model, data):
        if frame[0] >= len(sequence):
            frame[0] = 0
        w = sequence[frame[0]]
        gesture, probs = predict(w["emg"])
        current_gesture[0] = gesture

        set_fingers(model, data, gesture, alpha=smooth_alpha)
        mujoco.mj_forward(model, data)

        tier  = w["tier"]
        score = w["score"]
        cfg   = GESTURE_CONFIGS.get(gesture, GESTURE_CONFIGS[0])
        tsym  = {"GOLD":"★","SILVER":"◆","BRONZE":"●"}.get(tier,"·")

        print(f"{frame[0]+1:>6} | {cfg['label']:<15} | "
              f"{tsym} {tier:<8} | {score:>5} | "
              f"{len(w['laws_failed']):>11}", end="\r")

        frame[0] += 1
        time.sleep(0.35)

    mujoco.set_mjcb_control(controller)
    print()

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance = 0.4
        viewer.cam.elevation = -30
        viewer.cam.azimuth   = 45
        viewer.cam.lookat    = [0, 0.02, 0.08]
        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()

    print(f"\n\nDemo complete. {frame[0]} windows shown.")
    print("Full loop: EMG → S2S physics certification → "
          "gesture classify → MuJoCo fingers")

def main():
    print("="*60)
    print("  S2S PAT Demo — Human EMG → Physics → Fingers")
    print("  NinaPro DB5 | 16 laws | MuJoCo hand")
    print("="*60+"\n")
    windows  = load_and_certify()
    predict  = train_classifier(windows)
    run_demo(windows, predict)

if __name__ == "__main__":
    main()
