"""
Voice control for the SO-101 shape demo, with Vosk (offline speech recognition).

Builds on the existing scripts without changing them: every shape is run by
hardware/run_shapes_robot.py (or sim/run_shapes_mujoco.py with --sim), exactly as if
the command had been typed, so the same planner, safety checks and learning are used.

Setup (once):
    pip install vosk sounddevice
    Download https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip and unzip it
    into models/, so that the folder models/vosk-model-small-en-us-0.15/ exists.

Run (from the repository root):
    python src/voice/voice_control.py                 # dry run: the robot does not move
    python src/voice/voice_control.py --sim           # MuJoCo viewer instead of the robot
    python src/voice/voice_control.py --execute       # real robot
    python src/voice/voice_control.py --keyboard      # type the words instead of speaking
Other options (--p-gain, --circle-time, ...) are passed on to run_shapes_robot.py.

Say:
    circle / square / triangle / rectangle / path   choose a shape ("path" = 3D waypoints)
    all                                             square, rectangle, triangle, circle in a row
    vertical / horizontal / table                   choose the plane
    go                                              start: nothing moves before "go"
    stop                                            stop now: the arm folds to rest
    rest                                            move to the rest pose (--execute only)
    learn on / learn off                            use and update the learned correction
    quit                                            end the program
Words can be combined, e.g. "circle table go".
"""
import os
import sys
import json
import time
import queue
import runpy
import argparse
import threading

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "hardware")):
    if p not in sys.path:
        sys.path.insert(0, p)

import robot_io

ROBOT_SCRIPT = os.path.join(ROOT, "hardware", "run_shapes_robot.py")
SIM_SCRIPT = os.path.join(ROOT, "sim", "run_shapes_mujoco.py")
DEFAULT_MODEL = os.path.join(ROOT, "models", "vosk-model-small-en-us-0.15")

SHAPE_WORDS = {"circle": "circle", "square": "square", "triangle": "triangle",
               "rectangle": "rectangle", "path": "waypoints"}
ALL_SHAPES = ["square", "rectangle", "triangle", "circle"]
PLANES = ["vertical", "horizontal", "table"]
WORDS = list(SHAPE_WORDS) + PLANES + ["all", "go", "stop", "rest", "learn", "on", "off", "quit"]


# ---- "stop" during a motion ------------------------------------------------------------------
# run_shapes_robot.py sends every joint command through robot.send_q(). The robot classes are
# wrapped (not edited) so that send_q raises once after "stop". The robot script handles that
# like Ctrl+C: it holds the position and folds to the rest pose.
class StopSwitch:
    def __init__(self):
        self.requested = threading.Event()
        self.fired = False

    def arm(self):
        self.requested.clear()
        self.fired = False

    def check(self):
        if self.requested.is_set() and not self.fired:
            self.fired = True              # later commands (the fold to rest) go through
            raise RuntimeError("STOP (voice command)")


STOP = StopSwitch()


def _stoppable(cls):
    class Stoppable(cls):
        def connect(self):
            try:
                super().connect()
            except Exception:
                # LeRobot leaves the serial port open when its motor check fails. From the command
                # line the program then exits; here it keeps running, so close the port, or every
                # later attempt fails with "Could not connect on port".
                port = getattr(getattr(self, "bus", None), "port_handler", None)
                if port is not None and getattr(port, "is_open", False):
                    port.closePort()
                raise

        def send_q(self, q):
            STOP.check()
            super().send_q(q)
    Stoppable.__name__ = cls.__name__
    return Stoppable


robot_io.SO101Bus = _stoppable(robot_io.SO101Bus)
robot_io.DryRun = _stoppable(robot_io.DryRun)


def run_script(path, argv):
    """Run an existing script unchanged, in this process, as if it was typed on the command line."""
    print(f"\n> python {os.path.relpath(path, ROOT)} {' '.join(argv)}")
    old = sys.argv
    sys.argv = [path] + argv
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:                # e.g. "PLAN REJECTED, robot not moved: ..."
        if e.code not in (None, 0):
            print(e.code)
    except Exception as e:                 # keep listening after e.g. a serial port error
        print(f"error: {e}")
    finally:
        sys.argv = old


# ---- commands ---------------------------------------------------------------------------------
class Controller:
    def __init__(self, args, extra):
        self.args, self.extra = args, extra
        self.shapes, self.plane, self.learn = None, args.plane, args.learn
        self.busy = threading.Event()
        self.commands = queue.Queue()
        self.quit = False

    def hear(self, words):
        """Called by the listener thread with the recognised words."""
        words = [w for w in words if w in WORDS]
        if not words:
            return
        if "stop" in words and self.busy.is_set():
            if not STOP.requested.is_set():
                print("\n>>> STOP")
            STOP.requested.set()
        elif self.busy.is_set() and words != ["quit"]:
            print(f'  (busy, ignored "{" ".join(words)}" - say "stop" to stop)')
        else:
            self.commands.put(words)

    def handle(self, words):
        go = False
        i = 0
        while i < len(words):
            w = words[i]
            if w in SHAPE_WORDS:
                self.shapes = [SHAPE_WORDS[w]]
            elif w == "all":
                self.shapes = list(ALL_SHAPES)
            elif w in PLANES:
                self.plane = w
                print(f"plane: {w}")
            elif w == "learn" and i + 1 < len(words) and words[i + 1] in ("on", "off"):
                self.learn = words[i + 1] == "on"
                print(f"learning: {words[i + 1]}")
                i += 1
            elif w == "go":
                go = True
            elif w == "stop":
                if self.shapes:
                    print("cancelled")
                self.shapes = None
                return
            elif w == "rest":
                self.rest()
                return
            elif w == "quit":
                self.quit = True
                return
            i += 1
        if go:
            self.go()
        elif self.shapes:
            print(f"ready: {', '.join(self.shapes)} on the {self.plane} plane, "
                  f"learning {'on' if self.learn else 'off'}. Say \"go\" to start or \"stop\" to cancel.")

    def go(self):
        if not self.shapes:
            print('say a shape first, e.g. "circle"')
            return
        shapes, self.shapes = self.shapes, None
        STOP.arm()
        self.busy.set()
        try:
            for k, shape in enumerate(shapes):
                if k:
                    time.sleep(2)
                if STOP.requested.is_set():
                    print("remaining shapes skipped")
                    break
                self.run_shape(shape)
        finally:
            self.busy.clear()
        print('\nlistening ... (say a shape, then "go")')

    def run_shape(self, shape):
        if self.args.sim:
            run_script(SIM_SCRIPT, ["--shape", shape, "--plane", self.plane, "--viewer"])
            return
        argv = ["--shape", shape, "--plane", self.plane, "--port", self.args.port, "--id", self.args.id]
        argv += ["--execute"] if self.args.execute else []
        argv += ["--learn"] if self.learn else []
        run_script(ROBOT_SCRIPT, argv + self.extra)

    def rest(self):
        if not self.args.execute:
            print('"rest" only moves the real robot (start with --execute)')
            return
        import run_shapes_robot as rsr      # only its functions; its command-line part does not run
        STOP.arm()
        self.busy.set()
        robot = robot_io.SO101Bus(self.args.port, self.args.id)
        try:
            robot.connect()
            print("moving to the rest pose ...")
            rsr.fold_to_rest(robot, 0.02)
            print("at rest (motors stay on)")
        except (RuntimeError, KeyboardInterrupt) as e:
            print(f"{e} - holding position")
        finally:
            robot.disconnect()
            self.busy.clear()


# ---- listeners --------------------------------------------------------------------------------
def listen_microphone(ctl, model_dir):
    import sounddevice as sd
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)
    rate = int(sd.query_devices(None, "input")["default_samplerate"])
    # Only our words can be recognised, so ordinary conversation is not mistaken for a command.
    rec = KaldiRecognizer(Model(model_dir), rate, json.dumps(WORDS + ["[unk]"]))
    audio = queue.Queue()

    def callback(data, frames, t, status):
        audio.put(bytes(data))

    fired = False                           # "stop" already acted on in this utterance
    with sd.RawInputStream(samplerate=rate, blocksize=rate // 4, dtype="int16", channels=1,
                           callback=callback):
        print('listening ... (say a shape, then "go")')
        while True:
            if rec.AcceptWaveform(audio.get()):
                words = [w for w in json.loads(rec.Result()).get("text", "").split() if w in WORDS]
                if fired:
                    words = [w for w in words if w != "stop"]
                fired = False
                if words:
                    print(f'heard: "{" ".join(words)}"')
                    ctl.hear(words)
            else:                           # react to "stop" before the sentence is finished
                partial = json.loads(rec.PartialResult()).get("partial", "").split()
                if "stop" in partial and not fired:
                    fired = True
                    print('heard: "stop"')
                    ctl.hear(["stop"])


def listen_keyboard(ctl):
    print('type the words and press Enter (e.g. "circle table go")')
    for line in sys.stdin:
        ctl.hear(line.lower().split())
    ctl.hear(["quit"])


def run_listener(target, *args):
    try:
        target(*args)
    except Exception as e:
        print(f"\nlistener stopped: {e}")
        args[0].hear(["quit"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Voice control for the SO-101 shapes (Vosk).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="move the real robot")
    mode.add_argument("--sim", action="store_true", help="run the shapes in the MuJoCo viewer")
    ap.add_argument("--keyboard", action="store_true", help="type the commands instead of speaking")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="folder of the Vosk model")
    ap.add_argument("--plane", choices=PLANES, default="vertical", help="plane at the start")
    ap.add_argument("--learn", action="store_true", help="start with learning on")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--id", default="kittu_lerobot")
    args, extra = ap.parse_known_args()       # the rest goes to run_shapes_robot.py

    if not args.keyboard and not os.path.isdir(args.model):
        sys.exit(f"Vosk model not found: {args.model}\n"
                 "Download https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip and unzip "
                 "it into the models/ folder, or start with --keyboard.")

    ctl = Controller(args, extra)
    print("mode:", "REAL ROBOT - the arm moves after \"go\"" if args.execute
          else "MuJoCo simulation" if args.sim else "dry run (nothing moves)")
    print(f"plane: {ctl.plane}, learning {'on' if ctl.learn else 'off'}")
    listener = (listen_keyboard, ctl) if args.keyboard else (listen_microphone, ctl, args.model)
    threading.Thread(target=run_listener, args=listener, daemon=True).start()
    try:
        while not ctl.quit:
            try:
                ctl.handle(ctl.commands.get(timeout=0.2))
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        pass
    print("bye")
