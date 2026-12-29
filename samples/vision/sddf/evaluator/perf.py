"""Run X5 Runtime and native end-to-end measurements with per-run evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import cv2

SAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAMPLE.parents[2]))
from samples.vision.sddf.runtime.python.detect import SDDFDetector


def snapshot():
    """Read clock and thermal sensors on both sides of each run."""
    def read(file):
        try:
            return Path(file).read_text().strip()
        except OSError:
            return None

    cpu = Path("/sys/devices/system/cpu")
    bpu = next(Path("/sys/class/devfreq").glob("*bpu/cur_freq"), None)
    freq = read(bpu) if bpu else None
    return dict(time_ns=time.time_ns(), kernel=platform.release(), os=read("/etc/version"),
                cpu_online=read(cpu / "online"), opencv_python=cv2.__version__,
                cpu_governor=read(cpu / "cpu0/cpufreq/scaling_governor"),
                cpu_khz={p.parent.parent.name: read(p) for p in cpu.glob("cpu*/cpufreq/scaling_cur_freq")},
                bpu_frequency_mhz=int(freq) / 1e6 if freq else None,
                temperature_mC={read(p / "type") or p.name: read(p / "temp")
                                for p in Path("/sys/class/thermal").glob("thermal_zone*")})


def sha(path):
    """Digest the bytes used by this run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_runtime_log(raw_text, frames, threads, source="raw.log"):
    """Parse hrt_model_exec perf output including parenthesized version strings."""
    text = " ".join(raw_text.split())
    def field(key):
        match = re.search(re.escape(key) + r" is: ([\d.]+)", text)
        if not match:
            raise RuntimeError(f"Missing {key} in {source}")
        return float(match.group(1))
    if field("Frame count") != frames or field("Thread number") != threads:
        raise RuntimeError("Incomplete Runtime log")
    version = re.search(r"Runtime version = ([^\r\n]+)", raw_text)
    if not version:
        raise RuntimeError(f"Missing Runtime version in {source}")
    return dict(threads=threads, frames=frames, fps=field("Frame rate"),
                latency_ms=field("Average latency"), preprocess="not_measured",
                postprocess="not_measured", end_to_end="not_measured",
                runtime_version=version.group(1).strip())


def measure(args, threads, output, nv12):
    """Keep raw tool logs alongside their typed results."""
    if args.cpp:
        cmd = [str(args.cpp.resolve()), "--model", str(args.model), "--image", str(args.image),
               "--threshold", "0.001", "--streams", str(threads), "--frames", str(args.frames),
               "--warmup", str(args.warmup), "--output", str(output)]
    else:
        cmd = ["hrt_model_exec", "perf", f"--model_file={args.model}", f"--input_file={nv12}",
               f"--thread_num={threads}"]
        with (output / "warmup.log").open("w") as stream:
            subprocess.run(cmd + [f"--frame_count={args.warmup}"], stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        cmd.append(f"--frame_count={args.frames}")
    before = snapshot()
    with (output / "raw.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    after = snapshot()
    if args.cpp:
        data = json.loads((output / "timings.json").read_text())
        if data["pipeline_streams"] != threads or data["frames"] != args.frames:
            raise RuntimeError("Wrong C++ stream or frame count")
    else:
        data = parse_runtime_log((output / "raw.log").read_text(), args.frames, threads,
                                 source=f"{output}/raw.log")
    result = dict(model=args.model.name, sha256=sha(args.model), image_sha256=sha(args.image),
                  input_sha256=sha(nv12), command=cmd, warmup=args.warmup, before=before,
                  after=after, result=data, log_sha256=sha(output / "raw.log"))
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(output, data["fps"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--image", type=Path, default=SAMPLE / "test_data/owl.jpg")
    parser.add_argument("--output", type=Path, default=Path("sddf-perf"))
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--cpp", type=Path, help="Built sddf executable for end-to-end tests")
    args = parser.parse_args()
    if min(args.frames, args.warmup) < 2:
        parser.error("Use at least two frames and two warmup iterations")
    args.output.mkdir(parents=True, exist_ok=True)
    nv12 = args.output / "input-nv12.bin"
    SDDFDetector.preprocess(cv2.imread(str(args.image)))[0].tofile(nv12)
    for threads in (1, 2):
        directory = args.output / (("cpp" if args.cpp else "runtime") + str(threads))
        directory.mkdir(exist_ok=False)
        measure(args, threads, directory, nv12)


if __name__ == "__main__":
    main()
