"""Build parallel launchers beside the checksummed G49-A scripts, never in place."""

from __future__ import annotations

import shutil
from pathlib import Path

from . import g49_bundle as bundle
from . import g49_parallel


def _between(text: str, start: str, end: str, body: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Unexpected frozen driver around {start!r}")
    a = text.index(start)
    b = text.index(end, a)
    return text[:a] + body + "\n" + text[b:]


def _bridge_builder(driver: Path) -> str:
    """A rejected refinement leaves the verified history mesh unchanged."""
    source = (driver / "bridge/build.py").read_text()
    start = '                if not r["changed"]:'
    end = "            data(p,h)"
    return _between(
        source,
        start,
        end,
        """                if r["changed"] is True:
                    p,h=str(g35/r["file"]),r["hash"]
                elif (model == "history" and r["changed"] is False
                      and r["reason"] == "no consistent improvement on holdout"
                      and r["mesh"] == t["mesh"] and t["mesh"]):
                    p,h=t["path"],t["mesh"]
                    print("G35 retained history mesh", s, u, h, r["reason"], flush=True)
                else:
                    raise ValueError(
                        f"G35 proposal unavailable: {model} {i} {r['reason']}"
                    )""",
    )


def _resident_files(driver: Path, devices: list[str], batch: int) -> dict[Path, str]:
    """Keep the original launch scripts and their guards available for verification."""
    if type(batch) is not int or not 1 <= batch <= 32:
        raise ValueError("MASt3R batch size must be in [1, 32]")
    folder = driver / "matcher"
    folder.mkdir(exist_ok=True)
    src = Path(__file__).parents[1]
    files = {
        folder / path.name: path.read_text()
        for path in (
            src / "runtime/g49_match.py",
            src / "backends/mast3r_pool.py",
            src / "workers/mast3r_worker.py",
            src / "workers/mast3r_service_worker.py",
        )
    }
    launcher = f"/opt/cog4d/{bundle.DRIVER}/matcher/g49_match.py"
    geometry = (driver / "geometry/match.sh").read_text()
    call = '"$SAM4D_MAIN_PYTHON" -B "$V/resume_cpu/resume_existing.py"'
    if geometry.count(call) != 1:
        raise ValueError("Unexpected geometry launcher")
    # Concurrent geometry groups must have disjoint candidate devices.
    select = (
        f"export COG4D_MATCH_BATCH={batch} COG4D_MATCH_GPUS={','.join(devices)}\n"
        "if [[ ${COG4D_MATCH_LANES:-1} = 2 ]]; then\n"
        "  case $first in\n"
        f"    {devices[0]}) export COG4D_MATCH_GPUS={','.join(devices[::2])} ;;\n"
        f"    {devices[1]}) export COG4D_MATCH_GPUS={','.join(devices[1::2])} ;;\n"
        "    *) exit 2 ;;\n  esac\nfi\n"
    )
    files[driver / "geometry/parallel_match.sh"] = geometry.replace(
        'for scene in "$@"; do', select + 'for scene in "$@"; do'
    ).replace(call, call.replace("-B ", f"-B {launcher} "))

    # Retry jobs use the same pinned backend but issue only three pairs at a
    # time. Keep one model through successive observations of each retry job.
    base = (driver / "base/run.sh").read_text()
    retry = '"$SAM4D_MAIN_PYTHON" -B retry.py'
    if base.count(retry) != 1:
        raise ValueError("Unexpected retry launcher")
    files[driver / "base/parallel_retry.sh"] = base.replace(
        retry, f'COG4D_MATCH_BATCH={batch} "$SAM4D_MAIN_PYTHON" -B {launcher} retry.py'
    )

    downstream = (driver / "lineage/downstream.py").read_text()
    dispatch = "    subprocess.run([*command, dest.name, *map(str, argv)]"
    if downstream.count(dispatch) != 1:
        raise ValueError("Unexpected downstream launcher")
    # Execute the emitted script in the same directory with the original $0
    # and positional parameters. The verified go.sh on disk stays untouched.
    wrapper = f'''    if dest.name == "go.sh":
        text = dest.read_text()
        call = '"$SAM4D_MAIN_PYTHON" -B match.py'
        if text.count(call) != 1:
            raise ValueError("Unexpected MASt3R slot launcher")
        env.pop("COG4D_MATCH_GPUS", None)
        env["COG4D_MATCH_BATCH"] = "{batch}"
        launch = call.replace("-B ", "-B {launcher} ")
        command = ["bash", "-c", text.replace(call, launch)]
'''
    files[driver / "lineage/parallel_downstream.py"] = downstream.replace(
        dispatch, wrapper + dispatch
    )
    return files


def install(code: Path, gpus: str, batch_size: int | None = None) -> dict[str, str]:
    """Schedule the same sealed workers, with one writer per scene or object."""
    pairs = g49_parallel._pairs(gpus)
    devices = gpus.split(",")
    first, second = devices[:2]
    retry = devices[2 % len(devices)]
    driver = code / bundle.DRIVER
    queue = driver / "g49_parallel.py"
    shutil.copyfile(Path(g49_parallel.__file__), queue)
    command = f"/opt/sam3d/bin/python -B g49_parallel.py --gpus {gpus}"
    predict = (code / "predict.sh").read_text()
    predict = predict.replace("for gpu in 0 1;", f"for gpu in {' '.join(devices)};")
    predict = _between(
        predict,
        "for scene in multi_obj_ball",
        "bash run_after.sh",
        f'{command} --trial "$trial" --jobs {len(pairs)}',
    ).replace("bash run_after.sh", "bash parallel_after.sh")

    after = (driver / "run_after.sh").read_text()
    # Completion proposals read only the verified foundation and bottle records.
    # Dispatch them before the large geometry arrays occupy the host's RAM.
    proposals = after[after.index("pro7(){") : after.index('wait "$cpupid"')]
    after = after.replace(proposals, "")
    before = after.index("match7(){")
    after = (
        after[:before]
        + (
            f'stamp completion-shards {command} --trial "$t" --stage proposals\n'
            + proposals[proposals.index("stamp g06-verify") :]
        )
        + after[before:]
    )
    after = _between(
        after,
        "anc7(){",
        "stamp anchor-verify",
        f'stamp anchor-shards {command} --trial "$t" --stage anchors',
    )
    after = after.replace("bash bridge/run.sh", "bash bridge/parallel.sh")
    after = after.replace("bash lineage/run.sh", "bash lineage/parallel.sh")
    after = after.replace("retry 0", "retry " + retry)
    after = after.replace("stamp retry ", "sleep 2\n  stamp retry ")
    # High-resolution matching can retain several entire 1080p tracks per
    # worker. Avoid a concurrent peak on hosts staging inputs in tmpfs.
    after = after.replace(
        "paired match7 match8",
        """if (( $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) >= 167772160 )); then
  paired match7 match8
else
  match7
  match8
fi""",
    )
    for old in ("0", "1"):
        for key in (
            '"$t" ',
            '"$T" ',
            '/geometry" ',
            '/match" ',
            '/depth" ',
            "bottle ",
            "book ",
        ):
            after = after.replace(key + old, key + "GPU" + old)
    after = after.replace("GPU0", first).replace("GPU1", second)
    after = after.replace(f'"$t" {first} 1\n', f'"$t" {first} {second}\n')
    bridge = _between(
        (driver / "bridge/run.sh").read_text(),
        "lane() {",
        '"$P" -Bu bridge/build.py',
        f'{command} --trial "$trial" --stage raw-match',
    )
    solve = _between(
        (driver / "lineage/run.sh").read_text(),
        "lane() {",
        "step check-code",
        "pair() {\n    " + command + ' --trial "$trial" --stage "$1"\n}',
    )
    files = {
        code / "parallel_predict.sh": predict,
        driver / "bridge/parallel.sh": bridge.replace(
            "bridge/build.py", "bridge/parallel_build.py"
        ),
        driver / "bridge/parallel_build.py": _bridge_builder(driver),
        driver / "lineage/parallel.sh": solve,
        driver / "parallel_after.sh": after,
    }
    if batch_size is not None:
        files.update(_resident_files(driver, devices, batch_size))
        files[driver / "parallel_after.sh"] = (
            after.replace("bash geometry/match.sh", "bash geometry/parallel_match.sh")
            .replace(
                "  paired match7 match8", "  COG4D_MATCH_LANES=2 paired match7 match8"
            )
            .replace(
                "stamp retry bash base/run.sh",
                "stamp retry bash base/parallel_retry.sh",
            )
        )
    for path, content in files.items():
        temp = path.with_suffix(".tmp")
        temp.write_text(content)
        temp.replace(path)
    return {str(f.relative_to(code)): bundle.digest(f) for f in [queue, *files]}
